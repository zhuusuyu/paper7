"""ROS1 actor-only deployment in the startup-relative or odometry frame."""
import argparse
import csv
import math
from pathlib import Path
import threading
import time

import numpy as np
import torch

from executors import FrozenLowTD3Executor
from memory_map import RollingOccupancyMap
from td3_core import StudentPolicy, high_observation, load_profile, read_checkpoint


class ROSRobot:
    def __init__(self, ros, profile, goal, timeout_steps, writer, twist_type, *, goal_radius=.15):
        self.ros, self.profile, self.goal_xy = ros, profile, np.asarray(goal, dtype=float)
        self.timeout_steps, self.writer, self.twist_type = timeout_steps, writer, twist_type
        self.goal_radius = goal_radius
        self.condition = threading.Condition()
        self.samples = {}
        self.counts = dict(scan=0, odom=0)
        self.fault = threading.Event()
        self.closed = threading.Event()
        self.publisher = ros.Publisher('/cmd_vel', twist_type, queue_size=1)
        ros.on_shutdown(self.stop)
        self.origin = np.zeros(2)
        self.initial_pose = np.zeros(2)
        self.yaw_offset = 0.
        self.rotation = np.eye(2)
        self.inference_ms = 0.
        self.episode = 0
        self.frame_started = time.perf_counter()

    def connect(self, scan_type, odom_type):
        self.subscribers = (self.ros.Subscriber('/scan', scan_type, self.receive, 'scan', queue_size=1),
                            self.ros.Subscriber('/odom', odom_type, self.receive, 'odom', queue_size=1))

    def receive(self, msg, name):
        with self.condition:
            now = time.monotonic()
            self.samples[name] = (msg, now)
            self.counts[name] += 1
            self.condition.notify_all()

    def _publish(self, action):
        msg = self.twist_type()
        msg.linear.x, msg.angular.z = map(float, action)
        self.publisher.publish(msg)

    def stop(self):
        with self.condition:
            self._publish((0., 0.))

    def close(self):
        self.closed.set()
        self.stop()
        for subscriber in self.subscribers:
            subscriber.unregister()

    def startup_samples(self, counts=None, timeout=10., since=None):
        deadline = time.monotonic() + timeout
        with self.condition:
            while not self.ros.is_shutdown():
                if len(self.samples) == 2 and (counts is None or all(
                        self.counts[name] > counts[name] and self.samples[name][0].header.stamp.to_sec() > since
                        for name in self.counts)):
                    pair = self.samples['scan'][0], self.samples['odom'][0]
                    return pair
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('Timed out waiting for new /scan and /odom')
                self.condition.wait(min(remaining, .1))
        raise RuntimeError('ROS shutdown while waiting for sensors')

    def check_scan(self, scan):
        expected = self.profile
        if (len(scan.ranges) != expected['scan_beams']
                or not math.isclose(scan.angle_increment, expected['scan_angle_increment'], abs_tol=1e-3)
                or abs(math.remainder(scan.angle_min-expected['scan_angle_min'], 2*math.pi)) > 1e-4):
            raise ValueError('Live LiDAR angles or beam count differ from robot_profile.json')

    @staticmethod
    def raw_pose(odom):
        pose = odom.pose.pose
        q = pose.orientation
        yaw = math.atan2(2.*(q.w*q.z + q.x*q.y), 1.-2.*(q.y*q.y + q.z*q.z))
        return np.array([pose.position.x, pose.position.y]), yaw

    def align_odometry(self, odom, origin, yaw):
        self.initial_pose, initial_yaw = self.raw_pose(odom)
        self.origin = np.asarray(origin)
        self.yaw_offset = yaw - initial_yaw
        s, c = math.sin(self.yaw_offset), math.cos(self.yaw_offset)
        self.rotation = np.array([[c, -s], [s, c]])

    def scan_observation(self, scan):
        maximum = self.profile['scan_max']
        ranges = np.clip(np.nan_to_num(np.asarray(scan.ranges, np.float32),
                                       nan=0., posinf=maximum, neginf=0.), 0., maximum)
        ranges[ranges < .12] = 0.
        return ranges, ranges.min() < .15

    def observe(self, scan, odom):
        self.ranges, collision = self.scan_observation(scan)
        position, yaw = self.raw_pose(odom)
        self.odom_pos = self.origin + self.rotation @ (position - self.initial_pose)
        self.odom_yaw = (yaw + self.yaw_offset + math.pi) % (2*math.pi) - math.pi
        twist = odom.twist.twist
        self.velocity = np.array([twist.linear.x, twist.angular.z])
        if collision:
            self.outcome = 'collision'
        elif np.linalg.norm(self.goal_xy - self.odom_pos) < self.goal_radius:
            self.outcome = 'success'
        elif self.steps >= self.timeout_steps:
            self.outcome = 'timeout'

    def begin(self, scan, odom):
        self.steps, self.sim_time = 0, 0.
        self.outcome = 'running'
        self.frame_started = time.perf_counter()
        self.observe(scan, odom)

    def record(self, command):
        self.writer.writerow(dict(episode=self.episode, step=self.steps, time=self.sim_time, x=self.odom_pos[0], y=self.odom_pos[1],
                                  yaw=self.odom_yaw, v_cmd=command[0], w_cmd=command[1], latency_ms=self.inference_ms,
                                  frame_ms=1000*(time.perf_counter()-self.frame_started), outcome=self.outcome))
        self.frame_started = time.perf_counter()


class RealRobot(ROSRobot):
    watchdog_timeout = .5

    def __init__(self, *args, goal_frame='relative', **kwargs):
        super().__init__(*args, **kwargs)
        self.goal_frame = goal_frame

    def check_scan(self, scan):
        count = len(scan.ranges)
        angle_min, increment = scan.angle_min, scan.angle_increment
        turn = 2 * math.pi
        if (count < 2 or not np.isfinite([angle_min, increment]).all() or increment <= 0
                or min(abs(count * increment - turn), abs((count-1) * increment - turn))
                > max(1e-3, increment / 2)):
            raise ValueError('Real LiDAR must publish a full revolution with valid beam angles')
        expected = self.profile
        if (count == expected['scan_beams']
                and abs(math.remainder(angle_min-expected['scan_angle_min'], turn)) <= 1e-4
                and math.isclose(increment, expected['scan_angle_increment'], abs_tol=1e-3)):
            self.scan_indices = slice(None)
            return
        actual = (angle_min + np.arange(count) * increment) % turn
        target = (expected['scan_angle_min']
                  + np.arange(expected['scan_beams']) * expected['scan_angle_increment']) % turn
        order = np.argsort(actual)
        sorted_angles = actual[order]
        right = np.searchsorted(sorted_angles, target) % count
        left = (right - 1) % count
        left_distance = (target - sorted_angles[left]) % turn
        right_distance = (sorted_angles[right] - target) % turn
        self.scan_indices = order[np.where(left_distance <= right_distance, left, right)]

    def scan_observation(self, scan):
        maximum = self.profile['scan_max']
        raw = np.asarray(scan.ranges, np.float32)
        valid = np.isfinite(raw) & (raw > 0.) & (raw <= maximum)
        ranges = np.where(valid, raw, maximum)
        # Count physical beams before resampling, which can duplicate a single reading.
        return ranges[self.scan_indices], np.count_nonzero(ranges < .15) >= 2

    def reset(self):
        scan, odom = self.startup_samples()
        self.check_scan(scan)
        if self.goal_frame == 'relative':
            self.align_odometry(odom, [0., 0.], 0.)
        self.begin(scan, odom)
        self.rate = self.ros.Rate(5)
        self.started = time.monotonic()
        threading.Thread(target=self.watchdog, daemon=True).start()

    def _stale(self):
        now = time.monotonic()
        return any(now - stamp >= self.watchdog_timeout for _, stamp in self.samples.values())

    def watchdog(self):
        while not self.closed.wait(.02):
            with self.condition:
                if self._stale():
                    self.fault.set()
                    self._publish((0., 0.))
                    return

    def step(self, action):
        with self.condition:
            if self.fault.is_set() or self._stale():
                self.fault.set()
                self._publish((0., 0.))
            else:
                self._publish(action)
        if not self.fault.is_set():
            self.rate.sleep()
        with self.condition:
            if self.fault.is_set() or self._stale():
                self.fault.set()
                self.outcome = 'sensor_timeout'
                self._publish((0., 0.))
                action = (0., 0.)
            else:
                self.steps += 1
                self.sim_time = time.monotonic() - self.started
                self.observe(self.samples['scan'][0], self.samples['odom'][0])
                if self.outcome != 'running':
                    self._publish((0., 0.))
        self.record(action)
        return self.outcome


class GazeboRobot(ROSRobot):
    goal_marker_name = None

    def configure(self, start, yaw, model, show_goal=False):
        from gazebo_msgs.msg import ModelState
        from gazebo_msgs.srv import SetModelState
        from std_srvs.srv import Empty
        self.start, self.start_yaw, self.model, self.model_state_type = np.asarray(start), yaw, model, ModelState
        for name, service in (('pause_physics', Empty), ('unpause_physics', Empty),
                              ('reset_world', Empty), ('set_model_state', SetModelState)):
            endpoint = '/gazebo/' + name
            self.ros.wait_for_service(endpoint, timeout=10.)
            setattr(self, name, self.ros.ServiceProxy(endpoint, service))
        if show_goal:
            self._spawn_goal_marker()
        self.pause_physics()

    def _spawn_goal_marker(self):
        from gazebo_msgs.srv import DeleteModel, SpawnModel
        from geometry_msgs.msg import Pose

        ros = self.ros
        ros.wait_for_service('/gazebo/spawn_sdf_model', timeout=10.)
        ros.wait_for_service('/gazebo/delete_model', timeout=10.)
        spawn = ros.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
        self.delete_goal_marker = ros.ServiceProxy('/gazebo/delete_model', DeleteModel)
        name = ros.get_name().rsplit('/', 1)[-1] + '_goal'
        pose = Pose()
        pose.position.x, pose.position.y = map(float, self.goal_xy)
        pose.position.z = .015
        pose.orientation.w = 1.
        sdf = f"""<sdf version='1.6'><model name='{name}'>
          <static>true</static><link name='link'><visual name='goal'>
          <geometry><cylinder><radius>{self.goal_radius}</radius><length>0.02</length></cylinder></geometry>
          <material><ambient>1 0.85 0 1</ambient><diffuse>1 0.85 0 1</diffuse>
          <emissive>0.35 0.28 0 1</emissive></material>
          </visual></link></model></sdf>"""
        response = spawn(name, sdf, '', pose, 'world')
        if not response.success:
            raise RuntimeError('Gazebo goal marker spawn failed: ' + response.status_message)
        self.goal_marker_name = name
        ros.on_shutdown(self._remove_goal_marker)

    def _remove_goal_marker(self):
        if self.goal_marker_name is None:
            return
        name, self.goal_marker_name = self.goal_marker_name, None
        try:
            response = self.delete_goal_marker(name)
            if not response.success:
                self.ros.logwarn('Gazebo goal marker deletion failed: %s', response.status_message)
        except (self.ros.ServiceException, self.ros.ROSInterruptException) as error:
            self.ros.logwarn('Gazebo goal marker deletion failed: %s', error)

    def close(self):
        try:
            super().close()
        finally:
            self._remove_goal_marker()

    def _window(self, action, duration):
        with self.condition:
            counts = self.counts.copy()
        self._publish(action)
        started = self.ros.Time.now().to_sec()
        deadline = time.monotonic() + 10.
        self.unpause_physics()
        try:
            while self.ros.Time.now().to_sec() - started < duration:
                if self.ros.is_shutdown():
                    raise RuntimeError('ROS shutdown during Gazebo step')
                if time.monotonic() >= deadline:
                    raise RuntimeError('Gazebo simulation clock did not advance')
                time.sleep(.002)
            pair = self.startup_samples(counts, timeout=max(0., deadline-time.monotonic()), since=started)
        finally:
            self.pause_physics()
        return pair, self.ros.Time.now().to_sec() - started

    def reset(self):
        self.stop()
        self.reset_world()
        state = self.model_state_type()
        state.model_name, state.reference_frame = self.model, 'world'
        state.pose.position.x, state.pose.position.y = map(float, self.start)
        state.pose.orientation.z = math.sin(self.start_yaw / 2)
        state.pose.orientation.w = math.cos(self.start_yaw / 2)
        response = self.set_model_state(state)
        if not response.success:
            raise RuntimeError('Gazebo set_model_state failed: ' + response.status_message)
        (scan, odom), _ = self._window((0., 0.), .2)
        self.check_scan(scan)
        self.align_odometry(odom, self.start, self.start_yaw)
        self.begin(scan, odom)

    def step(self, action):
        (scan, odom), duration = self._window(action, self.profile['action_duration'])
        self.steps += 1
        self.sim_time += duration
        self.observe(scan, odom)
        if self.outcome != 'running':
            self.stop()
        self.record(action)
        return self.outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('gazebo', 'real'), required=True)
    parser.add_argument('--policy', choices=('low', 'high'), default='high')
    parser.add_argument('--low-checkpoint', type=Path, required=True)
    parser.add_argument('--high-checkpoint', type=Path)
    parser.add_argument('--goal', type=float, nargs=2, required=True)
    parser.add_argument('--goal-frame', choices=('relative', 'odom'), default='relative',
                        help='Real robot goal frame. Gazebo uses world coordinates.')
    parser.add_argument('--start', type=float, nargs=2)
    parser.add_argument('--yaw', type=float, default=0., help='Gazebo start yaw in degrees')
    parser.add_argument('--robot-model-name', default='turtlebot3')
    parser.add_argument('--timeout-steps', type=int, default=800)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--traj-csv', type=Path, default=Path('trajectory.csv'))
    parser.add_argument('--show-goal', action='store_true', help='Show a yellow goal marker in Gazebo.')
    args = parser.parse_args()
    if (args.policy == 'high' and args.high_checkpoint is None
            or args.backend == 'gazebo' and args.start is None
            or args.backend == 'real' and (args.start is not None or args.episodes != 1 or args.show_goal)
            or args.episodes < 1 or args.timeout_steps < 1
            or not np.isfinite([*args.goal, *(args.start or []), args.yaw]).all()):
        parser.error('Invalid route, episode limit or model selection')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; select --device cpu')
    profile = load_profile()
    torch.set_num_threads(1)
    executor = FrozenLowTD3Executor(args.low_checkpoint, profile, args.device)
    if args.policy == 'high':
        policy = StudentPolicy('high', args.device, read_checkpoint(args.high_checkpoint, 'high', profile))
        mapping = RollingOccupancyMap(profile)

    import rospy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan
    rospy.init_node('dual_kghrl_deploy', anonymous=True)
    if args.backend == 'gazebo' and not rospy.get_param('/use_sim_time', False):
        parser.error('Gazebo requires /use_sim_time=true')
    robot_type = RealRobot if args.backend == 'real' else GazeboRobot
    args.traj_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.traj_csv.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=('episode', 'step', 'time', 'x', 'y', 'yaw', 'v_cmd',
                                                     'w_cmd', 'latency_ms', 'frame_ms', 'outcome'))
        writer.writeheader()
        robot_options = dict(goal_radius=.20 if args.policy == 'high' else .15)
        if args.backend == 'real':
            robot_options['goal_frame'] = args.goal_frame
        robot = robot_type(rospy, profile, args.goal, args.timeout_steps, writer, Twist, **robot_options)
        robot.connect(LaserScan, Odometry)
        high_ms = 0.

        def timed_control(env, goal):
            nonlocal high_ms
            started = time.perf_counter()
            command = executor.action(env, goal)
            robot.inference_ms = high_ms + 1000 * (time.perf_counter() - started)
            high_ms = 0.
            return command

        try:
            if args.backend == 'gazebo':
                robot.configure(args.start, math.radians(args.yaw), args.robot_model_name, args.show_goal)
            for episode in range(1, args.episodes+1):
                robot.episode = episode
                robot.reset()
                if args.policy == 'high':
                    executor.reset(robot, mapping)
                while robot.outcome == 'running' and not rospy.is_shutdown():
                    if args.policy == 'high':
                        started = time.perf_counter()
                        obs = high_observation(mapping, robot.ranges, robot.odom_pos, robot.odom_yaw, robot.goal_xy, profile)
                        action = policy.action(obs)
                        high_ms = 1000 * (time.perf_counter()-started)
                        executor.execute(robot, mapping, action, controller=timed_control)
                    else:
                        robot.step(timed_control(robot, robot.goal_xy))
                print('episode={} outcome={} steps={}'.format(episode, robot.outcome, robot.steps), flush=True)
                if rospy.is_shutdown():
                    break
                robot.stop()
                handle.flush()
        finally:
            robot.close()


if __name__ == '__main__':
    main()
