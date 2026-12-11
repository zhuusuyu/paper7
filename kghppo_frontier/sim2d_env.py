"""Small ROS-free differential-drive simulator and reproducible wall layouts."""

import heapq
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from util import goal_observation,subgoal_reach_radius,subgoal_switch_event

SCENARIOS = ('u_wall', 'dead_end', 'rooms', 'door', 'narrow')


def make_layout(kind, seed):
    """Construct valid geometry directly; there is no rejection-sampling loop."""
    rng = np.random.default_rng(seed)
    width = float(rng.uniform(.6, 1.2))
    walls = [[-6.1, -6.1, -5.9, 6.1], [5.9, -6.1, 6.1, 6.1],
             [-5.9, -6.1, 5.9, -5.9], [-5.9, 5.9, 5.9, 6.1]]
    if kind in ('u_wall', 'dead_end'):
        half = float(rng.uniform(1.2, 2.)) if kind == 'u_wall' else width / 2 + .1
        bottom = -2. if kind == 'u_wall' else -3.
        top = float(rng.uniform(1.6, 2.4))
        walls += [[-half - .1, bottom, -half + .1, top], [half - .1, bottom, half + .1, top],
                  [-half - .1, bottom - .2, half + .1, bottom]]
        start = [0., bottom + .8]
        goal = [0., bottom - 1.5] if kind == 'u_wall' else [3., -2.2]
        yaw = -math.pi / 2
    elif kind == 'rooms':
        door_y = float(rng.choice([1.6, 2., 2.4]))
        door_x = float(rng.choice([2., 2.4, 2.8]))
        # Four rooms connected by three doors, so the full free area is connected.
        walls += [[-.1, -5.9, .1, door_y - width / 2], [-.1, door_y + width / 2, .1, 5.9],
                  [-5.9, -.1, -door_x - width / 2, .1], [-door_x + width / 2, -.1, -.1, .1],
                  [.1, -.1, door_x - width / 2, .1], [door_x + width / 2, -.1, 5.9, .1]]
        start, goal, yaw = [-4., -4.], [4., 4.], math.pi / 4
    elif kind == 'door':
        door_y = float(rng.choice([-2., -1., 0., 1., 2.]))
        walls += [[-.1, -5.9, .1, door_y - width / 2], [-.1, door_y + width / 2, .1, 5.9]]
        start, goal, yaw = [-4., -2.], [4., 2.], 0.
    elif kind == 'narrow':
        # Complement of an S-shaped union of three corridor rectangles.
        free = np.array([[-5.4, -2 - width / 2, 1 + width / 2, -2 + width / 2],
                         [1 - width / 2, -2 - width / 2, 1 + width / 2, 2 + width / 2],
                         [1 - width / 2, 2 - width / 2, 5.4, 2 + width / 2]])
        xs = np.unique(np.r_[-5.9, 5.9, free[:, [0, 2]].ravel()])
        ys = np.unique(np.r_[-5.9, 5.9, free[:, [1, 3]].ravel()])
        for y0, y1 in zip(ys[:-1], ys[1:]):
            for x0, x1 in zip(xs[:-1], xs[1:]):
                mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
                if not ((mid >= free[:, :2]).all(1) & (mid <= free[:, 2:]).all(1)).any():
                    walls.append([x0, y0, x1, y1])
        start, goal, yaw = [-4.6, -2.], [4.6, 2.], 0.
    else:
        raise ValueError('Unknown scenario: ' + kind)
    turns = int(rng.integers(4))
    angle = turns * math.pi / 2
    rotation = np.array([[round(math.cos(angle)), -round(math.sin(angle))],
                         [round(math.sin(angle)), round(math.cos(angle))]])
    walls = np.array(walls, dtype=np.float64)
    corners = np.stack((walls[:, :2], walls[:, 2:], walls[:, [0, 3]], walls[:, [2, 1]]), 1) @ rotation.T
    walls = np.concatenate((corners.min(1), corners.max(1)), 1)
    return walls, rotation @ start, rotation @ goal, (yaw + angle + math.pi) % (2 * math.pi) - math.pi


def wall_distance(points, walls):
    points = np.asarray(points)
    gap = np.maximum(np.maximum(walls[:, :2] - points[..., None, :], points[..., None, :] - walls[:, 2:]), 0)
    return np.linalg.norm(gap, axis=-1).min(-1)


def raycast(origin, directions, walls):
    # Parallel rays are handled by slab intervals, without dividing by zero.
    nonzero = abs(directions) > 1e-12
    inverse = np.divide(1., directions, out=np.zeros_like(directions), where=nonzero)
    first = (walls[None, :, :2] - origin) * inverse[:, None]
    second = (walls[None, :, 2:] - origin) * inverse[:, None]
    inside = (origin >= walls[:, :2]) & (origin <= walls[:, 2:])
    low = np.where(nonzero[:, None], np.minimum(first, second), np.where(inside[None], -np.inf, np.inf))
    high = np.where(nonzero[:, None], np.maximum(first, second), np.where(inside[None], np.inf, -np.inf))
    near, far = low.max(-1), high.min(-1)
    hits = np.where(far >= np.maximum(near, 0), np.maximum(near, 0), np.inf)
    return np.minimum(hits.min(1), 3.5)


class DistanceField:
    """One reverse Dijkstra per task; rewards query the fixed goal distance field."""
    resolution = .2

    def __init__(self, walls, start, goal):
        self.centers = np.arange(-6., 6.01, self.resolution)
        yy, xx = np.meshgrid(self.centers, self.centers, indexing='ij')
        points = np.stack((xx, yy), -1)
        gap = np.maximum(np.maximum(walls[:, :2] - points[..., None, :] - .1,
                                    points[..., None, :] - walls[:, 2:] - .1), 0)
        self.occupied = (np.linalg.norm(gap, axis=-1) <= .15 + 1e-9).any(-1)
        self.free_cells = np.argwhere(~self.occupied)
        self.free_xy = points[~self.occupied]
        if wall_distance(np.array([start, goal]), walls).min() <= .25:
            raise ValueError('Task anchors lack collision clearance')
        self.distances = np.full(self.occupied.shape, np.inf)
        target = self.cell(goal)
        self.distances[target] = 0.
        queue = [(0., target)]
        while queue:
            cost, cell = heapq.heappop(queue)
            if cost > self.distances[cell]:
                continue
            for neighbor, step in self.neighbors(cell):
                proposed = cost + step
                if proposed < self.distances[neighbor]:
                    self.distances[neighbor] = proposed
                    heapq.heappush(queue, (proposed, neighbor))
        if not np.isfinite(self.distances[~self.occupied]).all():
            raise ValueError('Generated layout has disconnected inflated free space')
        self.initial_distance = self.distance(start)

    def neighbors(self, cell):
        row, col = cell
        for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = row + dr, col + dc
            if not (0 <= nr < len(self.centers) and 0 <= nc < len(self.centers)) or self.occupied[nr, nc]:
                continue
            if dr and dc and (self.occupied[row + dr, col] or self.occupied[row, col + dc]):
                continue
            yield (nr, nc), self.resolution * (math.sqrt(2) if dr and dc else 1)

    def cell(self, position):
        return tuple(self.free_cells[np.square(self.free_xy - position).sum(1).argmin()])

    def distance(self, position):
        return float(self.distances[self.cell(position)])


def export_world(path, kind, seed):
    walls, start, goal, yaw = make_layout(kind, seed)
    DistanceField(walls, start, goal)
    root = ET.Element('sdf', version='1.6')
    world = ET.SubElement(root, 'world', name='default')
    for model in ('sun', 'ground_plane'):
        ET.SubElement(ET.SubElement(world, 'include'), 'uri').text = 'model://' + model
    physics = ET.SubElement(world, 'physics', name='default_physics', type='ode')
    ET.SubElement(physics, 'max_step_size').text = '.001'
    ET.SubElement(physics, 'real_time_update_rate').text = '1000'
    for index, (x0, y0, x1, y1) in enumerate(walls):
        model = ET.SubElement(world, 'model', name='wall_' + str(index))
        ET.SubElement(model, 'static').text = 'true'
        ET.SubElement(model, 'pose').text = '{} {} .5 0 0 0'.format((x0 + x1) / 2, (y0 + y1) / 2)
        link = ET.SubElement(model, 'link', name='link')
        for tag in ('collision', 'visual'):
            item = ET.SubElement(link, tag, name=tag)
            ET.SubElement(ET.SubElement(ET.SubElement(item, 'geometry'), 'box'), 'size').text = '{} {} 1'.format(x1 - x0, y1 - y0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    return start, goal, yaw


class Sim2DEnv:
    def __init__(self, low_config, timeout_steps=800, render=False):
        self.v_max, self.w_max = low_config['v_max'], low_config['w_max']
        self.action_duration = low_config['action_duration']
        self.timeout_steps = timeout_steps
        self.scan_angle_min, self.scan_angle_increment = low_config['scan_angle_min'], low_config['scan_angle_increment']
        self.beams = self.scan_angle_min + np.arange(360) * self.scan_angle_increment
        self.viewer = NavigationViewer() if render else None
        self.scene = None

    def reset(self, kind, seed):
        self.kind, self.seed = kind, seed
        self.rng = np.random.default_rng(seed)
        self.walls, self.position, self.goal_xy, self.yaw = make_layout(kind, seed)
        self.field = DistanceField(self.walls, self.position, self.goal_xy)
        self.initial_distance = self.field.initial_distance
        self.velocity = np.zeros(2)
        self.subgoal_xy = self.goal_xy.copy()
        self.steps = 0
        self.sim_time = self.path_length = 0.
        self.trajectory = [self.position.copy()]
        self.state, self.info = self._observe(False)
        if self.viewer:
            self.viewer.reset(self)
        return self.state.copy(), dict(self.info)

    def _observe(self, collision):
        origin = self.position - .032 * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        directions = np.stack((np.cos(self.beams + self.yaw), np.sin(self.beams + self.yaw)), -1)
        distances = raycast(origin, directions, self.walls)
        ranges = np.clip(distances + self.rng.normal(0, .01, 360), 0, 3.5)
        ranges[distances < .12] = 0.
        self.ranges = ranges
        state, distance, heading = goal_observation(ranges, self.position, self.yaw, self.velocity,
                                                  self.goal_xy, self.v_max, self.w_max)
        collision = collision or ranges.min() < .15
        reached = distance < .1 and not collision
        timeout = self.steps >= self.timeout_steps and not (collision or reached)
        info = dict(x=float(self.position[0]), y=float(self.position[1]), yaw=self.yaw,
                    distance=distance, heading=heading, min_scan=float(ranges.min()), step=self.steps,
                    goal_x=float(self.goal_xy[0]), goal_y=float(self.goal_xy[1]),
                    reached=reached, collision=collision, timeout=timeout, sim_time=self.sim_time,
                    sim_duration=self.action_duration if self.steps else 0.,
                    outcome='collision' if collision else 'success' if reached else 'timeout' if timeout else 'running')
        return state, info

    def low_state(self):
        return goal_observation(self.ranges, self.position, self.yaw, self.velocity,
                                self.subgoal_xy, self.v_max, self.w_max)[0]

    def set_subgoal(self, point):
        self.subgoal_xy = np.asarray(point).copy()

    def astar_distance(self):
        return self.field.distance(self.position)

    def refresh(self):
        if self.viewer:
            self.viewer.update(self)

    def step(self, action):
        self.velocity = np.asarray(action, dtype=np.float64)
        intervals = int(math.ceil(self.action_duration / .01))
        dt = self.action_duration / intervals
        collision = False
        travelled = 0.
        for _ in range(intervals):
            v, w = self.velocity
            turn = w * dt
            self.position += v * dt * np.sinc(turn / (2 * math.pi)) * np.array([
                math.cos(self.yaw + turn / 2), math.sin(self.yaw + turn / 2)])
            self.yaw = (self.yaw + turn + math.pi) % (2 * math.pi) - math.pi
            travelled += abs(v) * dt
            if wall_distance(self.position, self.walls) < .105:
                collision = True
                break
        self.path_length += travelled
        self.sim_time += self.action_duration
        self.steps += 1
        self.trajectory.append(self.position.copy())
        self.state, self.info = self._observe(collision)
        return self.state.copy(), self.info['reached'] or self.info['collision'], self.info['timeout'], dict(self.info)

    def stop(self):
        pass  # Sim2D advances only inside step(); there is no background motion.

    def close(self):
        if self.viewer:
            self.viewer.close()


class IdealSubgoalExecutor:
    """Rotate, then translate a disk; sense only along the realized motion."""
    name = 'ideal'

    def __init__(self,v_reference,w_reference,observation_interval=.2,radius=.105):
        self.v_reference,self.w_reference = v_reference,w_reference
        self.observation_interval,self.radius = observation_interval,radius

    @staticmethod
    def first_collision(start,end,walls,radius):
        delta = end-start
        length2 = float(delta@delta)
        if length2 == 0.:
            return 0. if wall_distance(start,walls) <= radius else math.inf
        # A disk-expanded box is the union of two strips and its four corner disks.
        lower = np.concatenate((walls[:,:2]-[radius,0],walls[:,:2]-[0,radius]))
        upper = np.concatenate((walls[:,2:]+[radius,0],walls[:,2:]+[0,radius]))
        nonzero = abs(delta)>1e-14
        inverse = np.divide(1.,delta,out=np.zeros(2),where=nonzero)
        a,b = (lower-start)*inverse,(upper-start)*inverse
        inside = (start>=lower)&(start<=upper)
        entry = np.where(nonzero,np.minimum(a,b),np.where(inside,-np.inf,np.inf)).max(-1)
        exit_ = np.where(nonzero,np.maximum(a,b),np.where(inside,np.inf,-np.inf)).min(-1)
        box = np.where((exit_>=np.maximum(entry,0))&(entry<=1),np.maximum(entry,0),np.inf).min()
        corners = np.concatenate((walls[:,:2],walls[:,2:],walls[:,[0,3]],walls[:,[2,1]]))
        offset = start-corners
        b = offset@delta
        c = (offset**2).sum(-1)-radius**2
        discriminant = b*b-length2*c
        roots = (-b-np.sqrt(np.maximum(discriminant,0)))/length2
        roots = np.where(c<=0,0.,roots)
        circle = np.where((discriminant>=0)&(roots>=0)&(roots<=1),roots,np.inf).min()
        return float(min(box,circle))

    def execute(self,env,subgoal,mapping,space,exact=False):
        started = env.sim_time
        horizon = env.timeout_steps*env.action_duration
        remaining = max(horizon-started,0.)
        reach_radius = subgoal_reach_radius(env.info['distance'],exact)
        reason = 'running'
        start = env.position.copy()
        delta = np.asarray(subgoal)-start
        distance = float(np.linalg.norm(delta))
        heading = math.atan2(delta[1],delta[0]) if distance>1e-12 else env.yaw
        turn = (heading-env.yaw+math.pi)%(2*math.pi)-math.pi
        rotation_time = abs(turn)/self.w_reference
        env.velocity = np.zeros(2)
        if rotation_time>0.:
            spent = min(rotation_time,remaining)
            env.yaw = (env.yaw+turn*(spent/rotation_time)+math.pi)%(2*math.pi)-math.pi
            env.sim_time += spent
            env.steps = env.sim_time/env.action_duration
            env.state,env.info = env._observe(False)
            mapping.observe(env.ranges,env.position,env.yaw)
            remaining -= spent
            if env.info['outcome']!='running':reason=env.info['outcome']
            elif env.sim_time-started>=env.action_duration:
                reason=subgoal_switch_event(env,space,exact)
                if reason=='running' and distance<reach_radius:reason='subgoal_reached'
        if remaining>0. and distance>1e-12 and reason=='running':
            direction = delta/distance
            minimum_travel = min(distance,max(env.action_duration-(env.sim_time-started),0.)*self.v_reference)
            requested = max(distance-reach_radius+1e-8,minimum_travel)
            travel = min(requested,remaining*self.v_reference)
            end = start+direction*travel
            collision_fraction = self.first_collision(start,end,env.walls,self.radius)
            collision_distance = travel*collision_fraction
            # Stop at first entry into the final goal region, even if a bin overshoots it.
            relative = start-env.goal_xy
            projection = float(relative@direction)
            discriminant = projection**2-float(relative@relative)+.1**2
            goal_distance = math.inf
            if discriminant>=0.:
                entry = -projection-math.sqrt(discriminant)
                if 0.<=entry<=travel:
                    goal_distance = min(entry+1e-8,travel)
            hit = collision_distance <= min(travel,goal_distance)
            stop = max(0.,collision_distance-1e-6) if hit else min(travel,goal_distance)
            samples = np.r_[np.arange(self.observation_interval,stop,self.observation_interval),stop]
            previous = 0.
            for travelled in samples:
                env.position = start+direction*travelled
                env.path_length += travelled-previous
                env.sim_time += (travelled-previous)/self.v_reference
                previous = travelled
                env.steps = env.sim_time/env.action_duration
                env.trajectory.append(env.position.copy())
                env.state,env.info = env._observe(hit and travelled==stop)
                mapping.observe(env.ranges,env.position,env.yaw)
                if env.info['outcome']!='running':reason=env.info['outcome']
                elif env.sim_time-started>=env.action_duration:
                    reason=subgoal_switch_event(env,space,exact)
                    if reason=='running' and np.linalg.norm(env.position-subgoal)<reach_radius:
                        reason='subgoal_reached'
                if reason!='running':break
            remaining = max(horizon-env.sim_time,0.)
        # Very short or zero motion still consumes one nominal control window, unless terminated.
        if reason=='running' and remaining>0. and env.sim_time-started<env.action_duration:
            env.sim_time += min(remaining,env.action_duration-(env.sim_time-started))
            env.steps = env.sim_time/env.action_duration
            env.state,env.info = env._observe(False)
            mapping.observe(env.ranges,env.position,env.yaw)
            reason=env.info['outcome'] if env.info['outcome']!='running' else subgoal_switch_event(env,space,exact)
            if reason=='running' and np.linalg.norm(env.position-subgoal)<reach_radius:reason='subgoal_reached'
        # Clamp roundoff at the physical time limit, not motion beyond that limit.
        if env.sim_time>=horizon-1e-9 and not (env.info['reached'] or env.info['collision']):
            env.sim_time,env.steps = horizon,float(env.timeout_steps)
            env.info.update(timeout=True,outcome='timeout')
            reason='timeout'
        duration = env.sim_time-started
        env.info.update(sim_time=env.sim_time,sim_duration=duration,step=env.steps)
        if env.info['outcome']!='running':reason=env.info['outcome']
        return dict(duration=duration,equivalent_low_steps=duration/env.action_duration,reason=reason)


class NavigationViewer:
    """Rendering consumes cached public observations and Teacher results only."""
    def __init__(self):
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PatchCollection
        from matplotlib.patches import Patch
        self.plt = plt
        self.closed = False
        plt.ion()
        self.figure, self.axis = plt.subplots(figsize=(9, 8))
        self.figure.canvas.mpl_connect('close_event', lambda event: setattr(self, 'closed', True))
        self.axis.set(aspect='equal', xlim=(6.2, -6.2), ylim=(-6.2, 6.2),
                      xlabel='y (m, positive left)', ylabel='x (m, positive up)')
        self.walls = PatchCollection([], facecolor='#444444', alpha=.35)
        self.axis.add_collection(self.walls)
        self.laser = LineCollection([], linewidths=.3, colors='#87c2e5', alpha=.4)
        self.axis.add_collection(self.laser)
        self.path, = self.axis.plot([], [], color='#e67e22', linewidth=1, label='robot trajectory')
        self.robot, = self.axis.plot([], [], 'o', color='#2068bc', label='robot')
        self.heading, = self.axis.plot([], [], color='#2068bc')
        self.goal, = self.axis.plot([], [], '*', color='green', markersize=14, label='final goal')
        self.subgoal, = self.axis.plot([], [], '^', color='#963ec2', markersize=9, label='executed subgoal')
        self.proposal, = self.axis.plot([], [], 'x', color='#d39918', markersize=9, label='sampled fused subgoal')
        self.known = self.axis.scatter([], [], s=7, marker='s', color='#aaaaaa', alpha=.25, label='observed free')
        self.occupied = self.axis.scatter([], [], s=10, marker='s', color='#111111', label='observed occupied')
        self.frontiers = self.axis.scatter([], [], s=8, color='#00aaaa', label='Frontier knowledge (train/eval)')
        self.route, = self.axis.plot([], [], '--', color='#00aaaa', label='knowledge reference route')
        self.teacher, = self.axis.plot([], [], 's', color='#cc3399', label='knowledge subgoal')
        handles, labels = self.axis.get_legend_handles_labels()
        self.axis.legend(handles+[Patch(facecolor='#444444', alpha=.35)], labels+['scene walls (display only)'],
                         loc='upper right', fontsize=7)
        self.text = self.figure.text(.12, .01, '', fontsize=9, family='monospace')
        self.figure.subplots_adjust(bottom=.18)

    def reset(self, env):
        from matplotlib.patches import Rectangle
        if self.closed:
            return
        self.walls.set_paths([Rectangle((y0, x0), y1-y0, x1-x0) for x0,y0,x1,y1 in env.walls])
        self.axis.set_title('{} / seed {}'.format(env.kind, env.seed))
        self.update(env)

    def update(self, env):
        if self.closed:
            return
        trajectory = np.asarray(env.trajectory)
        self.path.set_data(trajectory[:,1], trajectory[:,0])
        self.robot.set_data([env.position[1]], [env.position[0]])
        tip = env.position + .3*np.array([math.cos(env.yaw), math.sin(env.yaw)])
        self.heading.set_data([env.position[1],tip[1]], [env.position[0],tip[0]])
        self.goal.set_data([env.goal_xy[1]], [env.goal_xy[0]])
        self.subgoal.set_data([env.subgoal_xy[1]] if env.info.get('action_valid',True) else [],
                              [env.subgoal_xy[0]] if env.info.get('action_valid',True) else [])
        origin = env.position - .032*np.array([math.cos(env.yaw), math.sin(env.yaw)])
        ends = origin + env.ranges[:,None]*np.stack((np.cos(env.beams+env.yaw),np.sin(env.beams+env.yaw)),-1)
        self.laser.set_segments(np.stack((np.broadcast_to(origin,ends.shape),ends),1)[...,::-1])
        info = env.info
        proposal = info.get('proposal_point', np.empty((0,2)))
        self.proposal.set_data(proposal[:,1],proposal[:,0])
        if 'observed_map' in info:
            mapping = info['observed_map']
            occupancy = mapping.snapshot()
            self.known.set_offsets(mapping.centers(np.argwhere(occupancy==0))[:,::-1])
            self.occupied.set_offsets(mapping.centers(np.argwhere(occupancy==1))[:,::-1])
        else:
            self.known.set_offsets(np.empty((0,2)))
            self.occupied.set_offsets(np.empty((0,2)))
        frontiers = info.get('teacher_frontiers', np.empty((0,2)))
        route = info.get('teacher_path', np.empty((0,2)))
        point = info.get('teacher_point', np.empty((0,2)))
        self.frontiers.set_offsets(frontiers[:,::-1])
        self.route.set_data(route[:,1],route[:,0])
        self.teacher.set_data(point[:,1],point[:,0])
        reward = '{:+.4f}'.format(info['segment_reward']) if 'segment_reward' in info else 'pending'
        self.text.set_text('step={}  final={:.3f}m  subgoal={:.3f}m\nsegment={}  elapsed={:.2f}s  reason={} reward={}\nknowledge={} available={}  invalid={}\nproposal={} corrected={} offset={:.3f}m\nalpha={:.3f} preference={:.3f} floor={:.3f}'.format(
            env.steps,info['distance'],float(np.linalg.norm(env.subgoal_xy-env.position)),
            info.get('segment_steps',0),info.get('segment_elapsed',0.),info.get('subgoal_reason','reset'),reward,
            info.get('knowledge_reason','pending'),info.get('knowledge_available',False),info.get('invalid_reason',''),
            info.get('proposal_invalid_reason',''),info.get('safety_corrected',False),info.get('correction_distance',0.),
            info.get('alpha',0.),info.get('preference',0.),info.get('floor',0.)))
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def close(self):
        self.closed = True
        self.plt.close(self.figure)
