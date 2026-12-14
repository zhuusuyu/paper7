"""Shared low-level inference and subgoal execution for Sim2D and ROS."""
import math

import numpy as np

from td3_core import StudentPolicy, clip_to_disk, goal_features, low_observation, physical_action, read_checkpoint


class ContinuousSubgoalSpace:
    radius = 3.5

    def __init__(self, profile):
        increment = profile['scan_angle_increment']
        beams = profile['scan_angle_min'] + np.arange(profile['scan_beams']) * increment
        self.directions = np.stack((np.cos(beams), np.sin(beams)), axis=-1)
        self.angle_increment = abs(increment)
        self.sensor_offset = profile['sensor_offset']

    @staticmethod
    def minimum_radius(goal_distance):
        return .1 if goal_distance < .5 else .5

    @staticmethod
    def to_world(points, position, yaw):
        s, c = math.sin(yaw), math.cos(yaw)
        return np.asarray(points) @ np.array([[c, s], [-s, c]]) + position

    @staticmethod
    def to_local(points, position, yaw):
        s, c = math.sin(yaw), math.cos(yaw)
        return (np.asarray(points) - position) @ np.array([[c, -s], [s, c]])

    def enforce_minimum(self, point, goal_distance):
        length = float(np.linalg.norm(point))
        return point * (max(length, self.minimum_radius(goal_distance)) / length) if length else point.copy()

    def valid_mask(self, points, mapping, occupancy, ranges, position, yaw, goal_distance):
        points = np.asarray(points).reshape(-1, 2)
        world = self.to_world(points, position, yaw)
        lengths = np.linalg.norm(points, axis=1)
        valid = (mapping.inside(world) & (lengths >= self.minimum_radius(goal_distance) - 1e-6)
                 & (lengths <= self.radius + 1e-6))
        indices = np.flatnonzero(valid)
        cells = mapping.world_to_cells(world[indices])
        indices = indices[occupancy[tuple(cells.T)] == 0]
        valid.fill(False)
        # Chunk the scan sweep to bound temporary arrays even in fully observed rooms.
        for offset in range(0, len(indices), 64):
            batch = indices[offset:offset+64]
            valid[batch] = self.is_safe(points[batch], ranges)
        return valid

    def goal_visible(self, env):
        local, distance, _ = goal_features(env.odom_pos, env.odom_yaw, env.goal_xy)
        return .1 <= distance <= self.radius and bool(self.is_safe(local, env.ranges)[0])

    def is_safe(self,points,ranges):
        points=np.asarray(points,dtype=float).reshape(-1,2)
        lengths = np.linalg.norm(points, axis=1)
        axes = np.divide(points, lengths[:, None], out=np.zeros_like(points), where=lengths[:, None]>0.)
        # Coordinates are relative to the laser, 0.032 m behind base_link.
        start = np.array([-self.sensor_offset, 0.])
        ends = points + start
        radius = .15 + np.maximum(np.linalg.norm(ends, axis=1), abs(self.sensor_offset)) * math.sin(self.angle_increment / 2)
        centers = np.stack((np.broadcast_to(start, ends.shape), ends), 1)
        projection = centers @ self.directions.T
        cross = centers[:, :, 0, None] * self.directions[:, 1] - centers[:, :, 1, None] * self.directions[:, 0]
        discriminant = radius[:, None, None] ** 2 - cross ** 2
        cap_far = projection + np.sqrt(np.maximum(discriminant, 0.))
        far = np.where(discriminant >= 0., np.maximum(cap_far, 0.), 0.).max(1)

        # Slab intersection with the rectangle along the segment.
        normals = np.stack((-axes[:, 1], axes[:, 0]), -1)
        basis = np.stack((axes, normals), 1)
        ray = basis @ self.directions.T
        origin = -(basis @ start)
        lower = np.column_stack((np.zeros(len(points)), -radius))
        upper = np.column_stack((lengths, radius))
        nonzero = abs(ray) > 1e-12
        inverse = np.divide(1., ray, out=np.zeros_like(ray), where=nonzero)
        first = (lower - origin)[:, :, None] * inverse
        second = (upper - origin)[:, :, None] * inverse
        inside = ((origin >= lower) & (origin <= upper))[:, :, None]
        entry = np.where(nonzero, np.minimum(first, second), np.where(inside, -np.inf, np.inf)).max(1)
        exit_ = np.where(nonzero, np.maximum(first, second), np.where(inside, np.inf, -np.inf)).min(1)
        far = np.maximum(far, np.where(exit_ >= np.maximum(entry, 0.), exit_, 0.))
        clear = (np.asarray(ranges)[None] > far).all(1)

        return clear & (lengths>0.) & (lengths<=self.radius+1e-6) & np.isfinite(points).all(-1)


class SubgoalProgress:
    def __init__(self, distance, heading, reach_radius, profile, exact):
        self.exact = exact
        self.reach_radius = reach_radius
        self.distance_anchor = self.best_distance = distance
        self.heading_anchor = self.best_heading = abs(heading)
        self.last_progress = 0.
        self.limit = max(6., 3. + 2 * max(distance - reach_radius, 0.) / profile['v_max']
                         + 2 * abs(heading) / profile['w_max'])

    def update(self, distance, heading, elapsed):
        self.best_distance = min(self.best_distance, distance)
        self.best_heading = min(self.best_heading, abs(heading))
        if (self.distance_anchor - self.best_distance >= (.01 if self.exact else .05)
                or self.heading_anchor - self.best_heading >= math.radians(5 if self.exact else 15)):
            self.distance_anchor, self.heading_anchor = self.best_distance, self.best_heading
            self.last_progress = elapsed
        if distance < self.reach_radius:
            return 'subgoal_reached'
        if elapsed - self.last_progress >= (6. if self.exact else 3.) - 1e-9:
            return 'stalled'
        if elapsed >= self.limit - 1e-9:
            return 'time_limit'
        return 'running'


class FrozenLowTD3Executor:
    """Runs the frozen low actor on CPU even when the high policy uses CUDA."""

    def __init__(self, path, profile, device):
        self.profile = profile
        self.policy = StudentPolicy('low', device, read_checkpoint(path, 'low', profile))
        self.space = ContinuousSubgoalSpace(profile)

    def reset(self, env, mapping):
        mapping.reset()
        mapping.observe(env.ranges, env.odom_pos, env.odom_yaw)
        self.goal_seen = False
        self.goal_near = False

    def action(self, env, goal):
        obs = low_observation(env.ranges, env.odom_pos, env.odom_yaw, env.velocity, goal, self.profile)
        return physical_action(self.policy.action(obs), self.profile)

    def execute(self, env, mapping, action_norm, controller=None, on_step=None):
        """Report the active world-frame subgoal and segment reason after each mapped control step."""
        controller = self.action if controller is None else controller
        _, goal_distance, _ = goal_features(env.odom_pos, env.odom_yaw, env.goal_xy)
        point = self.space.enforce_minimum(np.asarray(action_norm) * self.space.radius, goal_distance)
        executed_action = clip_to_disk(point / self.space.radius)
        subgoal = self.space.to_world(executed_action * self.space.radius, env.odom_pos, env.odom_yaw)
        exact = np.linalg.norm(subgoal - env.goal_xy) < env.goal_radius
        _, distance, heading = goal_features(env.odom_pos, env.odom_yaw, subgoal)
        progress = SubgoalProgress(distance, heading, env.goal_radius if exact else .35, self.profile, exact)
        self.goal_seen |= self.space.goal_visible(env)
        self.goal_near |= goal_distance < .5
        started = env.sim_time
        while True:
            outcome = env.step(controller(env, subgoal))
            mapping.observe(env.ranges, env.odom_pos, env.odom_yaw)
            if outcome != 'running':
                if on_step is not None:
                    on_step(subgoal, outcome)
                return outcome, executed_action
            _, distance, heading = goal_features(env.odom_pos, env.odom_yaw, subgoal)
            reason = progress.update(distance, heading, env.sim_time - started)
            visible = self.space.goal_visible(env)
            near = np.linalg.norm(env.goal_xy - env.odom_pos) < .5
            if not exact:
                if visible and not self.goal_seen:
                    reason = 'goal_visible'
                elif near and not self.goal_near:
                    reason = 'goal_near'
            self.goal_seen |= visible
            self.goal_near |= near
            if on_step is not None:
                on_step(subgoal, reason)
            if reason != 'running':
                return reason, executed_action
