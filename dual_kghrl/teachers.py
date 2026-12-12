"""Static training teachers, loaded only for teacher behavior or teacher tests."""
import math
import numpy as np

from sim2d_env import grid_distances


class FuzzyTeacher:
    def __init__(self, profile):
        angles = profile['scan_angle_min'] + np.arange(profile['scan_beams']) * profile['scan_angle_increment']
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        q = math.pi / 4
        self.masks = ((angles >= -q) & (angles < q), (angles >= q) & (angles < 3*q),
                      (angles >= 3*q) | (angles < -3*q), (angles >= -3*q) & (angles < -q))
        rules = np.array([
            [1, 0, -1, -1, -1], [2, 0, -1, -1, -1], [0, 0, -1, -1, -1],
            [-1, 1, 0, -1, 1], [-1, 1, 1, -1, 0], [-1, 1, 1, -1, 1],
            [-1, 0, 1, -1, -1], [-1, 0, -1, -1, 1],
            [2, 1, 0, -1, -1], [0, 1, -1, -1, 0], [1, 1, 0, -1, -1],
            [-1, 0, -1, 1, -1], [-1, 0, 1, 1, -1], [-1, 0, -1, 1, 1],
            [-1, 1, 0, 1, -1], [-1, 1, -1, 1, 0],
        ])
        self.care = rules >= 0
        index = np.maximum(rules, 0)
        self.centers = index.astype(float)
        self.centers[:, 0] = np.array([-.58, 0., .58])[index[:, 0]]
        self.sigmas = np.full_like(self.centers, .35)
        self.sigmas[:, 0] = np.array([.20, .16, .20])[index[:, 0]]
        self.log_priorities = np.log([1.] * 3 + [2.] * 13)
        self.anchor_actions = np.array([
            [.18, 0.], [.11, .65], [.11, -.65], [.025, 1.], [.025, -1.], [0., 0.],
            [.07, -.75], [.07, .75], [.025, .90], [.025, -.90], [.015, .80],
            [.13, 0.], [.09, -.45], [.09, .45], [.01, .90], [.01, -.90],
        ]) * np.array([profile['v_max']/.22, profile['w_max']/1.5])
        self.limits = np.array([profile['v_max'], profile['w_max']])

    def action(self, ranges, distance_norm, heading_norm):
        near = np.array([ranges[mask].min() for mask in self.masks])
        features = np.r_[heading_norm, np.clip((.70-near)/.55, 0., 1.)]
        memberships = -.5 * ((features - self.centers) / self.sigmas) ** 2
        evidence = np.where(self.care, memberships, np.inf).min(axis=1) + self.log_priorities
        weights = np.exp(evidence - evidence.max())
        physical = (weights @ self.anchor_actions) / weights.sum()
        physical[0] *= .6 + .4 * np.clip(distance_norm / .2, 0., 1.)
        unit = physical / self.limits
        unit[0] = 2. * unit[0] - 1.
        return np.clip(unit, -1., 1.).astype(np.float32)


class FrontierTeacher:
    def __init__(self, space):
        self.space = space
        self.offsets = np.array([(y, x) for y in range(-5, 6) for x in range(-5, 6) if x*x+y*y <= 25])

    def recommend(self, mapping, ranges, position, yaw, goal):
        result = dict(action_norm=np.zeros(2, np.float32), available=False, reason='unavailable',
                      view=dict(frontiers=np.empty((0, 2)), path=np.empty((0, 2))))
        occupancy = mapping.snapshot()
        local_goal = self.space.to_local(goal, position, yaw)
        goal_distance = float(np.linalg.norm(local_goal))
        normalized = (local_goal / self.space.radius).astype(np.float32)
        if self.space.valid_mask(normalized[None] * self.space.radius, mapping, occupancy,
                                 ranges, position, yaw, goal_distance)[0]:
            result.update(action_norm=normalized, available=True, reason='direct_goal')
            result['view']['path'] = np.stack((position, goal))
            return result

        free = occupancy == 0
        root = tuple(mapping.world_to_cells(position))
        if not free[root]:
            result['reason'] = 'robot_not_free'
            return result
        start_distance, _ = grid_distances(free, root, mapping.resolution)
        if mapping.inside(goal) and np.isfinite(start_distance[tuple(mapping.world_to_cells(goal))]):
            target = tuple(mapping.world_to_cells(goal))
            reference = goal
            reason = 'known_goal_route'
        else:
            unknown = occupancy == -1
            frontier = np.zeros_like(free)
            frontier[1:] |= unknown[:-1]
            frontier[:-1] |= unknown[1:]
            frontier[:, 1:] |= unknown[:, :-1]
            frontier[:, :-1] |= unknown[:, 1:]
            cells = np.argwhere(frontier & np.isfinite(start_distance))
            if not len(cells):
                result['reason'] = 'no_reachable_frontier'
                return result
            points = mapping.cells_to_world(cells)
            neighbors = cells[:, None] + self.offsets
            inside = ((neighbors >= 0) & (neighbors < mapping.shape)).all(axis=-1)
            rows, cols = np.clip(neighbors, 0, 59).transpose(2, 0, 1)
            gain = (unknown[rows, cols] & inside).sum(axis=1) / inside.sum(axis=1)
            best = (start_distance[tuple(cells.T)] + np.linalg.norm(points-goal, axis=1) - gain).argmin()
            target, reference = tuple(cells[best]), points[best]
            result['view']['frontiers'] = points
            reason = 'frontier_exploration'

        distance, parent = grid_distances(free, target, mapping.resolution)
        cell, route = root, [root]
        while cell != target:
            cell = tuple(parent[cell])
            route.append(cell)
        path = np.vstack((position, mapping.cells_to_world(route), reference))
        result['view']['path'] = path
        progress = distance[root] - distance
        cells = np.argwhere(np.isfinite(distance) & (progress > .05))
        points = mapping.cells_to_world(cells)
        actions = (self.space.to_local(points, position, yaw) / self.space.radius).astype(np.float32)
        valid = self.space.valid_mask(actions*self.space.radius, mapping, occupancy, ranges,
                                      position, yaw, goal_distance)
        if not valid.any():
            result['reason'] = 'no_safe_local_waypoint'
            return result
        segments, offsets = np.diff(path, axis=0), points[valid, None] - path[:-1]
        fractions = np.clip((offsets * segments).sum(axis=-1) / np.maximum((segments**2).sum(axis=1), 1e-12), 0, 1)
        deviation = np.linalg.norm(offsets - fractions[:, :, None]*segments, axis=-1).min(axis=1)
        scores = progress[tuple(cells[valid].T)] - deviation
        result.update(action_norm=actions[valid][scores.argmax()], available=True, reason=reason)
        return result
