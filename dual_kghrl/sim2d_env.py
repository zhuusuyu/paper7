"""Differential-drive Sim2D, procedural geometry and training-only reward distances."""
import heapq
import math
from dataclasses import dataclass, field
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

LOW_SCENARIOS = ('low_clutter', 'low_gap', 'low_corridor')
HIGH_SCENARIOS = ('u_wall', 'dead_end', 'rooms', 'door', 'narrow')
UNSEEN_SCENARIOS = ('compound_rooms', 'compound_trap')


@dataclass
class Obstacles:
    aabb: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))
    obb: np.ndarray = field(default_factory=lambda: np.empty((0, 5)))
    circle: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))

    def __post_init__(self):
        self.aabb = np.asarray(self.aabb, dtype=float).reshape(-1, 4)
        self.obb = np.asarray(self.obb, dtype=float).reshape(-1, 5)
        self.circle = np.asarray(self.circle, dtype=float).reshape(-1, 3)
        self.box_centers = np.concatenate(((self.aabb[:, :2] + self.aabb[:, 2:]) / 2, self.obb[:, :2]))
        self.box_half = np.concatenate(((self.aabb[:, 2:] - self.aabb[:, :2]) / 2, self.obb[:, 2:4]))
        yaw = np.r_[np.zeros(len(self.aabb)), self.obb[:, 4]]
        c, s = np.cos(yaw), np.sin(yaw)
        self.box_axes = np.stack((np.stack((c, s), axis=-1), np.stack((-s, c), axis=-1)), axis=1)


def obstacle_distance(points, obstacles):
    points = np.asarray(points)
    if len(obstacles.box_centers):
        if points.ndim == 1 and not len(obstacles.obb):
            delta = np.maximum(np.maximum(obstacles.aabb[:, :2] - points, points - obstacles.aabb[:, 2:]), 0)
        else:
            local = np.einsum('...bi,bji->...bj', points[..., None, :] - obstacles.box_centers, obstacles.box_axes)
            delta = np.maximum(abs(local) - obstacles.box_half, 0)
        distance = np.linalg.norm(delta, axis=-1).min(axis=-1)
    else:
        distance = np.full(points.shape[:-1], np.inf)
    if len(obstacles.circle):
        circles = np.maximum(np.linalg.norm(points[..., None, :] - obstacles.circle[:, :2], axis=-1) - obstacles.circle[:, 2], 0)
        distance = np.minimum(distance, circles.min(axis=-1))
    return distance


def raycast(origin, directions, obstacles, max_range=3.5):
    distance = np.full(len(directions), max_range, dtype=float)
    if len(obstacles.box_centers):
        if len(obstacles.obb):
            local_origin = np.einsum('bi,bji->bj', origin - obstacles.box_centers, obstacles.box_axes)
            ray = np.einsum('di,bji->dbj', directions, obstacles.box_axes)
            lower = -obstacles.box_half - local_origin
            upper = obstacles.box_half - local_origin
            inside = abs(local_origin) <= obstacles.box_half
        else:
            ray = np.asarray(directions, dtype=obstacles.aabb.dtype)[:, None, :]
            lower = obstacles.aabb[:, :2] - origin
            upper = obstacles.aabb[:, 2:] - origin
            inside = (lower <= 0) & (upper >= 0)
        nonzero = abs(ray) > 1e-12
        inv = np.divide(1., ray, out=np.zeros_like(ray), where=nonzero)
        lo, hi = lower * inv, upper * inv
        entry = np.where(nonzero, np.minimum(lo, hi), np.where(inside, -np.inf, np.inf)).max(axis=-1)
        exit_ = np.where(nonzero, np.maximum(lo, hi), np.where(inside, np.inf, -np.inf)).min(axis=-1)
        entry = np.maximum(entry, 0)
        box_hits = np.where(exit_ >= entry, entry, np.inf)
        distance = np.minimum(distance, box_hits.min(axis=1))
    if len(obstacles.circle):
        offset = origin - obstacles.circle[:, :2]
        projection = directions @ offset.T
        c = np.square(offset).sum(axis=-1) - obstacles.circle[:, 2] ** 2
        discriminant = projection**2 - c
        root = -projection - np.sqrt(np.maximum(discriminant, 0))
        circle_hits = np.where(c <= 0, 0., np.where((discriminant >= 0) & (root >= 0), root, np.inf))
        distance = np.minimum(distance, circle_hits.min(axis=1))
    return distance


def outer_walls(half):
    lo, hi = -half + .1, half - .1
    return [[lo-.2, lo-.2, lo, hi+.2], [hi, lo-.2, hi+.2, hi+.2],
            [lo, lo-.2, hi, lo], [lo, hi, hi, hi+.2]]


def low_layout(kind, rng):
    walls = outer_walls(3.)
    circles, angled = [], []
    if kind == 'low_clutter':
        center = rng.uniform(-.45, .45, 2)
        distance = rng.uniform(2., 3.5)
        angle = rng.uniform(-.45, .45)
        direction = np.array([math.cos(angle), math.sin(angle)])
        start = center - .5 * distance * direction
        goal = center + .5 * distance * direction
        fractions = np.array([.5] if rng.random() < .5 else [.35, .65])
        circles = [[*point, rng.uniform(.16, .24)] for point in start + fractions[:, None] * (goal - start)]
        axis = np.linspace(-2.4, 2.4, 9)
        slots = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        slots = rng.permutation(slots + rng.uniform(-.14, .14, slots.shape))
        anchor_clearance = np.linalg.norm(slots[:, None] - (start, goal), axis=-1).min(axis=1)
        along = np.clip((slots - start) @ direction, 0., distance)
        route_clearance = np.linalg.norm(slots - start - along[:, None] * direction, axis=1)
        slots = slots[(anchor_clearance > .72) & (route_clearance > .40)]
        extra = rng.integers(8, 15) - len(fractions)
        circles.extend([*point, rng.uniform(.12, .30)] for point in slots[:extra])
        angled = [[*point, rng.uniform(.23, .33), .065, rng.uniform(-math.pi, math.pi)]
                  for point in slots[extra:extra+rng.integers(2, 5)]]
    elif kind == 'low_gap':
        gap = rng.uniform(.55, .90)
        length = 2 * rng.uniform(.45, .65)
        x, y = center = rng.uniform(-.35, .35, 2)
        walls += [[x-.09, y-gap/2-length, x+.09, y-gap/2],
                  [x-.09, y+gap/2, x+.09, y+gap/2+length]]
        max_tilt = math.asin(.35 / 1.7)
        tilt = rng.uniform(-max_tilt, max_tilt)
        direction = np.array([math.cos(tilt), math.sin(tilt)])
        approach, departure = rng.uniform(1. / direction[0], 1.7, 2)
        start = center - approach * direction
        goal = center + departure * direction
    else:
        x, y = rng.uniform(-.3, .3, 2)
        half_length = rng.uniform(.60, .80)
        walls.append([x-.10, y-half_length, x+.10, y+half_length])
        start = [x-rng.uniform(1.1, 1.7), y]
        goal = [x+rng.uniform(1.1, 1.7), y]
        slots = np.array([[-2.13, -1.70], [-2.13, 1.70], [2.13, -1.70], [2.13, 1.70]])
        positions = slots[rng.choice(len(slots), rng.integers(2, 4), replace=False)]
        circles = [[*point, rng.uniform(.14, .24)]
                   for point in positions + rng.uniform(-.20, .20, positions.shape)]
    return walls, angled, circles, start, goal, rng.uniform(-math.pi, math.pi)


def make_layout(kind, seed):
    layout, _ = _sample_layout(kind, seed, .105)
    return layout


def _sample_layout(kind, seed, collision_radius):
    rng = np.random.default_rng(seed)
    if kind != 'low_clutter':
        return _layout_candidate(kind, rng), None
    for _ in range(16):
        layout = _layout_candidate(kind, rng)
        obstacles, start, goal, _ = layout
        if obstacle_distance([start, goal], obstacles).min() <= .35:
            continue
        try:
            field = DistanceField(obstacles, start, goal, 3., collision_radius)
        except DisconnectedLayout:
            continue
        return layout, field
    raise ValueError('Could not generate a connected low_clutter layout for seed {}'.format(seed))


def _layout_candidate(kind, rng):
    if kind in LOW_SCENARIOS:
        walls, angled, circles, start, goal, yaw = low_layout(kind, rng)
    else:
        walls, start, goal, yaw = high_layout(kind, rng)
        angled, circles = [], []
        if kind == 'compound_rooms':
            for sx in (-1, 1):
                for sy in (-1, 1):
                    centers = [(sx*x, sy*y) for x, y in ((1.0, 4.3), (4.6, 1.05), (5.05, 4.4))]
                    for index in rng.choice(3, size=int(rng.integers(2, 4)), replace=False):
                        x, y = np.array(centers[index]) + rng.uniform(-.14, .14, 2)
                        if rng.random() < .5:
                            circles.append([x, y, rng.uniform(.18, .30)])
                        else:
                            angled.append([x, y, .31, .09, rng.uniform(-math.pi, math.pi)])
        elif kind == 'compound_trap':
            # The staggered exterior partitions form a bent corridor from the U exit.
            walls += [[1.7, 2.9, 5.9, 3.1], [-5.9, 4.15, 3.9, 4.35],
                      [4.8, 3.1, 5.0, 5.9]]
            circles = [[2.9, rng.uniform(-.5, .2), .25], [-3.1, rng.uniform(.5, 1.1), .26]]
            goal = [4.3, 5.05]
    quarter = int(rng.integers(4))
    angle = quarter * math.pi / 2
    rotation = np.array([[round(math.cos(angle)), -round(math.sin(angle))],
                         [round(math.sin(angle)), round(math.cos(angle))]])
    walls = np.asarray(walls, dtype=float)
    corners = np.stack((walls[:, :2], walls[:, 2:], walls[:, [0, 3]], walls[:, [2, 1]]), axis=1) @ rotation.T
    walls = np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1)
    angled = np.asarray(angled, dtype=float).reshape(-1, 5)
    circles = np.asarray(circles, dtype=float).reshape(-1, 3)
    angled[:, :2] = angled[:, :2] @ rotation.T
    angled[:, 4] += angle
    circles[:, :2] = circles[:, :2] @ rotation.T
    return Obstacles(walls, angled, circles), rotation @ start, rotation @ goal, wrap_angle(yaw + angle)


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def high_layout(kind, rng):
    width = float(rng.uniform(.6, 1.2))
    walls = [[-6.1, -6.1, -5.9, 6.1], [5.9, -6.1, 6.1, 6.1],
             [-5.9, -6.1, 5.9, -5.9], [-5.9, 5.9, 5.9, 6.1]]
    if kind in ('u_wall', 'dead_end', 'compound_trap'):
        half = float(rng.uniform(1.2, 2.)) if kind != 'dead_end' else width / 2 + .1
        bottom = -2. if kind != 'dead_end' else -3.
        top = float(rng.uniform(1.6, 2.4))
        walls += [[-half - .1, bottom, -half + .1, top], [half - .1, bottom, half + .1, top],
                  [-half - .1, bottom - .2, half + .1, bottom]]
        start = [0., bottom + .8]
        goal = [0., bottom - 1.5] if kind != 'dead_end' else [3., -2.2]
        yaw = -math.pi / 2
    elif kind in ('rooms', 'compound_rooms'):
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
    return walls, start, goal, yaw


def grid_distances(free, start, resolution):
    """Eight-connected distance and predecessor fields without corner cutting."""
    distances = np.full(free.shape, np.inf)
    parent = np.full((*free.shape, 2), -1, np.int16)
    if not free[start]:
        return distances, parent
    distances[start] = 0.
    queue = [(0., *start)]
    straight, diagonal = resolution, resolution * math.sqrt(2.)
    neighbors = ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while queue:
        cost, row, col = heapq.heappop(queue)
        if cost > distances[row, col]:
            continue
        for dy, dx in neighbors:
            y, x = row + dy, col + dx
            if not (0 <= y < free.shape[0] and 0 <= x < free.shape[1]) or not free[y, x]:
                continue
            if dy and dx and not (free[y, col] and free[row, x]):
                continue
            value = cost + (diagonal if dy and dx else straight)
            if value < distances[y, x]:
                distances[y, x], parent[y, x] = value, (row, col)
                heapq.heappush(queue, (value, y, x))
    return distances, parent


class DisconnectedLayout(ValueError):
    """No traversable grid path between the task anchors."""


class DistanceField:
    """True shortest grid distance for training rewards and the SPL baseline."""
    def __init__(self, obstacles, start, goal, half, radius):
        resolution = .15 if half == 3. else .2
        centers = np.linspace(-half + resolution/2, half - resolution/2, round(2*half/resolution))
        x, y = np.meshgrid(centers, centers)
        points = np.stack((x, y), axis=-1)
        free = obstacle_distance(points, obstacles) > radius + .04
        cells = np.argwhere(free)
        xy = points[free]
        goal_cell = tuple(cells[np.square(xy-goal).sum(axis=1).argmin()])
        start_cell = tuple(cells[np.square(xy-start).sum(axis=1).argmin()])
        distance, _ = grid_distances(free, goal_cell, resolution)
        self.initial_distance = float(distance[start_cell])
        if not np.isfinite(self.initial_distance):
            raise DisconnectedLayout('Generated start and goal are disconnected')
        connected = np.isfinite(distance)
        self.positions, self.values = points[connected], distance[connected]

    def distance(self, position):
        return float(self.values[np.square(self.positions - position).sum(axis=1).argmin()])


class Sim2DEnv:
    def __init__(self, profile, timeout_steps, domain_rand=False, odom_drift=False, reward_field=False,
                 goal_radius=.15):
        self.profile = profile
        self.timeout_steps = timeout_steps
        self.domain_rand, self.odom_drift = domain_rand, odom_drift
        self.reward_field = reward_field
        self.goal_radius = goal_radius
        self.beams = profile['scan_angle_min'] + np.arange(profile['scan_beams']) * profile['scan_angle_increment']
        self.duration = profile['action_duration']
        self.substeps = round(self.duration / .01)

    def reset(self, kind, seed):
        layout, field = _sample_layout(kind, seed, self.profile['collision_radius'])
        self.obstacles, start, self.goal_xy, yaw = layout
        self.true_pos = start.copy()
        self.odom_pos = start.copy()
        self.true_yaw = self.odom_yaw = yaw
        self.true_velocity = np.zeros(2)
        self.velocity = np.zeros(2)
        self.steps, self.path_length, self.sim_time = 0, 0., 0.
        self.outcome = 'running'
        if obstacle_distance(np.array([start, self.goal_xy]), self.obstacles).min() <= .28:
            raise ValueError('Task anchors lack clearance: {} {}'.format(kind, seed))
        if field is None:
            field = DistanceField(self.obstacles, start, self.goal_xy, 3. if kind in LOW_SCENARIOS else 6.,
                                  self.profile['collision_radius'])
        self.initial_distance = field.initial_distance
        self.field = field if self.reward_field else None
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        bias_limit = np.array([.012, .006])
        self.bias = self.rng.uniform(-bias_limit, bias_limit) if self.odom_drift else np.zeros(2)
        if self.domain_rand:
            self.gain = self.rng.uniform(.9, 1.05, 2)
            self.acceleration = np.array([.5, 3.]) * self.rng.uniform(.75, 1.25, 2)
            self.scan_sigma = self.rng.uniform(.005, .02)
            self.dropout = self.rng.uniform(0., .03)
        else:
            self.gain = np.ones(2)
            self.acceleration = np.array([.5, 3.])
            self.scan_sigma, self.dropout = .01, 0.
        self._sense()

    def _sense(self):
        sensor = self.true_pos + self.profile['sensor_offset'] * np.array([math.cos(self.true_yaw), math.sin(self.true_yaw)])
        angles = self.beams + self.true_yaw
        directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        distances = raycast(sensor, directions, self.obstacles, self.profile['scan_max'])
        ranges = np.clip(distances + self.rng.normal(0., self.scan_sigma, distances.size), 0., self.profile['scan_max'])
        if self.domain_rand:
            ranges[self.rng.random(distances.size) < self.dropout] = self.profile['scan_max']
        ranges[distances < .12] = 0.
        self.ranges = ranges.astype(np.float32)

    def step(self, command):
        desired = np.asarray(command) * self.gain
        dt = self.duration / self.substeps
        limit = self.acceleration * dt
        collision = False
        ds_odom, dtheta_odom = 0., 0.
        for _ in range(self.substeps):
            self.true_velocity += np.clip(desired - self.true_velocity, -limit, limit)
            ds, dtheta = self.true_velocity * dt
            angle = self.true_yaw + dtheta / 2
            self.true_pos += ds * np.sinc(dtheta / (2 * math.pi)) * np.array([math.cos(angle), math.sin(angle)])
            self.true_yaw = wrap_angle(self.true_yaw + dtheta)
            self.path_length += abs(ds)
            ds_est, turn_est = (1 + self.bias) * np.array([ds, dtheta])
            if self.odom_drift:
                ds_est += self.rng.normal(0., .005 * abs(ds))
                turn_est += self.rng.normal(0., .005 * abs(dtheta) + .001 * abs(ds))
            angle = self.odom_yaw + turn_est / 2
            self.odom_pos += ds_est * np.sinc(turn_est / (2 * math.pi)) * np.array([math.cos(angle), math.sin(angle)])
            self.odom_yaw = wrap_angle(self.odom_yaw + turn_est)
            ds_odom += ds_est
            dtheta_odom += turn_est
            if obstacle_distance(self.true_pos, self.obstacles) < self.profile['collision_radius']:
                collision = True
                break
        self.velocity = np.array([ds_odom, dtheta_odom]) / self.duration
        self.steps += 1
        self.sim_time = self.steps * self.duration
        self._sense()
        if collision or self.ranges.min() < .15:
            self.outcome = 'collision'
        elif np.linalg.norm(self.true_pos - self.goal_xy) < self.goal_radius:
            self.outcome = 'success'
        elif self.steps >= self.timeout_steps:
            self.outcome = 'timeout'
        return self.outcome

    def astar_distance(self):
        return self.field.distance(self.true_pos)


def export_world(path, kind, seed):
    obstacles, start, goal, yaw = make_layout(kind, seed)
    sdf = ET.Element('sdf', version='1.6')
    world = ET.SubElement(sdf, 'world', name='default')
    for name in ('sun', 'ground_plane'):
        ET.SubElement(ET.SubElement(world, 'include'), 'uri').text = 'model://' + name
    physics = ET.SubElement(world, 'physics', name='default_physics', type='ode')
    ET.SubElement(physics, 'max_step_size').text = '.001'
    specs = [(center, angle, 'box', {'size': '{} {} 1'.format(*(half * 2))})
             for center, half, angle in zip(obstacles.box_centers, obstacles.box_half,
                                            np.r_[np.zeros(len(obstacles.aabb)), obstacles.obb[:, 4]])]
    specs += [(circle[:2], 0., 'cylinder', {'radius': str(circle[2]), 'length': '1'})
              for circle in obstacles.circle]
    for i, (center, angle, shape, values) in enumerate(specs):
        model = ET.SubElement(world, 'model', name='obstacle_{}'.format(i))
        ET.SubElement(model, 'static').text = 'true'
        ET.SubElement(model, 'pose').text = '{} {} .5 0 0 {}'.format(*center, angle)
        link = ET.SubElement(model, 'link', name='link')
        for tag in ('collision', 'visual'):
            geom = ET.SubElement(ET.SubElement(ET.SubElement(link, tag, name=tag), 'geometry'), shape)
            for key, value in values.items():
                ET.SubElement(geom, key).text = value
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(sdf).write(path, encoding='utf-8', xml_declaration=True)
    return start, goal, yaw
