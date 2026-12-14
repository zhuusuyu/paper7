"""Axis-aligned rolling occupancy in the odometry frame."""
import numpy as np


class RollingOccupancyMap:
    shape = (60, 60)
    resolution = 0.2
    free_evidence = -0.60
    hit_evidence = 0.75
    evidence_limit = 2.5
    hit_margin = 0.05
    max_range = 3.5

    def __init__(self, profile):
        self.beams = profile["scan_angle_min"] + np.arange(profile["scan_beams"]) * profile["scan_angle_increment"]
        self.sensor_offset = profile["sensor_offset"]
        self.distances = np.arange(0, self.max_range + 1e-9, self.resolution / 2)
        self.log_odds = np.zeros(self.shape, np.float32)
        self.seen = np.zeros(self.shape, bool)
        self._free_mask = np.zeros(self.shape, dtype=bool)
        self._hit_mask = np.zeros(self.shape, dtype=bool)
        self.origin_cell = np.zeros(2, dtype=int)

    @property
    def origin_xy(self):
        return self.origin_cell * self.resolution

    def reset(self):
        self.log_odds.fill(0)
        self.seen.fill(False)

    def inside(self, points):
        cells = self.world_to_cells(points)
        return ((cells >= 0) & (cells < self.shape)).all(axis=-1)

    def world_to_cells(self, points):
        # Array indices are (row=y, column=x); the origin is stored as (x,y).
        return (np.floor(np.asarray(points) / self.resolution).astype(int) - self.origin_cell)[..., ::-1]

    def cells_to_world(self, cells):
        return (np.asarray(cells)[..., ::-1] + self.origin_cell + 0.5) * self.resolution

    def _follow(self, position):
        origin = np.floor(position / self.resolution).astype(int) - 30
        shift = (origin - self.origin_cell)[::-1]
        if not shift.any():
            return
        source = tuple(slice(max(0, d), max(0, min(n, n+d))) for d, n in zip(shift, self.shape))
        destination = tuple(slice(max(0, -d), max(0, min(n, n-d))) for d, n in zip(shift, self.shape))
        for array in (self.log_odds, self.seen):
            overlap = array[source].copy()
            array.fill(0)
            array[destination] = overlap
        self.origin_cell = origin

    def observe(self, ranges, odom_pos, odom_yaw):
        self._follow(odom_pos)
        sensor = np.asarray(odom_pos) + self.sensor_offset * np.array([np.cos(odom_yaw), np.sin(odom_yaw)])
        angles = self.beams + odom_yaw
        rays = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        hits = ranges < self.max_range - self.hit_margin
        samples = sensor + rays[:, None] * self.distances[None, :, None]
        valid = self.distances[None] <= (ranges - self.resolution / 2 * hits)[:, None]
        free = self.world_to_cells(samples[valid])
        occupied = self.world_to_cells(sensor + rays[hits] * ranges[hits, None])
        free = free[((free >= 0) & (free < self.shape)).all(axis=1)]
        occupied = occupied[((occupied >= 0) & (occupied < self.shape)).all(axis=1)]
        self._free_mask.fill(False)
        self._hit_mask.fill(False)
        self._free_mask[free[:, 0], free[:, 1]] = True
        self._hit_mask[occupied[:, 0], occupied[:, 1]] = True
        self._free_mask[self._hit_mask] = False
        self.log_odds[self._free_mask] += self.free_evidence
        self.log_odds[self._hit_mask] += self.hit_evidence
        self.seen |= self._free_mask | self._hit_mask
        np.clip(self.log_odds, -self.evidence_limit, self.evidence_limit, out=self.log_odds)

    def snapshot(self):
        return np.where(self.seen, self.log_odds >= 0, -1).astype(np.int8)
