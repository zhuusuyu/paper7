"""Numerical and workflow regressions for Dual-Level Light KGHRL-TD3."""
import argparse
import contextlib
import io
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from executors import ContinuousSubgoalSpace, FrozenLowTD3Executor, SubgoalProgress
from memory_map import RollingOccupancyMap
from ros_deploy import GazeboRobot, RealRobot
from schedule import TeacherDecayScheduler
from sim2d_env import (DistanceField, HIGH_SCENARIOS, LOW_SCENARIOS, UNSEEN_SCENARIOS, Obstacles,
                       Sim2DEnv, export_world, make_layout, obstacle_distance, raycast)
from td3_core import (BaseTD3Agent, HighActor, HighReplayBuffer, HighTwinCritic, LowActor,
                      LowTwinCritic, StudentPolicy, high_observation, high_tensors, load_profile, radial_squash)
from teachers import FrontierTeacher, FuzzyTeacher
from train_high import HighTask
from train_low import LowTask, evaluate, evaluation_tasks, run, training_parser

PROFILE = load_profile()


class GeometryTests(unittest.TestCase):
    def test_aabb_obb_circle_distances_and_rays(self):
        points = np.array([[0., 0.], [3., 1.], [1., 0.], [3., 3.]])
        rays = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        aabb = Obstacles(aabb=[[1., -1., 2., 1.]])
        np.testing.assert_allclose(obstacle_distance(points, aabb), [1., 1., 0., math.sqrt(5)])
        np.testing.assert_allclose(raycast(np.zeros(2), rays, aabb), [1., 3.5, 3.5, 3.5])
        angle = math.pi/4
        major = np.array([math.cos(angle), math.sin(angle)])
        minor = np.array([-math.sin(angle), math.cos(angle)])
        obb = Obstacles(obb=[[0., 0., 1., .5, angle]])
        np.testing.assert_allclose(obstacle_distance([major*2., minor*1.5, major*.5], obb), [1., 1., 0.])
        np.testing.assert_allclose(raycast(major*2., np.array([-major, major]), obb), [1., 3.5])
        circle = Obstacles(circle=[[2., 0., .5], [0., 2., .25]])
        np.testing.assert_allclose(obstacle_distance(points[:3], circle), [1.5, math.sqrt(2)-.5, .5])
        np.testing.assert_allclose(raycast(np.zeros(2), rays, circle), [1.5, 3.5, 1.75, 3.5])
        mixed = Obstacles(aabb=aabb.aabb, obb=[[0., 1., .4, .4, angle]], circle=circle.circle)
        np.testing.assert_allclose(raycast(np.zeros(2), rays, mixed), [1., 3.5, 1.-.4*math.sqrt(2), 3.5])

    def test_aabb_fast_paths_match_general_geometry(self):
        boxes = Obstacles(aabb=[[.7, -1.2, 1.9, 1.4], [-2.8, .2, -1.1, .9]])
        rotated = Obstacles(obb=np.column_stack((boxes.box_centers, boxes.box_half, [0., 0.])))
        rng = np.random.default_rng(34)
        points = rng.uniform(-3., 3., (32, 2))
        rays = rng.normal(size=(360, 2))
        rays[:2] = [(1., 0.), (0., -1.)]
        rays = (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)
        np.testing.assert_allclose([obstacle_distance(point, boxes) for point in points],
                                   obstacle_distance(points, boxes), rtol=0, atol=1e-12)
        for origin in points:
            np.testing.assert_allclose(raycast(origin, rays, boxes), raycast(origin, rays, rotated),
                                       rtol=0, atol=1e-12)
        self.assertTrue(np.isinf(obstacle_distance(points, Obstacles())).all())
        np.testing.assert_array_equal(raycast(points[0], rays, Obstacles()), np.full(360, 3.5))

    def test_task_geometry_connectivity_and_export(self):
        for scenarios in (LOW_SCENARIOS, HIGH_SCENARIOS, UNSEEN_SCENARIOS):
            for scenario in scenarios:
                for seed in (3, 4, 8, 30):
                    obstacles, start, goal, _ = make_layout(scenario, seed)
                    self.assertGreater(obstacle_distance([start, goal], obstacles).min(), .28)
                    field = DistanceField(obstacles, start, goal, 3. if scenario in LOW_SCENARIOS else 6., .105)
                    self.assertGreater(field.distance(start), 0.)
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)/'world.sdf'
            export_world(path, 'low_clutter', 3)
            world = ET.parse(path)
            self.assertIsNotNone(world.find('.//cylinder'))
            self.assertIsNotNone(world.find('.//box'))
            self.assertTrue(any(abs(float(pose.text.split()[-1])) > .05 for pose in world.findall('.//model/pose')))

    def test_acceleration_and_dual_pose(self):
        clean = Sim2DEnv(PROFILE, 10)
        drift = Sim2DEnv(PROFILE, 10, odom_drift=True)
        for env in (clean, drift):
            env.reset('low_clutter', 3)
            if env is drift:
                self.assertTrue((abs(env.bias) <= [.012, .006]).all())
                env.rng = Mock(wraps=env.rng)
            env.step([.2, .4])
            self.assertAlmostEqual(env.true_velocity[0], .1)
        np.testing.assert_allclose(clean.odom_pos, clean.true_pos, atol=1e-12)
        self.assertAlmostEqual(clean.odom_yaw, clean.true_yaw)
        np.testing.assert_array_equal(drift.true_pos, clean.true_pos)
        self.assertGreater(np.linalg.norm(drift.odom_pos - drift.true_pos), 0.)
        calls = drift.rng.normal.call_args_list
        self.assertAlmostEqual(calls[0].args[1], .005 * .00005)
        self.assertAlmostEqual(calls[1].args[1], .005 * .0003 + .001 * .00005)
        clean = Sim2DEnv(PROFILE, 1)
        clean.reset('low_clutter', 3)
        self.assertEqual(clean.step([0., 0.]), 'timeout')

    def test_low_initial_headings_vary(self):
        for scenario in LOW_SCENARIOS:
            errors = []
            for seed in range(12):
                _, start, goal, yaw = make_layout(scenario, seed)
                delta = goal-start
                self.assertTrue(-math.pi <= yaw <= math.pi)
                error = (yaw-math.atan2(delta[1], delta[0])+math.pi) % (2*math.pi)-math.pi
                errors.append(error)
            self.assertGreater(np.std(errors), .8)
            self.assertTrue(any(abs(error) > math.pi/2 for error in errors))

    def test_low_clutter_has_one_or_two_local_blockers(self):
        for seed in range(16):
            with self.subTest(seed=seed):
                geometry, start, goal, _ = make_layout('low_clutter', seed)
                distance = np.linalg.norm(goal-start)
                direction = (goal-start) / distance
                self.assertTrue(2. <= distance <= 3.5)
                self.assertTrue(8 <= len(geometry.circle) <= 14)
                self.assertTrue(2 <= len(geometry.obb) <= 4)
                self.assertEqual(len(geometry.aabb), 4)
                self.assertGreater(obstacle_distance([start, goal], geometry).min(), .35)
                offsets = geometry.circle[:, :2] - start
                along = np.clip(offsets @ direction, 0., distance)
                route_clearance = np.linalg.norm(offsets - along[:, None] * direction, axis=1)
                blockers = route_clearance <= geometry.circle[:, 2]
                self.assertIn(np.count_nonzero(blockers), (1, 2))
                self.assertLess(raycast(start, direction[None], geometry, distance)[0], distance)
                remaining = Obstacles(geometry.aabb, geometry.obb, geometry.circle[~blockers])
                self.assertAlmostEqual(raycast(start, direction[None], remaining, distance)[0], distance)

    def test_low_gap_has_two_short_walls_and_clear_passage(self):
        for seed in range(16):
            with self.subTest(seed=seed):
                geometry, start, goal, _ = make_layout('low_gap', seed)
                self.assertEqual(len(geometry.aabb), 6)
                self.assertEqual(len(geometry.obb) + len(geometry.circle), 0)
                walls = geometry.aabb[4:]
                sizes = walls[:, 2:] - walls[:, :2]
                long_axis = int(np.argmax(sizes[0]))
                normal_axis = 1 - long_axis
                self.assertTrue(((.9 <= sizes[:, long_axis]) & (sizes[:, long_axis] <= 1.3)).all())
                np.testing.assert_allclose(sizes[0], sizes[1])
                first, second = walls[np.argsort(walls[:, long_axis])]
                gap = second[long_axis] - first[long_axis+2]
                self.assertTrue(.55 <= gap <= .9)
                center = (walls[:, :2] + walls[:, 2:]).mean(axis=0) / 2
                endpoints = np.array([start, goal]) - center
                self.assertLess(np.prod(endpoints[:, normal_axis]), 0.)
                ranges = np.linalg.norm(endpoints, axis=1)
                self.assertTrue(((1. <= ranges) & (ranges <= 1.7)).all())
                self.assertLessEqual(np.abs(endpoints[:, long_axis]).max(), .35)
                self.assertTrue(2. <= np.linalg.norm(goal-start) <= 3.4)
                self.assertGreater(obstacle_distance(np.linspace(start, goal, 101), geometry).min(), .15)

    def test_low_corridor_has_one_board_with_two_open_ends(self):
        for seed in range(16):
            with self.subTest(seed=seed):
                geometry, start, goal, _ = make_layout('low_corridor', seed)
                self.assertEqual(len(geometry.aabb), 5)
                self.assertEqual(len(geometry.obb), 0)
                self.assertIn(len(geometry.circle), (2, 3))
                distance = np.linalg.norm(goal-start)
                self.assertTrue(2.2 <= distance <= 3.4)
                self.assertLess(raycast(start, ((goal-start)/distance)[None], geometry, distance)[0], distance)
                board = geometry.aabb[-1]
                length = (board[2:] - board[:2]).max()
                self.assertTrue(1.2 <= length <= 1.6)
                self.assertGreater(obstacle_distance(geometry.circle[:, :2], Obstacles(aabb=[board])).min(), 1.)
                center = (board[:2] + board[2:]) / 2
                lateral = np.array([-(goal-start)[1], (goal-start)[0]]) / distance
                for side in (-1, 1):
                    waypoint = center + side * (length/2 + .45) * lateral
                    detour = np.concatenate((np.linspace(start, waypoint, 101), np.linspace(waypoint, goal, 101)))
                    self.assertGreater(obstacle_distance(detour, geometry).min(), .15)

    def test_geodesic_spl_and_evaluation_discard_reward_field(self):
        task = LowTask(Sim2DEnv(PROFILE, 2))
        layout, start, goal, _ = make_layout('u_wall', 3)
        reference = DistanceField(layout, start, goal, 6., .105).initial_distance
        self.assertGreater(reference, np.linalg.norm(goal-start) + 1.)

        def finish(action, training):
            task.env.outcome = 'success'
            task.env.path_length = reference * 1.25
            return task.state(), 0., action

        with patch.object(task, 'step', side_effect=finish), contextlib.redirect_stdout(io.StringIO()):
            metrics, rows = evaluate(task, [('u_wall', 3)], lambda _: np.zeros(2), 'student')
        self.assertEqual(rows[0]['reference_distance'], reference)
        self.assertAlmostEqual(metrics['spl'], .8)
        self.assertIsNone(task.env.field)

    def test_level_goal_radii(self):
        for radius, result in ((.15, 'running'), (.20, 'success')):
            env = Sim2DEnv(PROFILE, 5, goal_radius=radius)
            env.reset('u_wall', 3)
            env.goal_xy = env.true_pos + [.175, 0.]
            self.assertEqual(env.step([0., 0.]), result)


class ROSObservationTests(unittest.TestCase):
    @staticmethod
    def odometry(x=0., y=0., yaw=0.):
        pose = Record(position=Record(x=x, y=y),
                      orientation=Record(x=0., y=0., z=math.sin(yaw/2), w=math.cos(yaw/2)))
        return Record(pose=Record(pose=pose),
                      twist=Record(twist=Record(linear=Record(x=0.), angular=Record(z=0.))))

    def test_real_invalid_returns_and_two_physical_beams(self):
        scan = Record(ranges=np.full(360, 2.), angle_min=0., angle_increment=2*math.pi/360)
        scan.ranges[:6] = [0., np.nan, np.inf, -np.inf, -1., 4.]
        scan.ranges[6] = .09
        real = RealRobot(Mock(), PROFILE, [4., 0.], 10, Mock(), Mock())
        real.check_scan(scan)
        real.begin(scan, self.odometry())
        np.testing.assert_array_equal(real.ranges[:6], np.full(6, 3.5))
        self.assertAlmostEqual(real.ranges[6], .09)
        self.assertEqual(real.outcome, 'running')
        scan.ranges[200] = .14
        real.observe(scan, self.odometry())
        self.assertEqual(real.outcome, 'collision')

        gazebo = GazeboRobot(Mock(), PROFILE, [4., 0.], 10, Mock(), Mock())
        gazebo.check_scan(scan)
        gazebo.begin(scan, self.odometry())
        self.assertEqual(gazebo.ranges[0], 0.)
        self.assertEqual(gazebo.outcome, 'collision')

    def test_real_nearest_angles_and_no_collision_from_duplicate(self):
        real = RealRobot(Mock(), PROFILE, [4., 0.], 10, Mock(), Mock())
        for count in (180, 720):
            increment = 2*math.pi/count
            scan = Record(ranges=np.full(count, 2.), angle_min=-math.pi/2, angle_increment=increment)
            scan.ranges[count//4] = .10
            real.check_scan(scan)
            real.begin(scan, self.odometry())
            self.assertEqual(real.ranges.shape, (360,))
            self.assertEqual(real.outcome, 'running')
            actual = scan.angle_min + np.arange(count)*increment
            target = np.arange(360)*PROFILE['scan_angle_increment']
            differences = abs((target[:, None]-actual + math.pi) % (2*math.pi)-math.pi)
            np.testing.assert_allclose(differences[np.arange(360), real.scan_indices], differences.min(axis=1))
            if count == 180:
                self.assertGreater(np.count_nonzero(real.ranges < .15), 1)

    def test_relative_and_absolute_goal_frames(self):
        scan = Record(ranges=np.full(360, 3.5), angle_min=0., angle_increment=2*math.pi/360)
        start = self.odometry(4., 7., math.pi/2)
        moved = self.odometry(4., 7.83, math.pi/2)
        for frame in ('relative', 'odom'):
            goal = [1., 0.] if frame == 'relative' else [4., 8.]
            real = RealRobot(Mock(), PROFILE, goal, 10, Mock(), Mock(), goal_radius=.20, goal_frame=frame)
            real.startup_samples = Mock(return_value=(scan, start))
            with patch('ros_deploy.threading.Thread'):
                real.reset()
            expected = [0., 0.] if frame == 'relative' else [4., 7.]
            np.testing.assert_allclose(real.odom_pos, expected)
            self.assertAlmostEqual(real.odom_yaw, 0. if frame == 'relative' else math.pi/2)
            real.observe(scan, moved)
            self.assertEqual(real.outcome, 'success')


class MapAndTeachersTests(unittest.TestCase):
    def test_occupancy_masks_match_unique_and_hit_priority(self):
        mapping = RollingOccupancyMap(PROFILE)
        reference = RollingOccupancyMap(PROFILE)
        rng = np.random.default_rng(82)
        position = np.array([.05, .06])
        scan = np.full(360, 3.5, dtype=np.float32)
        scan[0] = .32
        frames = [(scan, position, 0.)] * 4
        frames += [(rng.uniform(.13, 4., 360).clip(max=3.5).astype(np.float32),
                    p, rng.uniform(-math.pi, math.pi))
                   for p in rng.uniform(-1., 1., (12, 2))]
        frames.append((np.full(360, 3.5, dtype=np.float32), np.array([42., -40.]), 1.))
        for index, (ranges, odom, yaw) in enumerate(frames):
            reference._follow(odom)
            sensor = odom + reference.sensor_offset * np.array([np.cos(yaw), np.sin(yaw)])
            angles = reference.beams + yaw
            rays = np.column_stack((np.cos(angles), np.sin(angles)))
            hits = ranges < reference.max_range - reference.hit_margin
            samples = sensor + rays[:, None] * reference.distances[None, :, None]
            valid = reference.distances[None] <= (ranges - reference.resolution / 2 * hits)[:, None]
            endpoints = sensor + rays[hits] * ranges[hits, None]
            free = reference.world_to_cells(samples[valid])
            occupied = reference.world_to_cells(endpoints)
            free = free[((free >= 0) & (free < reference.shape)).all(axis=1)]
            occupied = occupied[((occupied >= 0) & (occupied < reference.shape)).all(axis=1)]
            free_ids = np.unique(free[:, 0] * reference.shape[1] + free[:, 1])
            hit_ids = np.unique(occupied[:, 0] * reference.shape[1] + occupied[:, 1])
            previous_hits = reference.log_odds.flat[hit_ids].copy()
            reference.log_odds.flat[free_ids] += reference.free_evidence
            reference.log_odds.flat[hit_ids] = previous_hits + reference.hit_evidence
            reference.seen.flat[free_ids] = True
            reference.seen.flat[hit_ids] = True
            np.clip(reference.log_odds, -reference.evidence_limit, reference.evidence_limit, out=reference.log_odds)

            mapping.observe(ranges, odom, yaw)
            np.testing.assert_array_equal(mapping.log_odds, reference.log_odds)
            np.testing.assert_array_equal(mapping.seen, reference.seen)
            np.testing.assert_array_equal(mapping.snapshot(), reference.snapshot())
            if index == 0:
                self.assertEqual(len(np.intersect1d(free_ids, hit_ids)), 1)
                self.assertEqual(mapping.log_odds.flat[hit_ids[0]], reference.hit_evidence)

    def test_map_rolling_alignment_new_edges_and_large_jump(self):
        mapping = RollingOccupancyMap(PROFILE)
        wall = np.array([2.31, -.55])
        mapping._follow(np.array([0., 0.]))
        cell = tuple(mapping.world_to_cells(wall))
        mapping.seen[cell], mapping.log_odds[cell] = True, 2.5
        for position in ([.23, -.64], [1.19, .81], [-1.13, 1.12], [-2.1, -.7]):
            mapping._follow(np.array(position))
            np.testing.assert_array_equal(mapping.world_to_cells(position), [30, 30])
            cell = tuple(mapping.world_to_cells(wall))
            self.assertEqual(mapping.snapshot()[cell], 1)
            self.assertEqual(mapping.seen.sum(), 1)
            np.testing.assert_array_less(abs(mapping.cells_to_world(cell)-wall), [.101, .101])
        mapping.observe(np.full(360, 3.5), np.array([80., -43.]), 1.)
        self.assertTrue(mapping.inside([80., -43.]))
        self.assertFalse((mapping.snapshot() == 1).any())
        self.assertTrue((mapping.snapshot() == -1).any())

    def test_occupied_log_odds_clear_on_fresh_rays(self):
        mapping = RollingOccupancyMap(PROFILE)
        start = np.array([15.03, -77.06])
        mapping.observe(np.full(360, 3.5), start, 0)
        cell = tuple(mapping.world_to_cells(start + [1., 0.]))
        mapping.log_odds[cell] = 2.5
        for _ in range(5):
            mapping.observe(np.full(360, 3.5), start, 0)
        self.assertEqual(mapping.snapshot()[cell], 0)

    def test_legal_fuzzy_and_frontier_actions(self):
        fuzzy = FuzzyTeacher(PROFILE)
        frontier = FrontierTeacher(ContinuousSubgoalSpace(PROFILE))
        available = 0
        for seed, scenario in enumerate(HIGH_SCENARIOS*2, start=11):
            env = Sim2DEnv(PROFILE, 800)
            env.reset(scenario, seed)
            action = fuzzy.action(env.ranges, .31, .4)
            self.assertTrue(np.isfinite(action).all())
            self.assertTrue((abs(action) <= 1.).all())
            shifted = env.odom_pos + [120., -83.]
            goal = env.goal_xy + [120., -83.]
            mapping = RollingOccupancyMap(PROFILE)
            mapping.observe(env.ranges, shifted, env.odom_yaw)
            result = frontier.recommend(mapping, env.ranges, shifted, env.odom_yaw, goal)
            self.assertLessEqual(np.linalg.norm(result['action_norm']), 1.+1e-6)
            if result['available']:
                available += 1
                self.assertTrue(frontier.space.is_safe(result['action_norm']*3.5, env.ranges)[0])
        self.assertGreater(available, 0)

    def test_outside_goal_marks_and_high_storage(self):
        mapping = RollingOccupancyMap(PROFILE)
        position = np.array([30., -40.])
        scan = np.full(360, 3.5)
        mapping.observe(scan, position, 0.)
        state = high_observation(mapping, scan, position, 0., position+[95., 0.], PROFILE)
        maps, scan, robot = high_tensors(state, 'cpu')
        self.assertEqual(tuple(maps.shape), (1, 3, 60, 60))
        self.assertEqual(maps[0, 2].argmax().item() % 60, 59)
        self.assertEqual(robot[0, 2].item(), 2.)
        replay = HighReplayBuffer(2)
        replay.add(state, [0., 0.], -1, state, False, True)
        state[0].fill(1)
        self.assertEqual(replay.states[0].dtype, np.uint8)
        self.assertTrue((replay.states[0][0] == 0).any())
        learned = HighActor()(maps, scan, robot)
        self.assertLessEqual(learned.norm().item(), 1.)
        self.assertEqual(HighTwinCritic()((maps, scan, robot), learned)[0].shape, (1,))


class ViewerTests(unittest.TestCase):
    def test_disabled_training_does_not_import_matplotlib_or_viewer(self):
        code = """
import importlib.abc
import runpy
import sys

class DenyPlotImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in ('matplotlib', 'viewer'):
            raise AssertionError('Unexpected import: ' + fullname)

sys.meta_path.insert(0, DenyPlotImports())
sys.argv = ['train_low.py', '--device', 'cpu', '--max-steps', '1', '--eval-episodes', '1',
            '--timeout-steps', '1', '--render', 'off', '--save-plots', '0', '--output-dir', sys.argv[1]]
runpy.run_path('train_low.py', run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as folder:
            process = subprocess.run([sys.executable, '-c', code, folder], cwd=Path(__file__).resolve().parent,
                                     capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    @staticmethod
    def check_png(path):
        from PIL import Image

        with Image.open(path) as picture:
            assert picture.format == 'PNG'
            assert min(picture.size) >= 1800
            picture.verify()

    def test_headless_low_and_high_frames(self):
        from viewer import Sim2DViewer

        viewer = Sim2DViewer(interactive=False)
        low = LowTask(Sim2DEnv(PROFILE, 4))
        low.reset('low_clutter', 3)
        viewer.reset(low.env, phase='TRAIN', level='low', role='student', scenario='low_clutter', seed=3,
                     rho=.25, p_teacher=.375)
        low.step([0., .2], training=False)
        viewer.begin_step(low.env, total_step=1, rho=.25, p_teacher=.375)
        viewer.update(low.env)
        with tempfile.TemporaryDirectory() as folder:
            low_plot = Path(folder)/'low.png'
            viewer.save(low.env, low_plot)
            self.check_png(low_plot)
            self.assertEqual(len(viewer.lidar.get_segments()), 360)
            geometry = low.env.obstacles
            self.assertEqual(len(viewer.walls.get_paths()), len(geometry.aabb)+len(geometry.obb)+len(geometry.circle))
            self.assertIn('rho 0.250 | p_teacher 0.375', viewer.status.get_text())

            class ConstantExecutor(FrozenLowTD3Executor):
                def action(self, env, goal):
                    return np.array([.1, .2])

            executor = ConstantExecutor.__new__(ConstantExecutor)
            executor.profile, executor.space = PROFILE, ContinuousSubgoalSpace(PROFILE)
            high = HighTask(Sim2DEnv(PROFILE, 3, odom_drift=True, goal_radius=.20), executor)
            high.viewer = viewer
            high.reset('u_wall', 3)
            viewer.reset(high.env, phase='EVAL', level='high', role='teacher', scenario='u_wall', seed=3,
                         mapping=high.mapping)
            viewer.begin_step(high.env)
            action = high.build_teacher()()
            self.assertIsNotNone(action)
            self.assertGreater(len(high.teacher_view['path']), 1)
            with patch.object(viewer, 'update', wraps=viewer.update) as frames:
                high.step(action, training=False)
            self.assertEqual(frames.call_count, high.env.steps)
            high_plot = Path(folder)/'high.png'
            viewer.save(high.env, high_plot)
            self.check_png(high_plot)
            self.assertTrue(viewer.window.get_visible())
            self.assertEqual(viewer.window.get_width(), 12.)
            self.assertEqual(len(viewer.odom_line.get_xdata()), high.env.steps+1)
            self.assertTrue(len(viewer.route.get_xdata()) > 1 and len(viewer.subgoal.get_xdata()) == 1)
            self.assertIn('high decision 1', viewer.status.get_text())
            self.assertIn('subgoal: timeout', viewer.status.get_text())

            high.reset('u_wall', 4)
            viewer.reset(high.env, phase='EVAL', level='high', role='student', scenario='u_wall', seed=4,
                         mapping=high.mapping)
            viewer.save(high.env, high_plot)
            self.assertEqual(len(viewer.route.get_xdata()), 0)
            self.assertEqual(len(viewer.frontiers.get_offsets()), 0)
            # A validation reset must not erase the interrupted training trajectory.
            viewer.save(low.env, low_plot)
            self.assertEqual(len(viewer.true_line.get_xdata()), 2)
            viewer._on_close(None)
            self.assertFalse(viewer.recording)
            low.step([0., .2], training=False)
            viewer.update(low.env)
            self.assertEqual(len(viewer.true_line.get_xdata()), 2)
        viewer.close()

    def test_single_window_shared_by_baseline_training_and_periodic_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            args = training_parser('low').parse_args([
                '--device', 'cpu', '--max-steps', '2', '--eval-interval', '1', '--timeout-steps', '1',
                '--eval-episodes', '1', '--render', 'on', '--output-dir', folder])
            window = Mock(interactive=True, closed=False, recording=True)
            with patch('viewer.Sim2DViewer', return_value=window) as creator, contextlib.redirect_stdout(io.StringIO()) as log:
                run('low', args, PROFILE, LOW_SCENARIOS, LowTask)
            self.assertEqual([line.split()[2] for line in log.getvalue().splitlines()],
                             ['env_step=0', 'env_step=1', 'env_step=2'])
            creator.assert_called_once_with(interactive=True, save_after_close=False, save_video=False)
            resets = window.reset.call_args_list
            self.assertEqual([c.kwargs['phase'] for c in resets], ['EVAL', 'TRAIN', 'EVAL', 'TRAIN', 'EVAL'])
            self.assertEqual([c.kwargs['role'] for c in resets if c.kwargs['phase'] == 'EVAL'],
                             ['teacher', 'student', 'student'])
            window.close.assert_called_once()


class SchedulerAndLearningTests(unittest.TestCase):
    def test_performance_feedback_retreat_and_recovery(self):
        schedule = TeacherDecayScheduler(teacher_sr=.8)
        self.assertEqual(schedule.current(), (0., .5))
        draw = Mock()
        draw.random.return_value = .3
        self.assertEqual(schedule.episode_actor(draw), 'teacher')
        schedule.update_eval(.4)
        self.assertEqual(schedule.current(), (.5, .25))
        self.assertEqual(schedule.episode_actor(draw), 'student')
        for result in (.8, .9):
            schedule.update_eval(result)
            self.assertEqual(schedule.current(), (1., 0.))
        schedule.update_eval(.2)
        self.assertEqual(schedule.current(), (.25, .375))
        self.assertEqual(schedule.episode_actor(draw), 'teacher')
        state = schedule.state_dict()
        self.assertEqual(set(state), {'guidance', 'p_init', 'teacher_sr', 'rho'})
        self.assertEqual(TeacherDecayScheduler(**state).current(), schedule.current())

    def test_guidance_off_and_zero_teacher_baseline_use_pure_rl(self):
        disabled = TeacherDecayScheduler(guidance='off', teacher_sr=1.)
        self.assertEqual(disabled.current(), (1., 0.))
        disabled.update_eval(0.)
        self.assertEqual(disabled.current(), (1., 0.))
        for score in (0., 1e-9):
            no_success = TeacherDecayScheduler(teacher_sr=score)
            no_success.update_eval(0.)
            self.assertEqual(no_success.current(), (1., 0.))

    @staticmethod
    def make_agent(is_teacher):
        args = argparse.Namespace(device='cpu', actor_lr=.001, critic_lr=.001, replay_capacity=4,
                                  batch_size=4, policy_noise=.2, noise_clip=.4, expl_noise=.15,
                                  gamma=.99, policy_delay=2, tau=.005)
        agent = BaseTD3Agent('low', args, PROFILE, np.random.default_rng(2))
        for i in range(4):
            agent.replay.add(np.zeros(64, np.float32), [1., .5], 1., np.zeros(64, np.float32), i == 1, is_teacher)
        return agent

    def test_td3_delay_and_convex_actor_loss(self):
        agent = self.make_agent(is_teacher=True)
        state = torch.zeros(1, 64)
        with torch.no_grad():
            expected_bc = (agent.actor(state) - torch.tensor([[1., .5]])).square().mean().item()
        with patch.object(agent.critic, 'first', wraps=agent.critic.first) as critic_first:
            first = agent.update(0.)
            imitation = agent.update(0.)
        critic_first.assert_not_called()
        self.assertEqual(set(first), {'critic_loss', 'q_mean', 'teacher_batch_ratio'})
        self.assertEqual(imitation['rl_loss'], 0.)
        self.assertEqual(imitation['teacher_batch_ratio'], 1.)
        self.assertGreater(imitation['bc_loss'], 0.)
        self.assertAlmostEqual(imitation['bc_loss'], expected_bc, delta=1e-6)
        self.assertAlmostEqual(imitation['actor_loss'], expected_bc, delta=1e-6)
        rho = .4
        agent.update(rho)
        mixed = agent.update(rho)
        self.assertTrue(all(np.isfinite(list(mixed.values()))))
        self.assertGreater(mixed['bc_loss'], 0.)
        self.assertAlmostEqual(mixed['actor_loss'], rho * mixed['rl_loss'] + (1. - rho) * mixed['bc_loss'],
                               delta=1e-6)
        agent.update(1.)
        rl = agent.update(1.)
        self.assertEqual(rl['bc_loss'], 0.)
        self.assertEqual(rl['actor_loss'], rl['rl_loss'])

    def test_td3_pure_imitation_skips_actor_without_teacher_samples(self):
        agent = self.make_agent(is_teacher=False)
        actor_before = [p.detach().clone() for p in agent.actor.parameters()]
        target_before = [p.detach().clone() for p in agent.critic_target.parameters()]
        agent.update(0.)
        metrics = agent.update(0.)
        self.assertEqual(set(metrics), {'critic_loss', 'q_mean', 'teacher_batch_ratio'})
        self.assertEqual(metrics['teacher_batch_ratio'], 0.)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actor_before, agent.actor.parameters())))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(target_before, agent.critic_target.parameters())))

    def test_numpy_low_policy_matches_torch(self):
        actor = LowActor().eval()
        states = np.random.default_rng(31).uniform(-1., 1., (256, 64)).astype(np.float32)
        states[0].fill(0.)
        with torch.inference_mode():
            expected = actor(torch.from_numpy(states)).numpy()
        policy = StudentPolicy('low', 'cuda', {'actor': actor.state_dict()})
        with patch('td3_core.torch.as_tensor', side_effect=AssertionError('low inference must stay in NumPy')):
            actual = np.stack([policy.action(state) for state in states])
        self.assertEqual(actual.dtype, np.float32)
        self.assertLess(np.max(np.abs(actual - expected)), 1e-6)

    def test_low_network_shapes_and_radial_gradient(self):
        action = LowActor()(torch.zeros(1, 64))
        self.assertEqual(LowTwinCritic()((torch.zeros(1,64),), action)[0].shape, (1,))
        raw = torch.zeros(2, requires_grad=True)
        radial_squash(raw).sum().backward()
        torch.testing.assert_close(raw.grad, torch.ones(2))

    def test_executor_reports_minimum_and_disk_clipped_action(self):
        env = Sim2DEnv(PROFILE, 1, goal_radius=.20)
        executor = FrozenLowTD3Executor.__new__(FrozenLowTD3Executor)
        executor.profile, executor.space = PROFILE, ContinuousSubgoalSpace(PROFILE)
        mapping = RollingOccupancyMap(PROFILE)
        for proposal, expected in (([.02, 0.], [.5/3.5, 0.]), ([2., 0.], [1., 0.])):
            env.reset('u_wall', 3)
            executor.reset(env, mapping)
            subgoal = executor.space.to_world(np.array(expected)*3.5, env.odom_pos, env.odom_yaw)
            controller = Mock(return_value=[0., 0.])
            reason, action = executor.execute(env, mapping, proposal, controller=controller)
            self.assertEqual(reason, 'timeout')
            np.testing.assert_allclose(action, expected)
            np.testing.assert_allclose(controller.call_args.args[1], subgoal)
        env.reset('u_wall', 3)
        executor.reset(env, mapping)
        local = executor.space.to_local(env.goal_xy + [.175, 0.], env.odom_pos, env.odom_yaw)
        with patch('executors.SubgoalProgress', wraps=SubgoalProgress) as progress:
            executor.execute(env, mapping, local / 3.5, controller=controller)
        self.assertEqual(progress.call_args.args[2], .20)
        self.assertTrue(progress.call_args.args[-1])

    def test_training_stores_executed_action_and_waits_for_a_batch(self):
        class ModifiedExecution(LowTask):
            def step(self, action, training):
                return super().step(np.array([-.25, .45]), training)

        with tempfile.TemporaryDirectory() as folder:
            parser = training_parser('low')
            args = parser.parse_args(['--device', 'cpu', '--guidance', 'off', '--max-steps', '5',
                                      '--start-steps', '0', '--batch-size', '4', '--replay-capacity', '5',
                                      '--eval-episodes', '1', '--timeout-steps', '1', '--output-dir', folder])
            agent = BaseTD3Agent('low', args, PROFILE, np.random.default_rng(2))
            with patch('train_low.BaseTD3Agent', return_value=agent), contextlib.redirect_stdout(io.StringIO()):
                run('low', args, PROFILE, LOW_SCENARIOS, ModifiedExecution)
            np.testing.assert_allclose(agent.replay.actions, np.tile([-.25, .45], (5, 1)))
            self.assertEqual(agent.updates, 2)

    def test_splits(self):
        val = evaluation_tasks(HIGH_SCENARIOS, 'validation', 25)
        standard = evaluation_tasks(HIGH_SCENARIOS, 'test', 1)
        unseen = evaluation_tasks(HIGH_SCENARIOS, 'unseen', 1)
        self.assertEqual((len(val), len(standard), len(unseen)), (25, 100, 50))
        self.assertEqual(len({seed for _, seed in val+standard+unseen}), 175)
        self.assertTrue({name for name, _ in unseen}.isdisjoint(HIGH_SCENARIOS))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
