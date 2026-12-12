"""High-level TD3, with a frozen low-level TD3 executing every subgoal."""
import math
from pathlib import Path
import numpy as np

from executors import FrozenLowTD3Executor
from memory_map import RollingOccupancyMap
from sim2d_env import HIGH_SCENARIOS, UNSEEN_SCENARIOS, LOW_SCENARIOS, export_world
from td3_core import high_observation, load_profile
from train_low import run, training_parser, validate


class HighTask:
    viewer = None
    teacher_view = None

    def __init__(self, env, executor):
        self.env, self.executor = env, executor
        self.mapping = RollingOccupancyMap(env.profile)

    def reset(self, scenario, seed):
        self.env.reset(scenario, seed)
        self.executor.reset(self.env, self.mapping)
        self.teacher_view = None
        return self.state()

    def state(self):
        e = self.env
        return high_observation(self.mapping, e.ranges, e.odom_pos, e.odom_yaw, e.goal_xy, e.profile)

    def build_teacher(self):
        from teachers import FrontierTeacher
        teacher = FrontierTeacher(self.executor.space)

        def recommend():
            e = self.env
            result = teacher.recommend(self.mapping, e.ranges, e.odom_pos, e.odom_yaw, e.goal_xy)
            if self.viewer is not None and self.viewer.recording:
                self.teacher_view = result['view']
            return result['action_norm'] if result['available'] else None

        return recommend

    def step(self, action, training):
        env = self.env
        before = env.astar_distance() if training else 0.
        viewer = self.viewer
        if viewer is not None and viewer.recording:
            teacher_view = self.teacher_view
            self.teacher_view = None

            def on_step(subgoal, reason):
                viewer.update(env, subgoal=subgoal, teacher_view=teacher_view, reason=reason)

            reason, executed_action = self.executor.execute(env, self.mapping, action, on_step=on_step)
        else:
            reason, executed_action = self.executor.execute(env, self.mapping, action)
        reward = 0.
        if training:
            reward = (100. * (reason == 'success') - 100. * (reason == 'collision')
                      + 5. * (before-env.astar_distance()) - 1.
                      - 5. * (reason in ('stalled', 'time_limit')))
        return self.state(), reward, executed_action


def main():
    parser = training_parser('high')
    parser.add_argument('--low-checkpoint', type=Path)
    parser.add_argument('--export-world', type=Path)
    parser.add_argument('--scenario', choices=HIGH_SCENARIOS+UNSEEN_SCENARIOS+LOW_SCENARIOS, default='u_wall')
    args = parser.parse_args()
    if args.export_world:
        if args.seed < 0:
            parser.error('Seed must be nonnegative')
        start, goal, yaw = export_world(args.export_world, args.scenario, args.seed)
        print('world={} start={} goal={} yaw={}'.format(args.export_world, start.tolist(), goal.tolist(), math.degrees(yaw)))
        return
    validate(parser, args)
    if args.low_checkpoint is None:
        parser.error('--low-checkpoint is required')
    profile = load_profile()
    executor = FrozenLowTD3Executor(args.low_checkpoint, profile, args.device)
    # Evaluation has its own segment state; the actor and immutable geometry are shared.
    import copy
    run('high', args, profile, HIGH_SCENARIOS, lambda env: HighTask(env, copy.copy(executor)))


if __name__ == '__main__':
    main()
