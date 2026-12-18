"""Train or evaluate the lightweight low-level TD3 student in Sim2D."""
import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np
import torch

from schedule import TeacherDecayScheduler
from sim2d_env import Sim2DEnv, LOW_SCENARIOS, UNSEEN_SCENARIOS
from td3_core import (BaseTD3Agent, ROOT, StudentPolicy, goal_features,
                      load_profile, low_observation, physical_action, read_checkpoint)


class LowTask:
    def __init__(self, env):
        self.env = env

    def reset(self, scenario, seed):
        self.env.reset(scenario, seed)
        self.previous_w = 0.
        return self.state()

    def state(self):
        e = self.env
        return low_observation(e.ranges, e.odom_pos, e.odom_yaw, e.velocity, e.goal_xy, e.profile)

    def build_teacher(self):
        from teachers import FuzzyTeacher
        teacher = FuzzyTeacher(self.env.profile)

        def recommend():
            e = self.env
            _, dist, heading = goal_features(e.odom_pos, e.odom_yaw, e.goal_xy)
            return teacher.action(e.ranges, dist / (5. * math.sqrt(2.)), heading / math.pi)

        return recommend

    def step(self, action, training):
        env = self.env
        before = env.astar_distance() if training else 0.
        command = physical_action(action, env.profile)
        outcome = env.step(command)
        reward = 0.
        if training:
            reward = (100. * (outcome == 'success') - 100. * (outcome == 'collision')
                      + 5. * (before-env.astar_distance()) - .5
                      - .05 * abs(command[1]-self.previous_w) / env.profile['w_max'])
            self.previous_w = command[1]
        return self.state(), reward, action


def training_parser(level):
    high = level == 'high'
    parser = argparse.ArgumentParser(description='Train or evaluate {}-level TD3'.format(level))
    parser.add_argument('--mode', choices=('train', 'eval'), default='train')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'runs')
    parser.add_argument('--render', choices=('on', 'off'), default='off', help='Live Sim2D window')
    parser.add_argument('--save-plots', type=int, default=0, metavar='N',
                        help='Save the first N final evaluation frames in plots/')
    parser.add_argument('--save-video', choices=('on', 'off'), default='off',
                        help='Save each evaluation episode as an MP4 in videos/')
    parser.add_argument('--max-high-decisions' if high else '--max-steps', dest='budget',
                        type=int, default=60000 if high else 150000)
    parser.add_argument('--eval-interval-high' if high else '--eval-interval', dest='interval',
                        type=int, default=2500 if high else 5000)
    parser.add_argument('--eval-episodes', type=int, default=25 if high else 30)
    parser.add_argument('--eval-actor', choices=('student', 'teacher'), default='student')
    parser.add_argument('--eval-suite', choices=('validation', 'test', 'unseen'), default='validation')
    parser.add_argument('--eval-domain-rand', choices=('on', 'off'), default='off')
    parser.add_argument('--odom-drift', choices=('on', 'off'), default='on' if high else 'off')
    parser.add_argument('--timeout-steps', type=int, default=800 if high else 400)
    parser.add_argument('--replay-capacity', type=int, default=50000 if high else 100000)
    parser.add_argument('--batch-size', type=int, default=128 if high else 256)
    parser.add_argument('--start-steps', type=int, default=500 if high else 2000)
    parser.add_argument('--updates-per-decision', type=int, default=1)
    parser.add_argument('--actor-lr', type=float, default=3e-4)
    parser.add_argument('--critic-lr', type=float, default=3e-4)
    parser.add_argument('--expl-noise', type=float, default=.15)
    parser.add_argument('--policy-noise', type=float, default=.2)
    parser.add_argument('--noise-clip', type=float, default=.4)
    parser.add_argument('--gamma', type=float, default=.99)
    parser.add_argument('--tau', type=float, default=.005)
    parser.add_argument('--policy-delay', type=int, default=2)
    parser.add_argument('--p-init', type=float, default=.5)
    parser.add_argument('--guidance', choices=('on', 'off'), default='on')
    return parser


def validate(parser, args):
    for name in ('budget', 'interval', 'eval_episodes', 'timeout_steps', 'replay_capacity',
                 'batch_size', 'updates_per_decision', 'actor_lr', 'critic_lr', 'policy_delay'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(name + ' must be positive and finite')
    for name in ('expl_noise', 'policy_noise', 'noise_clip'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(name + ' must be nonnegative and finite')
    if not 0 <= args.p_init <= 1 or not 0 <= args.gamma <= 1 or not 0 < args.tau <= 1:
        parser.error('Invalid teacher probability, gamma or tau')
    if args.seed < 0 or args.start_steps < 0:
        parser.error('Seed and start steps must be nonnegative')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; select --device cpu')
    if args.mode == 'train' and (args.checkpoint or args.eval_suite != 'validation' or args.eval_actor != 'student'):
        parser.error('Training starts fresh and uses student validation; --checkpoint is for evaluation')
    if args.mode == 'eval' and args.eval_actor == 'student' and not args.checkpoint:
        parser.error('Student evaluation requires --checkpoint')
    if args.save_plots < 0 or (args.mode != 'eval' and args.save_plots):
        parser.error('--save-plots must be nonnegative and is only available in --mode eval')
    if args.mode != 'eval' and args.save_video == 'on':
        parser.error('--save-video is only available in --mode eval')


def evaluation_tasks(scenarios, suite, episodes):
    # Training uses a different seed namespace. Validation and tests are fixed and disjoint.
    offset = {'validation': 0, 'test': 1 << 32, 'unseen': 2 << 32}[suite] + (1 << 128)
    choices = UNSEEN_SCENARIOS if suite == 'unseen' else scenarios
    count = {'validation': episodes, 'test': 100, 'unseen': 50}[suite]
    return [(choices[i % len(choices)], offset + i) for i in range(count)]


def evaluate(task, tasks, action_fn, label, *, level='low', training_step=None, viewer=None,
             save_plots=0, plot_dir=None, video_dir=None):
    rows = []
    for index, (scenario, seed) in enumerate(tasks):
        save_this = index < save_plots
        active_viewer = viewer if viewer is not None and (
            save_this or video_dir is not None or viewer.interactive and not viewer.closed) else None
        if viewer is not None:
            task.viewer = active_viewer
        state = task.reset(scenario, seed)
        env = task.env
        if video_dir is not None:
            active_viewer.start_video(video_dir / '{:03d}_{}.mp4'.format(index+1, scenario), env.duration)
        if active_viewer is not None:
            active_viewer.reset(env, phase='EVAL', level=level, role=label, scenario=scenario, seed=seed,
                                mapping=getattr(task, 'mapping', None))
        reference = env.initial_distance
        outcome = 'running'
        while outcome == 'running':
            if active_viewer is not None and active_viewer.recording:
                active_viewer.begin_step(env)
            action = action_fn(state)
            if action is None:
                outcome = 'teacher_abstain'
                if active_viewer is not None and active_viewer.recording:
                    active_viewer.update(env, teacher_view=getattr(task, 'teacher_view', None),
                                         reason=outcome, outcome=outcome, pace=False)
            else:
                state, _, _ = task.step(action, training=False)
                outcome = env.outcome
                if level == 'low' and active_viewer is not None and active_viewer.recording:
                    active_viewer.update(env)
        if video_dir is not None:
            active_viewer.finish_video()
        if save_this:
            active_viewer.save(env, plot_dir / '{:03d}_{}.png'.format(index+1, scenario))
        rows.append(dict(scenario=scenario, seed=seed, outcome=outcome, path_length=env.path_length,
                         duration=env.sim_time, reference_distance=reference,
                         spl=reference / max(reference, env.path_length) if outcome == 'success' else 0.))
    metrics = {name+'_rate': sum(row['outcome'] == name for row in rows)/len(rows)
               for name in ('success', 'collision', 'timeout', 'teacher_abstain')}
    metrics.update(spl=float(np.mean([r['spl'] for r in rows])),
                   mean_path_length=float(np.mean([r['path_length'] for r in rows])),
                   mean_duration=float(np.mean([r['duration'] for r in rows])))
    step_label = 'high_decision' if level == 'high' else 'env_step'
    step = 'n/a' if training_step is None else training_step
    print('eval actor={} {}={} episodes={} success={:.1%} collision={:.1%} timeout={:.1%} teacher_abstain={:.1%} spl={:.3f}'.format(
        label, step_label, step, len(rows), metrics['success_rate'], metrics['collision_rate'], metrics['timeout_rate'],
        metrics['teacher_abstain_rate'], metrics['spl']), flush=True)
    return metrics, rows


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(level, args, profile, scenarios, build_task):
    save_video = args.save_video == 'on'
    if args.render == 'off' and not args.save_plots and not save_video:
        return _run(level, args, profile, scenarios, build_task, viewer=None)
    from viewer import Sim2DViewer

    viewer = Sim2DViewer(interactive=args.render == 'on',
                         save_after_close=bool(args.save_plots) or save_video, save_video=save_video)
    try:
        return _run(level, args, profile, scenarios, build_task, viewer)
    finally:
        viewer.close()


def _run(level, args, profile, scenarios, build_task, viewer):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    learning_seed, behavior_seed = np.random.SeedSequence(args.seed).spawn(2)
    rng = np.random.default_rng(learning_seed)
    behavior_rng = np.random.default_rng(behavior_seed)
    output = args.output_dir / ('{}_{}_{}'.format(level, args.mode, datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
    output.mkdir(parents=True)
    drift = args.odom_drift == 'on'
    goal_radius = .20 if level == 'high' else .15
    test_task = build_task(Sim2DEnv(profile, args.timeout_steps, args.eval_domain_rand == 'on', drift,
                                   goal_radius=goal_radius))
    tasks = evaluation_tasks(scenarios, args.eval_suite, args.eval_episodes)
    if args.mode == 'eval':
        training_step = None
        if args.eval_actor == 'teacher':
            teacher = test_task.build_teacher()
            action = lambda state: teacher()
        else:
            saved = read_checkpoint(args.checkpoint, level, profile)
            training_step = saved['counters']['total_steps']
            policy = StudentPolicy(level, args.device, saved)
            action = policy.action
        metrics, rows = evaluate(test_task, tasks, action, args.eval_actor, level=level, viewer=viewer,
                                 training_step=training_step, save_plots=args.save_plots, plot_dir=output/'plots',
                                 video_dir=output/'videos' if args.save_video == 'on' else None)
        write_csv(output/'evaluation.csv', [metrics])
        write_csv(output/'tasks.csv', rows)
        return output

    from torch.utils.tensorboard import SummaryWriter
    agent = BaseTD3Agent(level, args, profile, rng)
    scheduler = TeacherDecayScheduler(guidance=args.guidance, p_init=args.p_init)
    train_task = build_task(Sim2DEnv(profile, args.timeout_steps, True, drift, reward_field=True,
                                    goal_radius=goal_radius))
    if viewer is not None:
        train_task.viewer = viewer
    teacher = None
    if args.guidance == 'on':
        teacher = train_task.build_teacher()
        baseline_teacher = test_task.build_teacher()
        baseline, rows = evaluate(test_task, tasks, lambda state: baseline_teacher(), 'teacher',
                                  level=level, training_step=0, viewer=viewer)
        scheduler.teacher_sr = baseline['success_rate']
        write_csv(output/'teacher_baseline.csv', [baseline])
        write_csv(output/'teacher_tasks.csv', rows)

    counters = dict(total_steps=0, episodes=0, teacher_episodes=0, student_episodes=0, teacher_transitions=0)
    records = []
    stopped = True
    with SummaryWriter(str(output)) as writer:
        for step in range(1, args.budget+1):
            rho, p_teacher = scheduler.current()
            if stopped:
                episode = counters['episodes']
                scenario = scenarios[episode % len(scenarios)]
                seed = (args.seed << 64) + episode
                state = train_task.reset(scenario, seed)
                episode_actor = scheduler.episode_actor(behavior_rng)
                counters[episode_actor+'_episodes'] += 1
                episode_reward = 0.
                if viewer is not None and viewer.recording:
                    viewer.reset(train_task.env, phase='TRAIN', level=level, role=episode_actor,
                                 scenario=scenario, seed=seed, mapping=getattr(train_task, 'mapping', None),
                                 total_step=step, rho=rho, p_teacher=p_teacher)
            if viewer is not None and viewer.recording:
                viewer.begin_step(train_task.env, total_step=step, rho=rho, p_teacher=p_teacher)
            action = teacher() if episode_actor == 'teacher' else None
            is_teacher = action is not None
            if not is_teacher:
                if step <= args.start_steps:
                    if level == 'low':
                        action = rng.uniform(-1., 1., 2)
                    else:
                        angle = rng.uniform(-math.pi, math.pi)
                        action = np.sqrt(rng.random()) * np.array([math.cos(angle), math.sin(angle)])
                else:
                    action = agent.action(state, explore=True)
            next_state, reward, executed_action = train_task.step(action, training=True)
            if level == 'low' and viewer is not None and viewer.recording:
                viewer.update(train_task.env)
            outcome = train_task.env.outcome
            stopped = outcome != 'running'
            agent.replay.add(state, executed_action, reward, next_state, outcome in ('success', 'collision'), is_teacher)
            counters['teacher_transitions'] += int(is_teacher)
            counters['total_steps'] = step
            state = next_state
            episode_reward += reward
            if stopped:
                counters['episodes'] += 1
                writer.add_scalar('episode/reward', episode_reward, counters['episodes'])
            if step >= args.start_steps and agent.replay.size >= args.batch_size:
                for _ in range(args.updates_per_decision):
                    values = agent.update(rho)
                    if agent.updates % 50 == 0 or step == args.budget:
                        for key, value in values.items():
                            writer.add_scalar('td3/'+key, value, agent.updates)
            if step % args.interval == 0 or step == args.budget:
                name = '{}_{:06d}.pt'.format(level, step)
                # Preserve a usable checkpoint even if evaluation is interrupted.
                agent.save(output/name, counters, scheduler)
                metrics, rows = evaluate(test_task, tasks, agent.action, 'student',
                                         level=level, training_step=step, viewer=viewer)
                scheduler.update_eval(metrics['success_rate'])
                rho, p_teacher = scheduler.current()
                metrics.update(rho=rho, p_teacher=p_teacher, teacher_eval_sr=scheduler.teacher_sr)
                for key, value in metrics.items():
                    writer.add_scalar('eval/'+key, value, step)
                records.append(dict(checkpoint=name, steps=step, updates=agent.updates, **metrics))
                records.sort(key=lambda row: (row['success_rate'], row['spl'], row['steps']), reverse=True)
                write_csv(output/'checkpoint_metrics.csv', records)
                write_csv(output/('tasks_{:06d}.csv'.format(step)), rows)
                agent.save(output/name, counters, scheduler)
                if step == args.budget:
                    agent.save(output/'last.pt', counters, scheduler)
    return output


def main():
    parser = training_parser('low')
    args = parser.parse_args()
    validate(parser, args)
    run('low', args, load_profile(), LOW_SCENARIOS, LowTask)


if __name__ == '__main__':
    main()
