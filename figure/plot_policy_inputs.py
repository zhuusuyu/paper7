"""Plot one real high-level TD3 decision from a Sim2D rollout."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Circle, Patch
import numpy as np
import torch


FIGURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURE_DIR.parent / 'dual_kghrl'))

from eval_gazebo import HIGH, LOW
from executors import FrozenLowTD3Executor
from sim2d_env import HIGH_SCENARIOS, Sim2DEnv
from td3_core import StudentPolicy, high_tensors, load_profile, read_checkpoint
from train_high import HighTask
from train_low import evaluation_tasks


@dataclass(frozen=True)
class DecisionSnapshot:
    maps: np.ndarray
    extent: tuple
    robot_xy: np.ndarray
    yaw: float
    goal_marker_xy: np.ndarray
    goal_projected: bool
    proposal_m: np.ndarray
    executed_m: np.ndarray
    subgoal_xy: np.ndarray
    radius: float


def capture_decision(scenario, seed, decision):
    torch.set_num_threads(1)
    profile = load_profile()
    executor = FrozenLowTD3Executor(LOW, profile, 'cpu')
    policy = StudentPolicy('high', 'cpu', read_checkpoint(HIGH, 'high', profile))
    task = HighTask(Sim2DEnv(profile, 800, odom_drift=True, goal_radius=.20), executor)
    state = task.reset(scenario, seed)
    completed = 0
    for _ in range(decision - 1):
        if task.env.outcome != 'running':
            break
        state, _, _ = task.step(policy.action(state), training=False)
        completed += 1
    if task.env.outcome != 'running':
        raise ValueError(f'Episode ended with {task.env.outcome} after {completed} high-level decisions; '
                         f'decision {decision} is unavailable.')

    origin = task.mapping.origin_xy
    height, width = task.mapping.shape
    upper = origin + np.array([width, height]) * task.mapping.resolution
    extent = (origin[0], upper[0], origin[1], upper[1])
    robot_xy = task.env.odom_pos.copy()
    yaw = task.env.odom_yaw
    goal_marker_xy = state[3][1] + origin
    goal_projected = not task.mapping.inside(task.env.goal_xy)
    # Save the exact tensors forwarded to the Actor and the pose before execution.
    with torch.inference_mode():
        inputs = high_tensors(state, 'cpu')
        action = policy.actor(*inputs)[0].numpy()
    _, _, executed = task.step(action, training=False)
    space = executor.space
    executed_m = executed * space.radius
    subgoal_xy = space.to_world(executed_m, robot_xy, yaw)
    return DecisionSnapshot(inputs[0][0].numpy(), extent, robot_xy, yaw, goal_marker_xy, goal_projected,
                            action * space.radius, executed_m, subgoal_xy, space.radius)


def draw(snapshot, scenario, decision, output):
    fig = plt.figure(figsize=(10, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, .055))
    occupancy, robot, goal, action = (fig.add_subplot(grid[row, col]) for row, col in
                                      ((0, 0), (0, 1), (1, 0), (1, 1)))
    fig.suptitle(f'High-level TD3 decision {decision}  ·  {scenario}  ·  {HIGH.stem}', fontsize=15)

    colors = ('#a6adb8', '#fbfcfd', '#283547')
    labels = ('Unknown', 'Free', 'Occupied')
    occupancy.imshow(snapshot.maps[0], cmap=ListedColormap(colors),
                     norm=BoundaryNorm([-1.5, -.5, .5, 1.5], len(colors)),
                     extent=snapshot.extent, origin='lower', interpolation='nearest')
    robot_color, subgoal_color = '#0082a3', '#ad216f'
    heading_end = snapshot.robot_xy + .55 * np.array([np.cos(snapshot.yaw), np.sin(snapshot.yaw)])
    occupancy.annotate('', xy=heading_end, xytext=snapshot.robot_xy,
                       arrowprops={'arrowstyle': '->', 'color': robot_color, 'lw': 1.7})
    occupancy.scatter(*snapshot.robot_xy, c=robot_color, s=23, label='Robot', zorder=4)
    occupancy.plot(*np.stack((snapshot.robot_xy, snapshot.subgoal_xy)).T,
                   color=subgoal_color, linewidth=1.4, linestyle='--', zorder=3)
    occupancy.scatter(*snapshot.subgoal_xy, c=subgoal_color, s=45, marker='D', label='Subgoal', zorder=4)
    occupancy.set_title('Rolling occupancy map')
    handles, _ = occupancy.get_legend_handles_labels()
    occupancy.legend(handles=[*(Patch(facecolor=color, edgecolor='#778291', label=label)
                                for color, label in zip(colors, labels)), *handles],
                     loc='lower right', ncol=2, fontsize=8)

    goal_title = 'Goal heatmap (projected to window edge)' if snapshot.goal_projected else 'Goal heatmap'
    for axis, layer, center, title in (
        (robot, snapshot.maps[1], snapshot.robot_xy, 'Robot heatmap'),
        (goal, snapshot.maps[2], snapshot.goal_marker_xy, goal_title),
    ):
        heat = axis.imshow(layer, cmap='inferno', vmin=0, vmax=1, extent=snapshot.extent,
                           origin='lower', interpolation='nearest')
        axis.scatter(*center, marker='o', s=85, facecolors='none', edgecolors='#72e7ff', linewidths=1.)
        axis.set_title(title)
    fig.colorbar(heat, cax=fig.add_subplot(grid[:, 2]), label='Heatmap value', ticks=[0., .5, 1.])

    x_min, x_max, y_min, y_max = snapshot.extent
    for axis in (occupancy, robot, goal):
        axis.set(xlim=(x_min, x_max), ylim=(y_min, y_max), xlabel='Odometry x (m)', ylabel='Odometry y (m)',
                 aspect='equal')

    radius = snapshot.radius
    action.add_patch(Circle((0, 0), radius, facecolor='#f0f4f9', edgecolor='#697d97', linewidth=1.3))
    action.axhline(0, color='#b8c3d2', linewidth=.8)
    action.axvline(0, color='#b8c3d2', linewidth=.8)
    forward, left = snapshot.executed_m
    action.annotate('', xy=(left, forward), xytext=(0, 0),
                    arrowprops={'arrowstyle': '->', 'color': subgoal_color, 'lw': 1.7})
    action.scatter(0, 0, c=robot_color, s=24, zorder=3)
    action.scatter(snapshot.proposal_m[1], snapshot.proposal_m[0], s=125, facecolors='none',
                   edgecolors='#4262b5', linewidths=1.5, label='Actor proposal', zorder=4)
    action.scatter(left, forward, s=33, c=subgoal_color, marker='D', label='Executed subgoal', zorder=5)
    limit = radius + .35
    action.set(xlim=(limit, -limit), ylim=(-limit, limit), aspect='equal',
               xlabel='Robot y (m, positive left)', ylabel='Robot x (m, positive forward)',
               title=f'Continuous subgoal selection (radius {radius:g} m)')
    action.legend(loc='lower right', fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=HIGH_SCENARIOS, default='u_wall')
    parser.add_argument('--seed', type=int, help='Defaults to the first validation case for the scenario.')
    parser.add_argument('--decision', type=int, default=3, help='One-based high-level decision number.')
    parser.add_argument('--output', type=Path, help='Output image path.')
    args = parser.parse_args()
    if args.decision < 1 or (args.seed is not None and args.seed < 0):
        parser.error('Expected a positive decision number and a non-negative seed.')
    seed = args.seed
    if seed is None:
        seed = next(seed for scenario, seed in evaluation_tasks(HIGH_SCENARIOS, 'validation', len(HIGH_SCENARIOS))
                    if scenario == args.scenario)
    try:
        snapshot = capture_decision(args.scenario, seed, args.decision)
    except ValueError as error:
        parser.error(str(error))
    output = args.output or FIGURE_DIR / f'policy_inputs_{args.scenario}_d{args.decision:03d}.png'
    draw(snapshot, args.scenario, args.decision, output)
    print(output.resolve())


if __name__ == '__main__':
    main()
