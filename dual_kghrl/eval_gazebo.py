"""Evaluate the saved TD3 policies in an already running Gazebo scene."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
LOW = ROOT / 'runs/low_train_20261212T020409080704Z/low_295000.pt'
HIGH = ROOT / 'runs/high_train_20261212T141932279670Z/high_097500.pt'
SCENES = {
    'house': ('turtlebot3', (-3, 1), 180, (-6.5, -2.5)),
    'stage4': ('turtlebot3_burger', (2, 2), 180, (-2, -2)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=tuple(SCENES), default='house')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()

    model, start, yaw, goal = SCENES[args.scene]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    trajectory = ROOT / 'runs/gazebo_visual' / f'{args.scene}_{stamp}.csv'
    print(f'Gazebo {args.scene}  {start} -> {goal}  yaw={yaw}\nTrajectory {trajectory}', flush=True)
    os.execv(sys.executable, [
        sys.executable, str(ROOT / 'ros_deploy.py'),
        '--backend', 'gazebo', '--policy', 'high', '--device', args.device,
        '--low-checkpoint', str(LOW), '--high-checkpoint', str(HIGH),
        '--robot-model-name', model, '--start', *map(str, start), '--yaw', str(yaw),
        '--goal', *map(str, goal), '--show-goal', '--traj-csv', str(trajectory),
    ])


if __name__ == '__main__':
    main()
