"""Normalized-action TD3 shared by the two navigation levels."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
ALGORITHMS = {'low': 'LIGHT_LOW_TD3', 'high': 'LIGHT_HIGH_TD3'}


def load_profile():
    return json.loads((ROOT / 'robot_profile.json').read_text())


def read_checkpoint(path, level, profile):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('algorithm') != ALGORITHMS[level] or saved.get('version') != 1:
        raise ValueError('Expected {} version 1 checkpoint'.format(ALGORITHMS[level]))
    if saved['robot_profile'] != profile:
        raise ValueError('Checkpoint robot profile does not match robot_profile.json')
    return saved


def goal_features(position, yaw, goal):
    dx, dy = np.asarray(goal) - position
    s, c = math.sin(yaw), math.cos(yaw)
    heading = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
    return np.array([c*dx+s*dy, -s*dx+c*dy]), math.hypot(dx, dy), heading


def sector_scan(ranges, profile):
    return (ranges.reshape(60, 6).min(axis=1) / profile['scan_max']).astype(np.float32)


def low_observation(ranges, position, yaw, velocity, goal, profile):
    _, distance, heading = goal_features(position, yaw, goal)
    return np.concatenate((sector_scan(ranges, profile), np.array([
        velocity[0] / profile['v_max'], velocity[1] / profile['w_max'],
        min(distance, 5.) / 5., heading / math.pi], dtype=np.float32)))


def high_observation(mapping, ranges, position, yaw, goal, profile):
    local, distance, heading = goal_features(position, yaw, goal)
    robot = np.array([math.sin(yaw), math.cos(yaw), *np.clip(local / 6., -2., 2.),
                      min(distance, 12.) / 12., heading / math.pi], dtype=np.float32)
    origin = mapping.origin_xy
    target = np.asarray(goal, dtype=float)
    if not mapping.inside(target):
        delta = target - position
        bounds = np.where(delta > 0, origin + 12. - 1e-6, origin + 1e-6)
        fraction = np.divide(bounds-position, delta, out=np.full(2, np.inf), where=delta != 0)
        target = position + fraction.min() * delta
    marks = (np.stack((position, target)) - origin).astype(np.float32)
    return mapping.snapshot(), sector_scan(ranges, profile), robot, marks


def high_tensors(state, device):
    occupancy, scan, robot, marks = (torch.as_tensor(x, device=device) for x in state)
    marks = marks.reshape(-1, 2, 2)
    centers = torch.arange(60, device=device, dtype=torch.float32) * .2 + .1
    x_dist = (centers[None, None, None, :] - marks[:, :, 0, None, None]).square()
    y_dist = (centers[None, None, :, None] - marks[:, :, 1, None, None]).square()
    heat = torch.exp(-(x_dist + y_dist) / (2 * .2**2))
    maps = torch.cat((occupancy.reshape(-1, 1, 60, 60).float(), heat), dim=1)
    return maps, scan.reshape(-1, 60), robot.reshape(-1, 6)


def physical_action(action, profile):
    return np.array([(action[0] + 1.) * profile['v_max'] / 2., action[1] * profile['w_max']])


def radial_squash(raw, max_radius=1.0):
    norm = raw.norm(dim=-1, keepdim=True)
    factor = torch.where(norm < 1e-4, 1. - norm.square() / 3., norm.tanh() / norm.clamp_min(1e-8))
    return max_radius * raw * factor


def clip_to_disk(action, max_radius=1.0):
    if isinstance(action, torch.Tensor):
        return action * (max_radius / action.norm(dim=-1, keepdim=True).clamp_min(max_radius))
    return action * (max_radius / np.maximum(np.linalg.norm(action, axis=-1, keepdims=True), max_radius))


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, outputs))


class LowActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = mlp(64, 2)

    def forward(self, state):
        return self.policy(state).tanh()


class LowTwinCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1, self.q2 = mlp(66, 1), mlp(66, 1)

    def forward(self, state, action):
        features = torch.cat((*state, action), dim=-1)
        return self.q1(features).squeeze(-1), self.q2(features).squeeze(-1)

    def first(self, state, action):
        return self.q1(torch.cat((*state, action), dim=-1)).squeeze(-1)


class LightHighEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.Sequential(
            nn.Conv2d(3, 8, 3, 2, 1), nn.ReLU(), nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(), nn.Linear(288, 64), nn.ReLU())
        self.scan = nn.Sequential(nn.Linear(60, 32), nn.ReLU())
        self.robot = nn.Sequential(nn.Linear(6, 16), nn.ReLU())

    def forward(self, maps, scan, robot):
        return torch.cat((self.map(maps), self.scan(scan), self.robot(robot)), dim=-1)


class HighActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = LightHighEncoder()
        self.policy = mlp(112, 2)

    def forward(self, maps, scan, robot):
        return radial_squash(self.policy(self.encoder(maps, scan, robot)))


class HighTwinCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = LightHighEncoder()
        self.q1, self.q2 = mlp(114, 1), mlp(114, 1)

    def forward(self, state, action):
        features = torch.cat((self.encoder(*state), action), dim=-1)
        return self.q1(features).squeeze(-1), self.q2(features).squeeze(-1)

    def first(self, state, action):
        return self.q1(torch.cat((self.encoder(*state), action), dim=-1)).squeeze(-1)


class ReplayBuffer:
    def __init__(self, capacity, specs):
        self.capacity = capacity
        self.states = [np.empty((capacity, *shape), dtype) for shape, dtype in specs]
        self.next_states = [np.empty_like(x) for x in self.states]
        self.actions = np.empty((capacity, 2), np.float32)
        self.rewards = np.empty(capacity, np.float32)
        self.terminated = np.empty(capacity, bool)
        self.is_teacher = np.empty(capacity, bool)
        self.size = self.cursor = 0

    def add(self, state, action, reward, next_state, terminated, is_teacher):
        i = self.cursor
        self.store(self.states, i, state)
        self.store(self.next_states, i, next_state)
        self.actions[i], self.rewards[i] = action, reward
        self.terminated[i], self.is_teacher[i] = terminated, is_teacher
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng, device):
        indices = rng.integers(self.size, size=batch_size)
        return (self.encode(self.states, indices, device), self.encode(self.next_states, indices, device),
                *(torch.as_tensor(x[indices], device=device)
                  for x in (self.actions, self.rewards, self.terminated, self.is_teacher)))


class LowReplayBuffer(ReplayBuffer):
    def __init__(self, capacity):
        super().__init__(capacity, [((64,), np.float32)])

    @staticmethod
    def store(arrays, index, state):
        arrays[0][index] = state

    @staticmethod
    def encode(arrays, indices, device):
        return (torch.as_tensor(arrays[0][indices], device=device),)


class HighReplayBuffer(ReplayBuffer):
    def __init__(self, capacity):
        super().__init__(capacity, [((60, 60), np.uint8), ((60,), np.float32),
                                    ((6,), np.float32), ((2, 2), np.float32)])

    @staticmethod
    def store(arrays, index, state):
        arrays[0][index] = state[0] + 1
        for array, value in zip(arrays[1:], state[1:]):
            array[index] = value

    @staticmethod
    def encode(arrays, indices, device):
        occupancy = arrays[0][indices].astype(np.int8) - 1
        return high_tensors((occupancy, *(a[indices] for a in arrays[1:])), device)


class StudentPolicy:
    """Inference holder. Loads an actor without allocating critic or replay."""
    def __init__(self, level, device, saved):
        self.level = level
        if level == 'low':
            self.layers = tuple(
                tuple(saved['actor'][f'policy.{index}.{name}'].detach().to('cpu', torch.float32).numpy().copy()
                      for name in ('weight', 'bias'))
                for index in (0, 2, 4))
        else:
            self.device = device
            self.actor = HighActor().to(device)
            self.actor.load_state_dict(saved['actor'])
            self.actor.requires_grad_(False).eval()

    def action(self, state):
        if self.level == 'low':
            (w1, b1), (w2, b2), (w3, b3) = self.layers
            x = np.asarray(state, dtype=np.float32)
            x = np.maximum(x @ w1.T + b1, 0.)
            x = np.maximum(x @ w2.T + b2, 0.)
            return np.tanh(x @ w3.T + b3)
        with torch.inference_mode():
            return self.actor(*high_tensors(state, self.device))[0].cpu().numpy()


class BaseTD3Agent:
    def __init__(self, level, args, profile, rng):
        actor, critic, replay = ((LowActor, LowTwinCritic, LowReplayBuffer) if level == 'low'
                                 else (HighActor, HighTwinCritic, HighReplayBuffer))
        self.level, self.args, self.profile, self.rng = level, args, profile, rng
        self.actor, self.critic = actor().to(args.device), critic().to(args.device)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr)
        self.replay = replay(args.replay_capacity)
        self.updates = 0

    def project(self, action):
        if self.level == 'high':
            return clip_to_disk(action)
        return action.clamp(-1., 1.) if isinstance(action, torch.Tensor) else np.clip(action, -1., 1.)

    @torch.inference_mode()
    def action(self, state, explore=False):
        inputs = ((torch.as_tensor(state, device=self.args.device)[None],) if self.level == 'low'
                  else high_tensors(state, self.args.device))
        action = self.actor(*inputs)[0].cpu().numpy()
        if explore:
            action = self.project(action + self.rng.normal(0., self.args.expl_noise, 2))
        return action

    def update(self, rho):
        args = self.args
        state, next_state, action, reward, terminated, is_teacher = self.replay.sample(args.batch_size, self.rng, args.device)
        with torch.no_grad():
            noise = (torch.randn_like(action) * args.policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_action = self.project(self.actor_target(*next_state) + noise)
            q1_target, q2_target = self.critic_target(next_state, next_action)
            target = reward + args.gamma * (~terminated) * torch.minimum(q1_target, q2_target)
        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), .5)
        self.critic_optimizer.step()
        self.updates += 1
        metrics = dict(critic_loss=critic_loss.item(), q_mean=q1.detach().mean().item(),
                       teacher_batch_ratio=is_teacher.float().mean().item())
        if self.updates % args.policy_delay:
            return metrics
        imitation_weight = 1.0 - rho
        imitate = imitation_weight > 0.0 and is_teacher.any().item()
        if rho > 0.0 or imitate:
            self.critic.requires_grad_(False)
            try:
                prediction = self.actor(*state)
                rl_loss = prediction.new_zeros(())
                bc_loss = prediction.new_zeros(())
                if rho > 0.0:
                    q_policy = self.critic.first(state, prediction)
                    rl_loss = -q_policy.mean() / q_policy.detach().abs().mean().clamp_min(1.0)
                    metrics['q_mean'] = q_policy.detach().mean().item()
                if imitate:
                    bc_loss = (prediction[is_teacher] - action[is_teacher]).square().mean()
                loss = rho * rl_loss + imitation_weight * bc_loss
                self.actor_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), .5)
                self.actor_optimizer.step()
                metrics.update(actor_loss=loss.item(), rl_loss=rl_loss.item(), bc_loss=bc_loss.item())
            finally:
                self.critic.requires_grad_(True)
        with torch.no_grad():
            for live, target in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
                for p, p_target in zip(live.parameters(), target.parameters()):
                    p_target.lerp_(p, args.tau)
        return metrics

    def save(self, path, counters, scheduler):
        config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(self.args).items()}
        torch.save(dict(algorithm=ALGORITHMS[self.level], version=1, robot_profile=self.profile,
                        actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                        config=config, counters=dict(counters, updates=self.updates),
                        scheduler_state=scheduler.state_dict()), path)
