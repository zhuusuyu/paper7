"""Frozen low PPO utilities, online mapping, continuous TD3 and Frontier supervision."""

from dataclasses import dataclass

import heapq
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal


class Actor(nn.Module):
    """Single-frame 60-sector attention and a squashed Gaussian neural policy."""

    def __init__(self, width, v_max, w_max, scan_angle_min, scan_angle_increment, prior_scale):
        super().__init__()
        angles = scan_angle_min + torch.arange(360, dtype=torch.float64) * scan_angle_increment
        directions = torch.stack((angles.cos(), angles.sin()), dim=-1).float()
        self.register_buffer("beam_directions", directions)
        self.register_buffer("sector_directions", F.normalize(directions.reshape(60, 6, 2).mean(1), dim=-1))
        self.prior_scale = prior_scale
        self.embedding = nn.Sequential(nn.Linear(18, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.score = nn.Linear(64, 1)
        self.feature = nn.Sequential(nn.Linear(64, 32), nn.Tanh())
        self.network = nn.Sequential(
            nn.Linear(36, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 2),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        self.register_buffer("action_scale", torch.tensor([v_max / 2.0, w_max]))
        self.register_buffer("action_bias", torch.tensor([v_max / 2.0, 0.0]))

    def forward(self, states, attention_prior):
        points = (states[:, :360, None] * self.beam_directions).reshape(-1, 60, 12)
        tokens = torch.cat((points, self.sector_directions[None].expand(len(states), -1, -1),
                            states[:, None, 360:364].expand(-1, 60, -1)), dim=-1)
        embedded = self.embedding(tokens)
        logits = self.score(embedded).squeeze(-1)
        attention = (logits + self.prior_scale * attention_prior.detach()).softmax(dim=-1)
        pooled = (attention[:, :, None] * self.feature(embedded)).sum(dim=1)
        mean = self.network(torch.cat((pooled, states[:, 360:364]), dim=-1))
        return Normal(mean, self.log_std.exp()), attention

    def to_action(self, raw_actions):
        return raw_actions.tanh() * self.action_scale + self.action_bias

    def log_prob(self, distribution, raw_actions):
        # log(1 - tanh(u)^2), stable even when tanh(u) rounds to +/-1.
        log_tanh_jacobian = 2.0 * (
            math.log(2.0) - raw_actions - F.softplus(-2.0 * raw_actions)
        )
        return (
            distribution.log_prob(raw_actions)
            - log_tanh_jacobian - self.action_scale.log()
        ).sum(dim=-1)


class Critic(nn.Module):
    def __init__(self, state_dim, width):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1),
        )

    def forward(self, states):
        return self.network(states).squeeze(-1)


class FuzzyKnowledge(nn.Module):
    """STA-KGRL's 16 spatial rules with 42 antecedent and 16 rule multipliers."""

    def __init__(self, scan_angle_min, scan_angle_increment, v_max, w_max):
        super().__init__()
        angles = scan_angle_min + torch.arange(360, dtype=torch.float64) * scan_angle_increment
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        directions = torch.stack((angles.cos(), angles.sin()), dim=-1).reshape(60, 6, 2).mean(1)
        sector_angles = torch.atan2(directions[:, 1], directions[:, 0])
        masks = []
        for values in (angles, sector_angles):
            masks.append(torch.stack((
                (values >= -math.pi / 4) & (values < math.pi / 4),
                (values >= math.pi / 4) & (values < 3 * math.pi / 4),
                (values >= 3 * math.pi / 4) | (values < -3 * math.pi / 4),
                (values >= -3 * math.pi / 4) & (values < -math.pi / 4),
            )))
        self.register_buffer("direction_mask", masks[0])
        # Columns: normalized heading, front/left/rear/right risk; -1 is don't-care.
        indices = torch.tensor([
            [1, 0, -1, -1, -1], [2, 0, -1, -1, -1], [0, 0, -1, -1, -1],
            [-1, 1, 0, -1, 1], [-1, 1, 1, -1, 0], [-1, 1, 1, -1, 1],
            [-1, 0, 1, -1, -1], [-1, 0, -1, -1, 1],
            [2, 1, 0, -1, -1], [0, 1, -1, -1, 0], [1, 1, 0, -1, -1],
            [-1, 0, -1, 1, -1], [-1, 0, 1, 1, -1], [-1, 0, -1, 1, 1],
            [-1, 1, 0, 1, -1], [-1, 1, -1, 1, 0],
        ])
        care = indices >= 0
        centers, sigmas = torch.zeros(16, 5), torch.ones(16, 5)
        for dim in range(5):
            center_table = torch.tensor([-0.58, 0., 0.58]) if dim == 0 else torch.tensor([0., 1.])
            sigma_table = torch.tensor([0.20, 0.16, 0.20]) if dim == 0 else torch.tensor([0.35, 0.35])
            centers[care[:, dim], dim] = center_table[indices[care[:, dim], dim]]
            sigmas[care[:, dim], dim] = sigma_table[indices[care[:, dim], dim]]
        self.register_buffer("rule_indices", indices)
        self.register_buffer("care_mask", care)
        self.register_buffer("membership_centers", centers)
        self.register_buffer("membership_sigmas", sigmas)
        self.register_buffer("rule_priorities", torch.tensor([1.] * 3 + [2.] * 13))
        self.register_buffer("rule_sector_mask", (indices[:, 1:] == 1).float() @ masks[1].float())
        self.register_buffer("action_limits", torch.tensor([v_max, w_max]))
        self.register_buffer("anchor_actions", torch.tensor([
            [0.18, 0.], [0.11, 0.65], [0.11, -0.65],
            [0.025, 1.], [0.025, -1.], [0., 0.], [0.07, -0.75], [0.07, 0.75],
            [0.025, 0.90], [0.025, -0.90], [0.015, 0.80],
            [0.13, 0.], [0.09, -0.45], [0.09, 0.45], [0.01, 0.90], [0.01, -0.90],
        ]) * torch.tensor([v_max / 0.22, w_max / 1.5]))
        self.antecedent_logits = nn.Parameter(torch.zeros(int(care.sum())))
        self.rule_logits = nn.Parameter(torch.zeros(16))

    def forward(self, states):
        ranges = states[:, :360] * 3.5
        nearest = ranges[:, None, :].masked_fill(~self.direction_mask, torch.inf).amin(dim=-1)
        risks = ((0.70 - nearest) / 0.55).clamp(0., 1.)
        semantic = torch.cat((states[:, 363:364], risks), dim=-1)
        log_scales = torch.zeros_like(self.membership_centers).masked_scatter(
            self.care_mask, math.log(2.) + F.logsigmoid(self.antecedent_logits),
        )
        log_membership = -0.5 * ((semantic[:, None, :] - self.membership_centers)
                                 / self.membership_sigmas).square() + log_scales
        log_activation = log_membership.masked_fill(~self.care_mask, torch.inf).amin(dim=-1)
        log_evidence = (log_activation + self.rule_priorities.log()
                        + math.log(2.) + F.logsigmoid(self.rule_logits))
        weights = log_evidence.softmax(dim=-1)
        goal_scale = 0.6 + 0.4 * (states[:, 362] / 0.2).clamp(0., 1.)
        effective_actions = self.anchor_actions[None] * torch.stack(
            (goal_scale, torch.ones_like(goal_scale)), dim=-1,
        )[:, None, :]
        action = (weights[:, :, None] * effective_actions).sum(dim=1)
        variance = (weights * ((effective_actions - action[:, None, :])
                               / self.action_limits).square().mean(dim=-1)).sum(dim=-1)
        confidence = -torch.expm1(-log_evidence.exp().sum(dim=-1)) * torch.exp(-4. * variance)
        sector_risk = ((0.70 - ranges.reshape(-1, 60, 6).amin(dim=-1)) / 0.55).clamp(0., 1.)
        directional_attention = weights @ self.rule_sector_mask
        return {"action": action, "risks": risks, "confidence": confidence,
                "attention_prior": (1. + directional_attention) * sector_risk,
                "rule_weights": weights, "directional_attention": directional_attention}


class HyperFusion(nn.Module):
    """Generate two convex expert-weight rows, one for each physical action."""

    def __init__(self, v_max, w_max):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(13, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer("action_limits", torch.tensor([v_max, w_max]))

    def forward(self, states, neural_action, knowledge, floors):
        context = torch.cat((states[:, 360:364], knowledge["risks"], knowledge["confidence"][:, None],
                             neural_action / self.action_limits, knowledge["action"] / self.action_limits), dim=-1)
        preferences = self.network(context.detach()).reshape(-1, 2, 2).softmax(dim=-1)[:, :, 1]
        alpha = knowledge["confidence"].detach()[:, None] * (
            floors[:, None] + (1. - floors[:, None]) * preferences
        )
        mean_action = (1. - alpha) * neural_action + alpha * knowledge["action"]
        return mean_action, alpha


class RolloutBuffer:
    def __init__(self, capacity, state_dim):
        self.capacity = capacity
        self.size = 0
        self.data = {
            "states": np.empty((capacity, state_dim), dtype=np.float32),
            "next_states": np.empty((capacity, state_dim), dtype=np.float32),
            "raw_actions": np.empty((capacity, 2), dtype=np.float32),
            "log_probs": np.empty(capacity, dtype=np.float32),
            "floors": np.empty(capacity, dtype=np.float32),
            "guidance": np.empty((capacity, 3), dtype=np.float32),
            "rewards": np.empty(capacity, dtype=np.float32),
            "terminated": np.empty(capacity, dtype=np.bool_),
            "truncated": np.empty(capacity, dtype=np.bool_),
        }

    def add(self, state, raw_action, log_prob, floor, guidance, reward, next_state, terminated, truncated):
        values = (state, next_state, raw_action, log_prob, floor, guidance, reward, terminated, truncated)
        for key, value in zip(self.data, values):
            self.data[key][self.size] = value
        self.size += 1

    def tensors(self, device):
        return {
            key: torch.as_tensor(value[:self.size], device=device)
            for key, value in self.data.items()
        }

    def clear(self):
        self.size = 0


def compute_gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    """Timeouts bootstrap their final observation but never the following episode."""
    deltas = rewards + gamma * next_values * (~terminated) - values
    advantages = torch.empty_like(rewards)
    tail = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    episode_ends = terminated | truncated
    for index in reversed(range(rewards.shape[0])):
        tail = deltas[index] + gamma * gae_lambda * (~episode_ends[index]) * tail
        advantages[index] = tail
    return advantages, advantages + values


def _world_pose(parent, element):
    """Compose planar include/model/link/collision poses."""
    pose_element = element.find("pose")
    if pose_element is not None and pose_element.get("relative_to"):
        raise ValueError("World map requires parent-relative SDF poses")
    pose = np.fromstring(element.findtext("pose", "0 0 0 0 0 0"), sep=" ")
    if pose.shape != (6,) or np.any(np.abs(pose[3:5]) > 1e-8):
        raise ValueError("World map supports six-value poses with yaw rotation only")
    x, y, yaw = parent
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * pose[0] - s * pose[1], y + s * pose[0] + c * pose[1], yaw + pose[5]


def _model_file(uri, directory):
    if uri.startswith("model://"):
        import rospkg
        roots = [Path(value) for value in os.environ.get("GAZEBO_MODEL_PATH", "").split(os.pathsep) if value]
        roots.extend((directory.parent / "models", Path.home() / ".gazebo/models",
                      Path(rospkg.RosPack().get_path("turtlebot3_gazebo")) / "models"))
        relative = uri[len("model://"):]
        for root in roots:
            path = root / relative
            if path.exists():
                break
        else:
            raise FileNotFoundError("Cannot resolve Gazebo model URI: " + uri)
    else:
        path = Path(uri[len("file://"):] if uri.startswith("file://") else uri)
        if not path.is_absolute():
            path = directory / path
    if path.is_dir():
        config = ET.parse(path / "model.config").getroot()
        path = path / config.findtext("sdf")
    return path.resolve()


def _static_models(container, parent_pose, directory, parent_static=False):
    """Expand local model includes and yield static models in world coordinates."""
    for child in container:
        if child.tag not in ("model", "include"):
            continue
        override = None
        model_directory = directory
        if child.tag == "include":
            uri = child.findtext("uri").strip()
            if uri in ("model://sun", "model://ground_plane"):
                continue
            path = _model_file(uri, directory)
            model = ET.parse(path).getroot().find("model")
            if model is None:
                raise ValueError("Included SDF must contain a model: {}".format(path))
            include_pose = _world_pose(parent_pose, child)
            override = child.findtext("static")
            model_directory = path.parent
        else:
            model = child
            include_pose = parent_pose
        static_text = override if override is not None else model.findtext("static", str(parent_static))
        if static_text.lower() not in ("true", "1"):
            continue
        pose = _world_pose(include_pose, model)
        yield model, pose
        yield from _static_models(model, pose, model_directory, parent_static=True)


class GridMap:
    resolution = 0.2
    inflation_radius = 0.15
    world_half = 2.5

    def __init__(self, world_file):
        count = int(math.floor(self.world_half / self.resolution))
        self.centers = np.arange(-count, count + 1) * self.resolution
        self.visualize = False
        x, y = np.meshgrid(self.centers, self.centers)
        self.occupied = np.zeros(x.shape, dtype=np.bool_)
        half_cell = self.resolution / 2.0
        corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        world_file = Path(world_file).resolve()
        world = ET.parse(world_file).getroot().find("world")
        if world is None:
            raise ValueError("Expected an SDF world file")
        for model, model_pose in _static_models(world, (0.0, 0.0, 0.0), world_file.parent):
            for link in model.findall("link"):
                link_pose = _world_pose(model_pose, link)
                for collision in link.findall("collision"):
                    px, py, yaw = _world_pose(link_pose, collision)
                    c, s = math.cos(yaw), math.sin(yaw)
                    dx, dy = x - px, y - py
                    geometry = collision.find("geometry")
                    box, cylinder = geometry.find("box"), geometry.find("cylinder")
                    if box is not None:
                        half_x, half_y, _ = np.fromstring(box.findtext("size"), sep=" ") / 2.0
                        # Separating-axis test: cell axes and rotated rectangle axes.
                        overlap = (
                            (np.abs(dx) <= half_x * abs(c) + half_y * abs(s) + half_cell)
                            & (np.abs(dy) <= half_x * abs(s) + half_y * abs(c) + half_cell)
                            & (np.abs(c * dx + s * dy) <= half_x + half_cell * (abs(c) + abs(s)))
                            & (np.abs(-s * dx + c * dy) <= half_y + half_cell * (abs(c) + abs(s)))
                        )
                        # Disjoint rectangles attain their minimum distance at
                        # a vertex and the other rectangle. Inflation is round.
                        qx = dx[..., None] + half_cell * corners[:, 0]
                        qy = dy[..., None] + half_cell * corners[:, 1]
                        cell_distance_sq = (
                            np.maximum(np.abs(c * qx + s * qy) - half_x, 0.0) ** 2
                            + np.maximum(np.abs(-s * qx + c * qy) - half_y, 0.0) ** 2
                        ).min(axis=-1)
                        vx = c * half_x * corners[:, 0] - s * half_y * corners[:, 1]
                        vy = s * half_x * corners[:, 0] + c * half_y * corners[:, 1]
                        box_distance_sq = (
                            np.maximum(np.abs(dx[..., None] - vx) - half_cell, 0.0) ** 2
                            + np.maximum(np.abs(dy[..., None] - vy) - half_cell, 0.0) ** 2
                        ).min(axis=-1)
                        # Include touching boundaries despite floating-point roundoff.
                        overlap |= np.minimum(cell_distance_sq, box_distance_sq) <= self.inflation_radius ** 2 + 1e-12
                    elif cylinder is not None:
                        radius = float(cylinder.findtext("radius")) + self.inflation_radius
                        overlap = (
                            np.maximum(np.abs(dx) - half_cell, 0.0) ** 2
                            + np.maximum(np.abs(dy) - half_cell, 0.0) ** 2
                        ) <= radius ** 2 + 1e-12
                    else:
                        raise ValueError("World map supports box and cylinder collision geometry only")
                    self.occupied |= overlap

        self.free_cells = np.argwhere(~self.occupied)  # Row-major order resolves ties.
        if len(self.free_cells) == 0:
            raise ValueError("The rasterized world has no free cells")
        self.free_xy = self.centers[self.free_cells[:, ::-1]]
        first = tuple(self.free_cells[0])
        visited, pending = {first}, [first]
        while pending:
            for neighbor, _ in self.neighbors(pending.pop()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        if len(visited) != len(self.free_cells):
            raise ValueError("The rasterized grid contains disconnected free regions")
        self.task_points = np.array([[2, 2], [2, -2], [-2, 2], [-2, -2]], dtype=np.float64)
        for start in self.task_points:
            cell = self.nearest_free_cell(start)
            if not np.array_equal(self.cell_xy(cell), start):
                raise ValueError("A task corner is occupied in the rasterized map")
            for goal in self.task_points:
                self.distance(start, goal)

    def cell_xy(self, cell):
        row, col = cell
        return np.array([self.centers[col], self.centers[row]])

    def nearest_free_cell(self, xy):
        # Equivalent to nearest-grid mapping followed by nearest-free projection.
        index = np.argmin(np.sum((self.free_xy - np.asarray(xy)) ** 2, axis=1))
        return tuple(self.free_cells[index])

    def neighbors(self, cell):
        row, col = cell
        height, width = self.occupied.shape
        for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = row + dr, col + dc
            if not (0 <= nr < height and 0 <= nc < width) or self.occupied[nr, nc]:
                continue
            if dr and dc and (self.occupied[row + dr, col] or self.occupied[row, col + dc]):
                continue
            yield (nr, nc), self.resolution * (math.sqrt(2.0) if dr and dc else 1.0)

    def distance(self, position, goal):
        start, target = self.nearest_free_cell(position), self.nearest_free_cell(goal)
        best = {start: 0.0}
        queue = [(0.0, 0.0, start)]
        if self.visualize:
            parents, expanded = {}, []
        while queue:
            _, cost, cell = heapq.heappop(queue)
            if cost > best[cell]:
                continue
            if self.visualize:
                expanded.append(cell)
            if cell == target:
                if self.visualize:
                    path = [target]
                    while path[-1] != start:
                        path.append(parents[path[-1]])
                    self.last_path = self.centers[np.asarray(path[::-1])[:, ::-1]]
                    self.last_expanded = np.asarray(expanded)
                return cost
            for neighbor, edge_cost in self.neighbors(cell):
                candidate = cost + edge_cost
                if candidate < best.get(neighbor, math.inf):
                    best[neighbor] = candidate
                    if self.visualize:
                        parents[neighbor] = cell
                    dr, dc = abs(neighbor[0] - target[0]), abs(neighbor[1] - target[1])
                    heuristic = self.resolution * (max(dr, dc) + (math.sqrt(2.0) - 1.0) * min(dr, dc))
                    heapq.heappush(queue, (candidate + heuristic, candidate, neighbor))
        raise RuntimeError("No A* path on the validated static grid")


class AStarViewer:
    """Optional GUI for the same A* search and rewards used by the environment."""

    def __init__(self, grid):
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib import pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        self.grid, self.plt, self.closed = grid, plt, False
        plt.ion()
        self.figure, axis = plt.subplots(figsize=(8.4, 6.2))
        self.figure.canvas.manager.set_window_title("TurtleBot3 A*")
        self.figure.subplots_adjust(left=0.08, right=0.67, bottom=0.16, top=0.88)
        edges = np.r_[grid.centers - grid.resolution / 2.0, grid.centers[-1] + grid.resolution / 2.0]
        extent = (edges[0], edges[-1], edges[0], edges[-1])
        # Display world +x upward and +y leftward.
        axis.imshow(grid.occupied.T, origin="lower", extent=extent,
                    cmap=ListedColormap(["white", "#64748b"]), vmin=0, vmax=1)
        self.expanded_image = axis.imshow(
            np.ma.masked_all(grid.occupied.shape), origin="lower", extent=extent,
            cmap=ListedColormap(["#93c5fd"]), vmin=0, vmax=1, alpha=0.7,
        )
        self.path_line, = axis.plot([], [], color="#e11d48", linewidth=2, label="A* path")
        self.robot, = axis.plot([], [], "o", color="#16a34a", markersize=7, label="Robot")
        self.goal, = axis.plot([], [], "*", color="#eab308", markeredgecolor="#854d0e",
                               markersize=13, label="Goal")
        axis.set(xlim=(grid.world_half, -grid.world_half), ylim=(-grid.world_half, grid.world_half),
                 xlabel="y / m", ylabel="x / m", aspect="equal",
                 title="A* | grid {:.2f} m | inflation {:.2f} m".format(grid.resolution, grid.inflation_radius))
        axis.set_xticks(np.arange(-2, 3))
        axis.set_yticks(np.arange(-2, 3))
        axis.set_xticks(edges, minor=True)
        axis.set_yticks(edges, minor=True)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.grid(which="minor", color="#cbd5e1", linewidth=0.5)
        self.status_text = self.figure.text(0.71, 0.79, "Waiting for reset", va="top", family="monospace", fontsize=10)
        self.figure.legend(handles=[Patch(facecolor="#64748b", label="Occupied (inflated)"),
                                    Patch(facecolor="#93c5fd", label="Expanded"),
                                    self.path_line, self.robot, self.goal],
                           loc="lower center", bbox_to_anchor=(0.37, 0.01), ncol=3, fontsize=8)
        self.figure.canvas.mpl_connect("close_event", self.close)
        grid.viewer, grid.visualize = self, True
        plt.show(block=False)
        self.figure.canvas.draw()
        self.figure.canvas.flush_events()

    def update(self, info):
        expanded = np.zeros(self.grid.occupied.shape, dtype=bool)
        expanded[tuple(self.grid.last_expanded.T)] = True
        self.expanded_image.set_data(np.ma.masked_where(~expanded, np.ones(expanded.shape)).T)
        path = self.grid.last_path
        self.path_line.set_data(path[:, 1], path[:, 0])
        self.robot.set_data([info["y"]], [info["x"]])
        self.goal.set_data([info["goal_y"]], [info["goal_x"]])
        lines = ["step: {}".format(info["step"])]
        if info["step"] == 0:
            lines.append("d_A* prev: —")
        else:
            lines.append("d_A* prev: {:.6f} m".format(info["previous_astar_distance"]))
        lines.extend(["d_A* now : {:.6f} m".format(info["astar_distance"]), ""])
        for key in ("r_arrival", "r_step", "r_dist", "r_collision", "reward"):
            lines.append("{}: —".format(key) if info["step"] == 0 else "{}: {:+.6f}".format(key, info[key]))
        self.status_text.set_text("\n".join(lines))
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def close(self, event=None):
        if self.closed:
            return
        self.closed = True
        self.grid.visualize = False
        self.plt.close(self.figure)


def navigation_reward(previous_distance, distance, goal_distance, min_scan,
                      goal_radius=0.1, collision_distance=0.15):
    collision = min_scan < collision_distance
    reached = goal_distance < goal_radius and not collision
    parts = {
        "r_arrival": 100.0 if reached else 0.0,
        "r_step": -1,
        "r_dist": 5 * (previous_distance - distance),
        "r_collision": -100.0 if collision else 0.0,
    }
    return float(sum(parts.values())), reached, collision, parts


def goal_observation(ranges, position, yaw, velocity, goal, v_max, w_max):
    """One observation definition shared by the 2D and ROS adapters."""
    delta = np.asarray(goal) - position
    distance = float(np.linalg.norm(delta))
    heading = (math.atan2(delta[1], delta[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
    obs = np.concatenate((np.clip(ranges, 0, 3.5) / 3.5, [velocity[0] / v_max, velocity[1] / w_max,
                           distance / (5 * math.sqrt(2)), heading / math.pi])).astype(np.float32)
    return obs, distance, heading


def subgoal_reach_radius(goal_distance,exact=False):
    return .1 if exact or goal_distance<.5 else .3


def subgoal_switch_event(env,space,exact):
    visible=space.goal_is_safe(env.state);near=env.info['distance']<.5
    reason='running'
    if not exact:
        if visible and not env.goal_seen:reason='goal_visible'
        elif near and not env.goal_near:reason='goal_near'
    env.goal_seen|=visible;env.goal_near|=near
    return reason


class SubgoalProgress:
    def __init__(self, distance, heading, reach_radius, v_max, w_max):
        self.distance_improvement = .01 if reach_radius == .1 else .05
        self.heading_improvement = math.radians(5 if reach_radius == .1 else 15)
        self.stall_duration = 6. if reach_radius == .1 else 3.
        self.reach_radius = reach_radius
        self.best_distance = self.distance_anchor = distance
        self.best_heading = self.heading_anchor = abs(heading)
        self.last_progress = 0.
        self.limit = max(6., 3 + 2 * max(distance - reach_radius, 0) / v_max + 2 * abs(heading) / w_max)

    def update(self, distance, heading, elapsed):
        self.best_distance = min(self.best_distance, distance)
        self.best_heading = min(self.best_heading, abs(heading))
        if self.distance_anchor - self.best_distance >= self.distance_improvement or self.heading_anchor - self.best_heading >= self.heading_improvement:
            self.distance_anchor, self.heading_anchor = self.best_distance, self.best_heading
            self.last_progress = elapsed
        if distance < self.reach_radius:
            return 'subgoal_reached'
        if elapsed - self.last_progress >= self.stall_duration - 1e-9:
            return 'stalled'
        if elapsed >= self.limit - 1e-9:
            return 'time_limit'
        return 'running'




class OnlineOccupancyMap:
    """Public ternary map; raw evidence is never exposed to the Teacher."""
    resolution = .2
    shape = (60, 60)
    origin = np.array([-6., -6.])
    config = dict(resolution=.2, shape=(60, 60), origin=(-6., -6.), inflation=.15,
                  free_evidence=-.4, hit_evidence=.85, evidence_limit=4., max_range=3.5, hit_margin=.05)

    def __init__(self, angle_min, angle_increment):
        self.angles = angle_min + np.arange(360) * angle_increment
        self.log_odds = np.zeros(self.shape, np.float32)
        self.seen = np.zeros(self.shape, bool)

    def reset(self):
        self.log_odds.fill(0.)
        self.seen.fill(False)

    @classmethod
    def inside(cls, points):
        points = np.asarray(points)
        return ((points >= cls.origin) & (points < cls.origin + 12.)).all(-1)

    @classmethod
    def cells(cls, points):
        return np.floor((np.asarray(points) - cls.origin) / cls.resolution).astype(int)[..., ::-1]

    @classmethod
    def centers(cls, cells):
        return cls.origin + (np.asarray(cells)[..., ::-1] + .5) * cls.resolution

    def observe(self, ranges, position, yaw):
        sensor = np.asarray(position) - .032 * np.array([math.cos(yaw), math.sin(yaw)])
        directions = np.stack((np.cos(self.angles + yaw), np.sin(self.angles + yaw)), -1)
        ends = sensor + directions * ranges[:, None]
        if not self.inside(position) or not self.inside(sensor) or not self.inside(ends).all():
            raise ValueError('Pose or LiDAR observation outside fixed map [-6,6)x[-6,6); no observations were cropped')
        hits = ranges < self.config['max_range'] - self.config['hit_margin']
        step = self.resolution / 2
        distances = np.arange(0., self.config['max_range'] + 1e-8, step)
        samples = sensor + directions[:, None] * distances[None, :, None]
        valid = distances[None] <= (ranges - step * hits)[:, None]
        free = self.cells(samples[valid])
        occupied = self.cells(ends[hits])
        free_ids = np.unique(free[:, 0] * 60 + free[:, 1])
        hit_ids = np.unique(occupied[:, 0] * 60 + occupied[:, 1])
        previous = self.log_odds.flat[hit_ids].copy()
        self.log_odds.flat[free_ids] += self.config['free_evidence']
        self.log_odds.flat[hit_ids] = previous + self.config['hit_evidence']
        self.seen.flat[free_ids] = True
        self.seen.flat[hit_ids] = True
        np.clip(self.log_odds, -self.config['evidence_limit'], self.config['evidence_limit'], out=self.log_odds)

    def snapshot(self):
        return np.where(~self.seen, -1, np.where(self.log_odds < 0, 0, 1)).astype(np.int8)



class ContinuousSubgoalSpace:
    radius=3.5

    def __init__(self,angle_min,angle_increment):
        self.beams=angle_min+np.arange(360)*angle_increment
        self.directions=np.stack((np.cos(self.beams),np.sin(self.beams)),-1)
        self.angle_increment=abs(angle_increment)

    @staticmethod
    def minimum_radius(goal_distance):
        return .1 if goal_distance<.5 else .5

    @staticmethod
    def to_world(points,robot):
        s,c=robot[2:4]
        return np.asarray(points)@np.array([[c,s],[-s,c]])+robot[:2]

    @staticmethod
    def to_local(points,robot):
        s,c=robot[2:4]
        return (np.asarray(points)-robot[:2])@np.array([[c,-s],[s,c]])

    def is_safe(self,points,ranges):
        points=np.asarray(points,dtype=float).reshape(-1,2)
        lengths = np.linalg.norm(points, axis=1)
        axes = np.divide(points, lengths[:, None], out=np.zeros_like(points), where=lengths[:, None]>0.)
        # Coordinates are relative to the laser, 0.032 m behind base_link.
        start = np.array([.032, 0.])
        ends = points + start
        radius = .15 + np.maximum(np.linalg.norm(ends, axis=1), .032) * math.sin(self.angle_increment / 2)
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

    def goal_is_safe(self,state):
        distance,heading=float(state[362])*5*math.sqrt(2),float(state[363])*math.pi
        point=distance*np.array([math.cos(heading),math.sin(heading)])
        return bool(.1<=distance<=self.radius and self.is_safe(point,state[:360]*3.5)[0])

    def enforce_minimum(self,point,goal_distance):
        point=np.asarray(point,dtype=np.float64)
        length=float(np.linalg.norm(point))
        if length==0.:return point.copy()
        return point*max(length,self.minimum_radius(goal_distance))/length

    def invalid_reason(self,point,state):
        length=float(np.linalg.norm(point))
        distance=float(np.linalg.norm(state['robot'][4:6]-state['robot'][:2]))
        if length<self.minimum_radius(distance)-1e-6 or length>self.radius+1e-6:return 'radius'
        world=self.to_world(point,state['robot'])
        if not OnlineOccupancyMap.inside(world):return 'outside_map'
        cell=tuple(OnlineOccupancyMap.cells(world));occupancy=state['map'][cell]
        if occupancy==-1:return 'unknown'
        if occupancy==1:return 'occupied'
        if not self.is_safe(point,state['scan'])[0]:return 'lidar_unsafe'
        return ''

    def valid_mask(self,points,state):
        points=np.asarray(points,dtype=float).reshape(-1,2)
        lengths=np.linalg.norm(points,axis=1);world=self.to_world(points,state['robot'])
        goal_distance=np.linalg.norm(state['robot'][4:6]-state['robot'][:2])
        valid=(np.isfinite(points).all(1)&OnlineOccupancyMap.inside(world)
               &(lengths>=self.minimum_radius(goal_distance)-1e-6)&(lengths<=self.radius+1e-6))
        indices=np.flatnonzero(valid)
        cells=OnlineOccupancyMap.cells(world[indices])
        valid[indices]=state['map'][tuple(cells.T)]==0
        indices=np.flatnonzero(valid)
        if len(indices):valid[indices]=self.is_safe(points[indices],state['scan'])
        return valid

    def correct_towards_teacher(self,point,state,teacher_action):
        """Twelve bounded bisections from an already verified safe Teacher point."""
        safe=np.asarray(teacher_action,dtype=float).copy();unsafe=np.asarray(point,dtype=float)
        for _ in range(12):
            middle=(safe+unsafe)/2.
            if self.invalid_reason(middle,state):unsafe=middle
            else:safe=middle
        return safe


@dataclass
class TeacherRecommendation:
    action: np.ndarray
    valid: bool
    reason: str
    view: dict

    @classmethod
    def unavailable(cls,detail='not_used'):
        return cls(np.zeros(2,np.float32),False,'unavailable',dict(path=np.empty((0,2)),frontiers=np.empty((0,2)),
                                                               reference=np.empty((0,2)),detail=detail))

class FrontierTeacher:
    """One safe continuous waypoint from the public-map Frontier route; no retained anchor."""
    def __init__(self, weights=(1., 1., 1.), min_progress=.05):
        self.weights = np.asarray(weights)
        self.min_progress = min_progress
        r = OnlineOccupancyMap.resolution
        self.information_offsets = np.array([(dy, dx) for dy in range(-5, 6) for dx in range(-5, 6)
                                              if (dy*r)**2 + (dx*r)**2 <= 1. + 1e-9])

    @staticmethod
    def planning_free(occupancy):
        # Topology only: 0.15 m continuous clearance is checked on each waypoint's LiDAR sweep.
        return occupancy == 0

    @staticmethod
    def search(free, start):
        distance = np.full(free.shape, np.inf)
        parent = np.full(free.shape + (2,), -1, np.int16)
        if not free[start]:
            return distance, parent
        distance[start], parent[start] = 0., start
        queue = [(0., *start)]
        while queue:
            cost, row, col = heapq.heappop(queue)
            if cost > distance[row, col]:
                continue
            for dr, dc in ((-1,0),(0,-1),(0,1),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)):
                rr, cc = row+dr, col+dc
                if not (0 <= rr < free.shape[0] and 0 <= cc < free.shape[1]) or not free[rr,cc]:
                    continue
                if dr and dc and not (free[row+dr,col] and free[row,col+dc]):
                    continue
                proposed = cost + OnlineOccupancyMap.resolution * (math.sqrt(2) if dr and dc else 1.)
                if proposed < distance[rr,cc]:
                    distance[rr,cc], parent[rr,cc] = proposed, (row,col)
                    heapq.heappush(queue,(proposed,rr,cc))
        return distance, parent

    @staticmethod
    def frontiers(occupancy, free, reachable):
        unknown = occupancy == -1
        frontier = np.zeros_like(free)
        frontier[1:] |= unknown[:-1]
        frontier[:-1] |= unknown[1:]
        frontier[:,1:] |= unknown[:,:-1]
        frontier[:,:-1] |= unknown[:,1:]
        return np.argwhere(frontier & free & reachable)

    def information_gain(self, occupancy, cells):
        neighbors = cells[:,None] + self.information_offsets
        inside = ((neighbors >= 0) & (neighbors < 60)).all(-1)
        clipped = np.clip(neighbors,0,59)
        unknown = occupancy[clipped[:,:,0],clipped[:,:,1]] == -1
        return (unknown & inside).sum(-1) / inside.sum(-1)


    def recommend(self,state,space):
        occupancy,robot,ranges=state['map'],state['robot'],state['scan'];position,goal=robot[:2],robot[4:6]
        result=TeacherRecommendation.unavailable()
        local_goal=space.to_local(goal,robot);goal_distance=float(np.linalg.norm(local_goal))
        goal_action=(local_goal/space.radius).astype(np.float32)
        if .1<=goal_distance<=space.radius and not space.invalid_reason(goal_action*space.radius,state):
            result.action=goal_action;result.valid=True;result.reason='direct_goal'
            result.view.update(path=np.vstack((position,goal)),reference=goal[None].copy(),detail='safe_direct_goal')
            return result
        free=self.planning_free(occupancy);root=tuple(OnlineOccupancyMap.cells(position))
        if not free[root]:
            result.view['detail']='robot_not_free';return result
        start_distance,_=self.search(free,root);goal_cell=tuple(OnlineOccupancyMap.cells(goal))
        if free[goal_cell] and np.isfinite(start_distance[goal_cell]):
            target,reference=goal_cell,goal;result.reason='known_goal_route'
        else:
            cells=self.frontiers(occupancy,free,np.isfinite(start_distance))
            if not len(cells):
                result.view['detail']='no_reachable_frontier';return result
            points=OnlineOccupancyMap.centers(cells)
            costs=(self.weights[0]*start_distance[tuple(cells.T)]+self.weights[1]*np.linalg.norm(points-goal,axis=-1)
                   -self.weights[2]*self.information_gain(occupancy,cells))
            target=tuple(cells[int(costs.argmin())]);reference=OnlineOccupancyMap.centers(target)
            result.reason='frontier_exploration';result.view['frontiers']=points
        target_distance,parent=self.search(free,target)
        cell,route=root,[root]
        while cell!=target:
            cell=tuple(parent[cell]);route.append(cell)
        points=np.vstack((OnlineOccupancyMap.centers(route),reference))
        result.view.update(path=np.vstack((position,points)),reference=reference[None].copy())
        cells=np.argwhere(free & np.isfinite(target_distance))
        candidates=OnlineOccupancyMap.centers(cells)
        actions=(space.to_local(candidates,robot)/space.radius).astype(np.float32)
        local=actions*space.radius;lengths=np.linalg.norm(local,axis=-1)
        progress=target_distance[root]-target_distance[tuple(cells.T)]
        eligible=(lengths>=space.minimum_radius(goal_distance)) & (lengths<=space.radius) & (progress>self.min_progress)
        indices=np.flatnonzero(eligible)
        indices=indices[space.valid_mask(local[indices],state)]
        if not len(indices):
            result.view['detail']='no_safe_local_waypoint';return result
        path=result.view['path'];starts=path[:-1];segments=path[1:]-starts
        offsets=candidates[indices,None]-starts
        fractions=np.clip((offsets*segments).sum(-1)/np.maximum((segments**2).sum(-1),1e-12),0.,1.)
        deviation=np.linalg.norm(offsets-fractions[:,:,None]*segments,axis=-1).min(1)
        choice=indices[(progress[indices]-deviation).argmax()]
        result.action=actions[choice];result.valid=True;result.view['detail']='safe_path_waypoint'
        return result



HIGH_SPEC = dict(map_shape=(1,60,60),scan_shape=(360,),robot_shape=(6,),raw_state_dim=3966,
                 action_dim=2,action_coordinates='robot_cartesian_metres',policy='radial_squashed_gaussian')


def high_state(mapping,position,yaw,goal,ranges):
    return dict(map=mapping.snapshot(),scan=np.asarray(ranges,dtype=np.float32).copy(),
                robot=np.array([*position,math.sin(yaw),math.cos(yaw),*goal],np.float32))


def state_tensors(state,device):
    occupancy=torch.as_tensor(state['map'],dtype=torch.float32,device=device).reshape(-1,1,60,60)
    scan=torch.as_tensor(state['scan'],dtype=torch.float32,device=device).reshape(-1,360)/3.5
    robot=torch.as_tensor(state['robot'],dtype=torch.float32,device=device).reshape(-1,6)
    centers=torch.arange(60,device=device,dtype=torch.float32)*.2-5.9
    yy,xx=torch.meshgrid(centers,centers,indexing='ij')
    marks=[]
    for position in (robot[:,:2],robot[:,4:6]):
        squared=(xx-position[:,0,None,None]).square()+(yy-position[:,1,None,None]).square()
        marks.append(torch.exp(-squared/(2*.2**2))[:,None])
    return torch.cat((occupancy,*marks),dim=1),scan,robot/robot.new_tensor([6.,6.,1.,1.,6.,6.])


def make_map_encoder():
    return nn.Sequential(nn.Conv2d(3,16,3,2,1),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),
                         nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
                         nn.Flatten(),nn.Linear(1024,128),nn.ReLU())


def radial_squash(raw):
    radius=raw.norm(dim=-1,keepdim=True)
    ratio=torch.where(radius<1e-3,1.-radius.square()/3.+2.*radius.pow(4)/15.,
                      radius.tanh()/radius.clamp_min(1e-12))
    return 3.5*ratio*raw


def radial_inverse(action):
    scaled=action/3.5;radius=scaled.norm(dim=-1,keepdim=True)
    ratio=torch.where(radius<1e-3,1.+radius.square()/3.+radius.pow(4)/5.,
                      radius.clamp_max(1.-1e-6).atanh()/radius.clamp_min(1e-12))
    return ratio*scaled


def radial_log_prob(distribution,raw):
    radius=raw.norm(dim=-1)
    log_ratio=torch.where(radius<1e-3,torch.log1p(-radius.square()/3.+2.*radius.pow(4)/15.),
                          radius.tanh().clamp_min(1e-12).log()-radius.clamp_min(1e-12).log())
    log_radial=2.*(math.log(2.)-radius-F.softplus(-2.*radius))
    return distribution.log_prob(raw).sum(-1)-2.*math.log(3.5)-log_radial-log_ratio


class HighActor(nn.Module):
    def __init__(self,angle_min,angle_increment,prior_scale=1.,initial_log_std=-3.):
        super().__init__()
        angles=angle_min+torch.arange(360,dtype=torch.float64)*angle_increment
        directions=torch.stack((angles.cos(),angles.sin()),-1).float()
        self.register_buffer('directions',directions)
        self.register_buffer('sectors',F.normalize(directions.reshape(60,6,2).mean(1),dim=-1))
        self.prior_scale=prior_scale
        self.embedding=nn.Sequential(nn.Linear(20,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.score=nn.Linear(64,1);self.feature=nn.Sequential(nn.Linear(64,32),nn.Tanh())
        self.map_encoder=make_map_encoder();self.robot_encoder=nn.Sequential(nn.Linear(6,32),nn.ReLU())
        self.network=nn.Sequential(nn.Linear(192,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,2))
        self.log_std=nn.Parameter(torch.full((2,),float(initial_log_std)))

    def forward(self,maps,scan,robot,prior):
        points=(scan[:,:,None]*self.directions).reshape(-1,60,12)
        tokens=torch.cat((points,self.sectors[None].expand(len(scan),-1,-1),robot[:,None].expand(-1,60,-1)),-1)
        embedded=self.embedding(tokens)
        attention=(self.score(embedded).squeeze(-1)+self.prior_scale*prior.detach()).softmax(-1)
        pooled=(attention[:,:,None]*self.feature(embedded)).sum(1)
        mean=self.network(torch.cat((self.map_encoder(maps),pooled,self.robot_encoder(robot)),-1))
        return Normal(mean,self.log_std.exp()),attention


class HighValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.map_encoder=make_map_encoder()
        self.scan_encoder=nn.Sequential(nn.Linear(360,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        self.robot_encoder=nn.Sequential(nn.Linear(6,32),nn.ReLU())
        self.network=nn.Sequential(nn.Linear(192,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,1))

    def forward(self,maps,scan,robot):
        features=torch.cat((self.map_encoder(maps),self.scan_encoder(scan),self.robot_encoder(robot)),-1)
        return self.network(features).squeeze(-1)


class HighHyperFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(15,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
        nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)

    def forward(self,robot,neural,knowledge,floors):
        available=knowledge['available'].float()
        context=torch.cat((robot,knowledge['risks'],available[:,None],neural/3.5,knowledge['action']/3.5),-1)
        preference=self.network(context.detach()).softmax(-1)[:,1]
        alpha=available*(floors+(1.-floors)*preference)
        mixed=(1.-alpha[:,None])*neural+alpha[:,None]*knowledge['action']
        return mixed,alpha,preference


def empty_knowledge():
    return dict(action=np.zeros(2,np.float32),available=False,prior=np.zeros(60,np.float32),risks=np.zeros(4,np.float32),
                view=dict(frontiers=np.empty((0,2)),path=np.empty((0,2)),detail='not_used'),reason='unavailable')


class FrontierKnowledge:
    def __init__(self,profile,space,weights=(1.,1.,1.),min_progress=.05):
        self.space=space;self.teacher=FrontierTeacher(weights,min_progress)
        angles=profile['scan_angle_min']+np.arange(360)*profile['scan_angle_increment']
        angles=(angles+math.pi)%(2*math.pi)-math.pi
        self.masks=np.array([(angles>=-math.pi/4)&(angles<math.pi/4),
                             (angles>=math.pi/4)&(angles<3*math.pi/4),
                             (angles>=3*math.pi/4)|(angles<-3*math.pi/4),
                             (angles>=-3*math.pi/4)&(angles<-math.pi/4)])
        vectors=np.stack((np.cos(angles),np.sin(angles)),-1).reshape(60,6,2).mean(1)
        self.sector_angles=np.arctan2(vectors[:,1],vectors[:,0])

    def observe(self,state):
        recommendation=self.teacher.recommend(state,self.space)
        result=empty_knowledge()
        result.update(action=recommendation.action*3.5,available=recommendation.valid,
                      view=recommendation.view,reason=recommendation.reason)
        nearest=np.array([state['scan'][mask].min() for mask in self.masks])
        result['risks']=np.clip((.70-nearest)/.55,0.,1.).astype(np.float32)
        if recommendation.valid:
            angle=math.atan2(result['action'][1],result['action'][0])
            result['prior']=np.maximum(np.cos(self.sector_angles-angle),0.).astype(np.float32)
        return result


def knowledge_tensors(knowledge,device):
    return {key:torch.as_tensor(knowledge[key],device=device).reshape(-1,size)
            if size else torch.as_tensor(knowledge[key],device=device).reshape(-1)
            for key,size in (('action',2),('available',0),('prior',60),('risks',4))}


class HighRolloutBuffer:
    def __init__(self,capacity):
        self.capacity=capacity;self.size=0
        self.maps=np.empty((capacity,60,60),np.uint8);self.next_maps=np.empty_like(self.maps)
        self.scans=np.empty((capacity,360),np.float32);self.next_scans=np.empty_like(self.scans)
        self.robots=np.empty((capacity,6),np.float32);self.next_robots=np.empty_like(self.robots)
        self.knowledge=dict(action=np.empty((capacity,2),np.float32),available=np.empty(capacity,bool),
                            prior=np.empty((capacity,60),np.float32),risks=np.empty((capacity,4),np.float32))
        self.data=dict(raw_actions=np.empty((capacity,2),np.float32),log_probs=np.empty(capacity,np.float32),
                       floors=np.empty(capacity,np.float32),guidance=np.empty((capacity,3),np.float32),
                       rewards=np.empty(capacity,np.float32),terminated=np.empty(capacity,bool),truncated=np.empty(capacity,bool))

    def add(self,state,next_state,raw_action,log_prob,floor,knowledge,guidance,reward,terminated,truncated):
        i=self.size
        self.maps[i]=state['map']+1;self.next_maps[i]=next_state['map']+1
        self.scans[i]=state['scan'];self.next_scans[i]=next_state['scan']
        self.robots[i]=state['robot'];self.next_robots[i]=next_state['robot']
        for key in self.knowledge:self.knowledge[key][i]=knowledge[key]
        for key,value in zip(self.data,(raw_action,log_prob,floor,guidance,reward,terminated,truncated)):self.data[key][i]=value
        self.size+=1

    def tensors(self,device):
        sl=slice(0,self.size)
        states=state_tensors(dict(map=self.maps[sl].astype(np.int8)-1,scan=self.scans[sl],robot=self.robots[sl]),device)
        next_states=state_tensors(dict(map=self.next_maps[sl].astype(np.int8)-1,scan=self.next_scans[sl],robot=self.next_robots[sl]),device)
        return dict(states=states,next_states=next_states,knowledge=knowledge_tensors({k:v[sl] for k,v in self.knowledge.items()},device),
                    **{k:torch.as_tensor(v[sl],device=device) for k,v in self.data.items()})

    def clear(self):
        self.size=0
