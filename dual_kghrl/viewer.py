"""Optional Sim2D rendering. Plotting imports stay inside the viewer constructor."""
from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np


@dataclass
class EpisodeView:
    phase: str
    level: str
    role: str
    scenario: str
    seed: int
    mapping: object
    true_path: list = field(default_factory=list)
    odom_path: list = field(default_factory=list)
    steps: int = -1
    decisions: int = 0
    total_step: int = 0
    rho: float = 0.
    p_teacher: float = 0.
    subgoal: object = None
    teacher_view: object = None
    reason: str = 'reset'
    outcome: str = 'running'


class Sim2DViewer:
    def __init__(self, interactive=True, *, save_after_close=False, save_video=False):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import LineCollection, PatchCollection
        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure
        from matplotlib.patches import Circle, Patch, Rectangle

        self.interactive = interactive
        self.save_after_close = save_after_close
        self._video_writer = None
        if save_video:
            from imageio_ffmpeg import get_ffmpeg_exe
            self._ffmpeg_path = get_ffmpeg_exe()
        self.closed = False
        self._episodes = {}
        self._active = None
        self._agg_canvas = FigureCanvasAgg
        self._circle, self._rectangle = Circle, Rectangle
        if interactive:
            import matplotlib.pyplot as plt

            self._plt = plt
            self.figure = plt.figure(figsize=(8.5, 8.5))
            if self.figure.canvas.required_interactive_framework is None:
                plt.close(self.figure)
                raise RuntimeError('An interactive Matplotlib backend is needed for --render on. Use --render off for PNG output.')
        else:
            self.figure = Figure(figsize=(8.5, 8.5))
            FigureCanvasAgg(self.figure)
        self.figure.subplots_adjust(left=.11, right=.96, top=.98, bottom=.24)
        self.axis = self.figure.add_subplot(111, aspect='equal')
        self.axis.set(xlabel='x (m)', ylabel='y (m)')
        self.axis.grid(alpha=.16)
        self.status = self.figure.text(.06, .027, '', family='monospace', fontsize=9)
        free_color, occupied_color = (.25, .74, .53, .23), (.47, .30, .57, .5)
        self.map_image = self.axis.imshow(
            np.zeros((1, 1)), origin='lower', interpolation='nearest', vmin=-1, vmax=1,
            cmap=ListedColormap([(0, 0, 0, 0), free_color, occupied_color]),
            visible=False, zorder=1)
        self.map_legend = (Patch(facecolor=free_color, label='Observed free'),
                           Patch(facecolor=occupied_color, label='Observed occupied'))
        self.window = Rectangle((0, 0), 0, 0, fill=False, linestyle=':', edgecolor='#15803d',
                                visible=False, zorder=3, label='Rolling map window')
        self.axis.add_patch(self.window)
        self.walls = PatchCollection([], alpha=.76, edgecolor='#334155', linewidth=.8, zorder=3)
        self.axis.add_collection(self.walls)
        self.lidar = LineCollection([], colors='#0ea5e9', linewidths=.4, alpha=.17, zorder=2)
        self.axis.add_collection(self.lidar)
        self.true_line, = self.axis.plot([], [], color='#1d4ed8', lw=2, zorder=4, label='True trajectory')
        self.odom_line, = self.axis.plot([], [], '--', color='#ea580c', lw=1.5, zorder=4, label='Odometry trajectory')
        self.route, = self.axis.plot([], [], '-.', color='#7e22ce', lw=1.4, zorder=4, label='Teacher reference path')
        self.frontiers = self.axis.scatter([], [], s=12, color='#9333ea', alpha=.7, zorder=4, label='Frontiers')
        self.heading, = self.axis.plot([], [], color='#102a56', lw=2, zorder=6)
        self.robot, = self.axis.plot([], [], 'o', color='#1d4ed8', markersize=6, zorder=6)
        self.odom_robot, = self.axis.plot([], [], 'o', mfc='none', mec='#ea580c', markersize=7, zorder=6)
        self.goal, = self.axis.plot([], [], '*', color='#dc2626', ms=14, zorder=6, label='Goal')
        self.subgoal, = self.axis.plot([], [], 'D', color='#059669', ms=6, zorder=6, label='Active subgoal')
        self.figure.canvas.mpl_connect('close_event', self._on_close)
        if interactive:
            self.figure.show()

    @property
    def recording(self):
        return not self.closed or self.save_after_close

    def reset(self, env, *, phase, level, role, scenario, seed, mapping=None,
              total_step=0, rho=0., p_teacher=0.):
        if not self.recording:
            return
        self._episodes[env] = EpisodeView(phase, level, role, scenario, seed, mapping,
                                          total_step=total_step, rho=rho, p_teacher=p_teacher)
        self.update(env, reason='reset', pace=False)

    def begin_step(self, env, *, total_step=0, rho=0., p_teacher=0.):
        episode = self._episodes[env]
        episode.decisions += 1
        episode.total_step = total_step
        episode.rho, episode.p_teacher = rho, p_teacher

    def update(self, env, *, subgoal=None, teacher_view=None, reason=None, outcome=None, pace=True):
        if not self.recording:
            return
        episode = self._episodes[env]
        advanced = episode.steps != env.steps
        if advanced:
            episode.true_path.append(env.true_pos.copy())
            if env.odom_drift:
                episode.odom_path.append(env.odom_pos.copy())
            episode.steps = env.steps
        episode.subgoal = subgoal
        episode.teacher_view = teacher_view if episode.role == 'teacher' else None
        episode.reason = reason
        episode.outcome = env.outcome if outcome is None else outcome
        live = self.interactive and not self.closed
        if live or self._video_writer is not None:
            started = time.perf_counter()
            self._draw(env, episode)
            if self._video_writer is not None:
                if self.closed and type(self.figure.canvas) is not self._agg_canvas:
                    self._agg_canvas(self.figure)
                self._video_writer.grab_frame(facecolor='white')
        if live:
            canvas = self.figure.canvas
            canvas.draw_idle()
            canvas.flush_events()
            remaining = env.duration - (time.perf_counter() - started)
            if pace and advanced and remaining > 0 and not self.closed:
                canvas.start_event_loop(remaining)

    def _set_scene(self, env, episode):
        obstacles = env.obstacles
        patches, colors = [], []
        for x0, y0, x1, y1 in obstacles.aabb:
            patches.append(self._rectangle((x0, y0), x1-x0, y1-y0))
            colors.append('#64748b')
        for x, y, hx, hy, angle in obstacles.obb:
            c, s = np.cos(angle), np.sin(angle)
            corner = (x-c*hx+s*hy, y-s*hx-c*hy)
            patches.append(self._rectangle(corner, 2*hx, 2*hy, angle=np.degrees(angle)))
            colors.append('#a16207')
        for x, y, radius in obstacles.circle:
            patches.append(self._circle((x, y), radius))
            colors.append('#475569')
        self.walls.set_paths(patches)
        self.walls.set_facecolor(colors)
        # The first four boxes are the perimeter walls in the generated scenes.
        perimeter = obstacles.aabb[:4]
        self._bounds = (perimeter[:, :2].min(axis=0), perimeter[:, 2:].max(axis=0))
        self.goal.set_data([env.goal_xy[0]], [env.goal_xy[1]])
        handles = [self.true_line, self.goal]
        if env.odom_drift:
            handles.append(self.odom_line)
        if episode.mapping is not None:
            handles.extend((self.subgoal, self.window, *self.map_legend))
            if episode.role == 'teacher':
                handles.extend((self.frontiers, self.route))
        if self.figure.legends:
            self.figure.legends[0].remove()
        self.figure.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .10),
                           ncol=3, fontsize=8, frameon=False)
        self._active = episode

    @staticmethod
    def _line(artist, xy):
        points = np.asarray(xy).reshape(-1, 2)
        artist.set_data(points[:, 0], points[:, 1])

    def _draw(self, env, episode):
        if self._active is not episode:
            self._set_scene(env, episode)
        pose = env.true_pos
        forward = np.array([np.cos(env.true_yaw), np.sin(env.true_yaw)])
        sensor = pose + env.profile['sensor_offset'] * forward
        angles = env.beams + env.true_yaw
        endpoints = sensor + np.column_stack((np.cos(angles), np.sin(angles))) * env.ranges[:, None]
        self.lidar.set_segments(np.stack((np.broadcast_to(sensor, endpoints.shape), endpoints), axis=1))
        self._line(self.robot, [pose])
        self._line(self.heading, [pose, pose + .34 * forward])
        self._line(self.true_line, episode.true_path)
        self._line(self.odom_line, episode.odom_path)
        self._line(self.odom_robot, [env.odom_pos] if env.odom_drift else [])
        self._line(self.subgoal, [] if episode.subgoal is None else [episode.subgoal])
        knowledge = episode.teacher_view or {}
        self._line(self.route, knowledge.get('path', []))
        self.frontiers.set_offsets(np.asarray(knowledge.get('frontiers', [])).reshape(-1, 2))
        low, high = self._bounds
        mapping = episode.mapping
        self.map_image.set_visible(mapping is not None)
        self.window.set_visible(mapping is not None)
        if mapping is not None:
            origin = mapping.origin_xy
            size = np.asarray(mapping.shape[::-1]) * mapping.resolution
            edge = origin + size
            self.map_image.set_data(mapping.snapshot())
            self.map_image.set_extent((origin[0], edge[0], origin[1], edge[1]))
            self.window.set_bounds(*origin, *size)
            low, high = np.minimum(low, origin), np.maximum(high, edge)
        self.axis.set(xlim=(low[0]-.25, high[0]+.25), ylim=(low[1]-.25, high[1]+.25))
        distance = np.linalg.norm(env.goal_xy - pose)
        steps = 'low step {}'.format(env.steps)
        if episode.level == 'high':
            steps = 'high decision {} | '.format(episode.decisions) + steps
        detail = [steps, 'goal {:.2f} m'.format(distance), episode.outcome]
        if episode.level == 'high':
            detail.append('subgoal: {}'.format(episode.reason or 'running'))
        lines = ['{} | {} | {} | {}'.format(episode.phase, episode.level, episode.role, episode.scenario),
                 'seed {}'.format(episode.seed), ' | '.join(detail)]
        if episode.phase == 'TRAIN':
            lines.append('train step {} | rho {:.3f} | p_teacher {:.3f}'.format(
                episode.total_step, episode.rho, episode.p_teacher))
        self.status.set_text('\n'.join(lines))

    def save(self, env, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.interactive and self.closed:
            self._agg_canvas(self.figure)
        self._draw(env, self._episodes[env])
        self.figure.savefig(path, format='png', dpi=240)

    def start_video(self, path, duration):
        from matplotlib import rc_context
        from matplotlib.animation import FFMpegWriter

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = FFMpegWriter(fps=1. / duration, codec='libx264',
                              extra_args=['-pix_fmt', 'yuv420p', '-crf', '19', '-movflags', '+faststart'])
        with rc_context({'animation.ffmpeg_path': self._ffmpeg_path}):
            writer.setup(self.figure, str(path), dpi=160)
        self._video_writer = writer

    def finish_video(self):
        writer = self._video_writer
        self._video_writer = None
        writer.finish()

    def _on_close(self, event):
        self.closed = True

    def close(self):
        try:
            if self._video_writer is not None:
                self.finish_video()
        finally:
            if self.interactive and not self.closed:
                self._plt.close(self.figure)
            self.closed = True
