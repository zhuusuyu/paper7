"""Draw four standalone schematics of the navigation policy for a paper."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, Patch, Rectangle
import numpy as np


FIGURE_DIR = Path(__file__).resolve().parent
POLICY_DIR = FIGURE_DIR.parent / 'dual_kghrl'
sys.path.insert(0, str(POLICY_DIR))

from executors import ContinuousSubgoalSpace
from memory_map import RollingOccupancyMap
from sim2d_env import Obstacles, raycast


INK = '#213349'
MUTED = '#55667a'
GRID = '#dee6ed'
TEAL = '#126c82'
GOLD = '#ad651a'
VIOLET = '#5640a1'
OCCUPANCY_COLORS = ('#cbd6e1', '#fbfdff', '#293a50')
HEAT_COLORS = LinearSegmentedColormap.from_list('heat', ('#f7f8ff', '#c1c7ee', '#7b6dc7', '#2b195f'))

ROBOT = np.array([.09, .08])
GOAL = np.array([3.72, 3.06])
YAW = np.deg2rad(28.)
SIGMA = .20
WALLS = Obstacles(aabb=[[-1.6, -.6, -1.4, 2.9], [.75, 2.55, 4.4, 2.75],
                        [2.45, -2.7, 2.65, .35], [-4.1, -3.35, -.65, -3.15]])


def make_panel(title, subtitle):
    figure, axis = plt.subplots(figsize=(4.8, 4.65))
    figure.subplots_adjust(left=.14, right=.91, bottom=.19, top=.85)
    figure.text(.14, .95, title, ha='left', fontsize=13, weight='bold', color=INK)
    figure.text(.14, .905, subtitle, ha='left', fontsize=8.5, color=MUTED)
    axis.set_aspect('equal')
    axis.tick_params(labelsize=8, colors=MUTED, length=3)
    for spine in axis.spines.values():
        spine.set_color('#9aabbb')
        spine.set_linewidth(.7)
    return figure, axis


def schematic_map(profile):
    mapping = RollingOccupancyMap(profile)
    positions = np.array([[-3.1, -2.3], [-2.5, -2.], [-1.9, -1.6], [-1.3, -1.25], [-.55, -.55], ROBOT])
    for i, position in enumerate(positions):
        sensor = position + profile['sensor_offset'] * np.array([np.cos(YAW), np.sin(YAW)])
        angles = mapping.beams + YAW
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        ranges = raycast(sensor, directions, WALLS, profile['scan_max'])
        mapping.observe(ranges, position, YAW)
        if i == 0:
            first = (mapping.origin_xy, mapping.snapshot(), position)
        if i == 2:
            previous_origin = mapping.origin_xy
    return mapping, previous_origin, first


def draw_original_map(mapping, output_dir):
    """Export the continuous scene in the final window."""
    x, y = mapping.origin_xy
    width = mapping.resolution * mapping.shape[1]
    extent = (x, x + width, y, y + width)
    _, free, wall = OCCUPANCY_COLORS
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_axes([.115, .15, .816, .816], aspect='equal', facecolor=free)
    ax.set(xlim=extent[:2], ylim=extent[2:])
    legend = [Patch(fc=free, ec='#94a6b7', lw=.7, label='Free'),
              Patch(fc=wall, label='Occupied')]
    for x0, y0, x1, y1 in WALLS.aabb:
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, facecolor=wall))
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=.55)
    bearing = np.array([np.cos(YAW), np.sin(YAW)])
    ax.plot(*np.stack([ROBOT, ROBOT + .52*bearing]).T, color=TEAL, lw=2,
            solid_capstyle='round', zorder=4)
    robot, = ax.plot(*ROBOT, 'o', ms=10, color=TEAL, mec='white', mew=1,
                     label='Robot', zorder=5)
    goal, = ax.plot(*GOAL, '*', ms=16, color='#de901b', mec='#93520b', mew=.7,
                    label='Goal', zorder=5)
    ax.set_xticks(np.arange(x, x + width + 1, 2))
    ax.set_yticks(np.arange(y, y + width + 1, 2))
    ax.tick_params(length=3, colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#8194a8')
        spine.set_linewidth(.75)
    ax.set_xlabel(r'$x$ (m)', color=INK, labelpad=1)
    ax.set_ylabel(r'$y$ (m)', color=INK, labelpad=1)
    fig.legend(handles=[robot, goal, *legend], loc='lower center', frameon=False,
               ncol=5, columnspacing=1.15, handletextpad=.45, handlelength=1.15,
               fontsize=9, labelcolor=INK, borderaxespad=.4)
    path = output_dir / 'original_map_600dpi.png'
    fig.savefig(path, dpi=600, facecolor='white')
    plt.close(fig)
    print(path.resolve())


def draw_rolling_pair(mapping, previous, output_dir, windows_only=False, unlabeled=False,
                      high_contrast=False):
    """Two registered odometry views, with dropped and newly allocated cells."""
    old, grid0, start = previous
    new, grid1 = mapping.origin_xy, mapping.snapshot()
    dx, dy = new - old
    size = mapping.shape[0] * mapping.resolution
    x0, y0 = old
    x1, y1 = new
    prior, current = '#99502a', '#007970'
    unknown, free, wall = OCCUPANCY_COLORS
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.25))
    fig.subplots_adjust(left=.055, right=.985, bottom=.138, top=.878, wspace=.055)
    for i, (ax, origin, cells) in enumerate(zip(axes, [old, new], [grid0, grid1])):
        x, y = origin
        ax.set_aspect('equal')
        ax.set_xlim(x0-.25, x1+size+.25)
        ax.set_ylim(y0-.25, y1+size+.25)
        ax.set_xticks(np.arange(-8, 7, 2))
        ax.set_yticks(np.arange(-8, 7, 2))
        ax.set_axisbelow(True)
        ax.grid(color='#e8edf2', lw=.5)
        ax.tick_params(labelsize=8, colors=MUTED, length=2.5, pad=3)
        for side, spine in ax.spines.items():
            spine.set_visible(side in ('left', 'bottom'))
            spine.set_color('#b1bdc9')
        ax.imshow(cells, extent=(x, x+size, y, y+size), origin='lower',
                  cmap=ListedColormap(OCCUPANCY_COLORS), vmin=-1, vmax=1,
                  interpolation='nearest', zorder=2)
        edges = np.arange(cells.shape[0]+1) * mapping.resolution
        ax.vlines(x+edges, y, y+size, color=INK, alpha=.12, lw=.28, zorder=3)
        ax.hlines(y+edges, x, x+size, color=INK, alpha=.12, lw=.28, zorder=3)
        if i:
            # Exact L-shaped set differences for the positive x/y shift in this example.
            for left, bottom, w, h in [(x0, y0, dx, size), (x1, y0, size-dx, dy)]:
                ax.add_patch(Rectangle((left, bottom), w, h, facecolor='#fbede5',
                                       edgecolor='#eac5ae', hatch='///', lw=0, zorder=2))
            if high_contrast:
                for left, bottom, w, h in [(x1, y0+size, size, dy), (x0+size, y1, dx, size-dy)]:
                    ax.add_patch(Rectangle((left, bottom), w, h, facecolor='#ffdf2499',
                                           edgecolor='#604900bd', hatch='.', lw=0, zorder=3))
            ax.add_patch(Rectangle(new, size, size, fill=False, ec=current, lw=1.6, zorder=4))
            ax.text(x1+size/2, y0+size+dy/2, 'New cells', ha='center', va='center',
                    fontsize=9, weight='medium', color='#00584f', zorder=5)
            ax.text(x0+dx/2, y0+size/2, 'Discarded cells', rotation=90,
                    bbox=dict(fc='#fbede5', ec='none', pad=2), ha='center', va='center',
                    fontsize=9, color=prior, zorder=5)
            ax.text(-4.05, 2.34, 'Overlap', color=INK, fontsize=9, ha='center', zorder=5)
            ax.annotate('', xy=ROBOT, xytext=start, zorder=6,
                        arrowprops=dict(arrowstyle='-|>', color=current, lw=2,
                                        shrinkA=4, shrinkB=5, mutation_scale=12))
        if not windows_only or i == 0:
            ax.add_patch(Rectangle(old, size, size, fill=False, ec=prior, lw=1.35,
                                   linestyle=(0, (4, 2.3)), zorder=4))
        ax.plot(*start, 'o', ms=7, mfc='white', mec=prior, mew=1.25, zorder=7)
        ax.text(*start, r'  $p_0$', color=prior, va='top', ha='left', fontsize=10, zorder=8)
        if i:
            ax.plot(*ROBOT, 'o', ms=8, mfc=current, mec='white', mew=1, zorder=7)
            ax.text(*ROBOT, r'  $p_1$', color=current, va='bottom', ha='left', fontsize=10, zorder=8)
        ax.plot(*GOAL, '*', ms=12, color='#efa72d', mec=INK if high_contrast else '#93520b',
                mew=1.1 if high_contrast else .7, zorder=5)
        if windows_only or unlabeled:
            ax.set_axis_off()
            for text in ax.texts:
                if text.get_text():
                    text.set_visible(False)
            continue
        ax.set_title(('Previous window  $t_0$', 'Shifted window  $t_1$')[i],
                     color=(prior, current)[i], fontsize=12, weight='bold', pad=10)
    if unlabeled:
        suffix = 'high_contrast' if high_contrast else 'no_overlay'
        path = output_dir / f'rolling_occupancy_map_{suffix}_600dpi.png'
        fig.savefig(path, dpi=600, facecolor='white', bbox_inches='tight', pad_inches=.03)
        plt.close(fig)
        print(path.resolve())
        return
    if windows_only:
        # Export the full local extent without changing the annotated figure.
        fig.set_size_inches(5, 5)
        for i, (ax, (x, y)) in enumerate(zip(axes, (old, new))):
            axes[1-i].set_visible(False)
            ax.set_visible(True)
            ax.set_position([0, 0, 1, 1])
            ax.set(xlim=(x, x+size), ylim=(y, y+size))
            path = output_dir / f'rolling_window_t{i}_600dpi.png'
            fig.savefig(path, dpi=600, facecolor='white')
            print(path.resolve())
        plt.close(fig)
        return
    axes[0].set_ylabel(r'$y$ (m)', color=INK, fontsize=9)
    for ax in axes:
        ax.set_xlabel(r'$x$ (m)', color=INK, labelpad=1, fontsize=9)
    axes[0].annotate('', xy=(x0+size, 4.5), xytext=(x0, 4.5),
                     arrowprops=dict(arrowstyle='<->', color=MUTED, lw=.9, shrinkA=0, shrinkB=0))
    axes[0].text(x0+size/2, 4.84, '12 m  ·  60 cells', ha='center', color=MUTED, fontsize=9)
    axes[1].text(x0+dx/2, y0+size+dy/2, f'Δx = {dx:.1f} m\nΔy = {dy:.1f} m',
                 ha='center', va='center', color=current, fontsize=8)
    handles = [Line2D([], [], marker='o', color=prior, ls='', ms=7, label=r'Robot at $t_0$'),
               Line2D([], [], marker='o', color=current, ls='', ms=7, label=r'Robot at $t_1$'),
               Line2D([], [], marker='*', color='#efa72d', mec='#93520b', ls='', ms=11, label='Goal'),
               Patch(fc=free, ec='#94a6b7', lw=.7, label='Free'),
               Patch(fc=wall, label='Occupied'), Patch(fc=unknown, label='Unknown')]
    fig.legend(handles=handles, loc='lower center', frameon=False, ncol=6,
               columnspacing=1.8, handletextpad=.55, handlelength=1.3, fontsize=9,
               labelcolor=INK, borderaxespad=.35)
    path = output_dir / 'rolling_occupancy_map_600dpi.png'
    fig.savefig(path, dpi=600, facecolor='white')
    plt.close(fig)
    print(path.resolve())


def draw_occupancy(mapping, previous_origin):
    figure, axis = make_panel('Rolling occupancy map', '60 × 60 grid  ·  0.20 m per cell')
    origin = mapping.origin_xy
    width, height = np.asarray(mapping.shape[::-1]) * mapping.resolution
    edge = origin + [width, height]
    extent = (origin[0], edge[0], origin[1], edge[1])
    axis.imshow(mapping.snapshot(), cmap=ListedColormap(OCCUPANCY_COLORS),
                norm=BoundaryNorm([-1.5, -.5, .5, 1.5], 3),
                origin='lower', extent=extent, interpolation='nearest')
    axis.add_patch(Rectangle(previous_origin, width, height, fill=False, edgecolor=MUTED,
                             linestyle=(0, (4, 3)), linewidth=1.0))
    axis.add_patch(Rectangle(origin, width, height, fill=False, edgecolor=TEAL, linewidth=1.35))
    prior_center = previous_origin + np.array([width, height]) / 2
    axis.annotate('', xy=ROBOT, xytext=prior_center,
                  arrowprops={'arrowstyle': '->', 'color': TEAL, 'ls': ':', 'lw': 1.1, 'shrinkB': 4})
    axis.scatter(*prior_center, s=20, facecolor='white', edgecolor=TEAL, linewidth=.9, zorder=4)
    axis.scatter(*ROBOT, s=24, c=TEAL, edgecolor='white', linewidth=.6, zorder=5)
    axis.annotate('Robot', ROBOT, xytext=(6, -8), textcoords='offset points', fontsize=8, color=TEAL)
    axis.scatter(*GOAL, marker='*', s=58, c=GOLD, edgecolor='white', linewidth=.6, zorder=5)
    axis.annotate('Goal', GOAL, xytext=(5, 5), textcoords='offset points', fontsize=8, color=GOLD)
    axis.set(xlim=(previous_origin[0] - .4, edge[0] + .4), ylim=(previous_origin[1] - .4, edge[1] + .4),
             xlabel='Odometry x (m)', ylabel='Odometry y (m)')
    cells = [Patch(facecolor=color, edgecolor='#8e9eaf', linewidth=.5, label=label) for color, label in
             zip(OCCUPANCY_COLORS, ('Unknown', 'Free', 'Occupied'))]
    windows = [Line2D([], [], c=TEAL, label='Current window'),
               Line2D([], [], c=MUTED, ls='--', label='Previous window')]
    axis.legend(handles=[*cells, *windows], ncol=3, bbox_to_anchor=(.5, -.20), loc='upper center',
                fontsize=7.2, frameon=False, columnspacing=1.2)
    return figure


def draw_heatmap(label, center, mapping, marker_color):
    figure, axis = make_panel(f'{label} heatmap', r'Gaussian encoding with $\sigma = 0.20\,\mathrm{m}$')
    origin = mapping.origin_xy
    height, width = mapping.shape
    cell = mapping.resolution
    x = origin[0] + (np.arange(width) + .5) * cell
    y = origin[1] + (np.arange(height) + .5) * cell
    values = np.exp(-((x[None, :] - center[0])**2 + (y[:, None] - center[1])**2) / (2 * SIGMA**2))
    edge = origin + np.array([width, height]) * cell
    extent = (origin[0], edge[0], origin[1], edge[1])
    heat = axis.imshow(values, cmap=HEAT_COLORS, vmin=0., vmax=1., origin='lower', extent=extent,
                       interpolation='nearest')
    axis.set(xlabel='Odometry x (m)', ylabel='Odometry y (m)')
    axis.scatter(*center, s=49, facecolor='none', edgecolor=marker_color, linewidth=1.1, zorder=4)

    inset = axis.inset_axes([.055, .61, .32, .32])
    inset.imshow(values, cmap=HEAT_COLORS, vmin=0., vmax=1., origin='lower', extent=extent,
                 interpolation='nearest')
    lower = origin + (np.floor((center - origin) / cell) - 3) * cell
    upper = lower + 7 * cell
    inset.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
              xticks=np.linspace(lower[0], upper[0], 8), yticks=np.linspace(lower[1], upper[1], 8))
    inset.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    inset.grid(color='white', linewidth=.45, alpha=.65)
    inset.scatter(*center, s=14, facecolor='none', edgecolor='white', linewidth=.8, zorder=4)
    for spine in inset.spines.values():
        spine.set_color(marker_color)
        spine.set_linewidth(.75)
    axis.add_patch(Rectangle(lower, *(upper - lower), fill=False, ec=marker_color, lw=.7, alpha=.65))
    figure.add_artist(ConnectionPatch(xyA=(1., .15), coordsA=inset.transAxes,
                                     xyB=(lower[0], (lower[1] + upper[1]) / 2), coordsB=axis.transData,
                                     color=marker_color, linewidth=.7, alpha=.65, zorder=5))

    color_axis = figure.add_axes([.927, .30, .023, .44])
    bar = figure.colorbar(heat, cax=color_axis, ticks=[0, .5, 1])
    bar.ax.tick_params(labelsize=7, length=2, colors=MUTED)
    bar.outline.set_linewidth(.55)
    return figure


def draw_subgoal():
    radius = ContinuousSubgoalSpace.radius
    normalized_action = np.array([.70, .38])
    forward, left = radius * normalized_action
    figure, axis = make_panel('Continuous subgoal selection', r'Robot-frame displacement $\Delta\mathbf{p} = 3.5\,\mathbf{a}$ m')
    axis.add_patch(Circle((0, 0), radius, facecolor='#f1f4fa', edgecolor='#6f83a1', linewidth=1.25))
    axis.axhline(0, color=GRID, lw=.8)
    axis.axvline(0, color=GRID, lw=.8)
    axis.plot([left, left, 0], [0, forward, forward], c='#9993b6', ls=':', lw=1.)
    axis.annotate('', xy=(left, forward), xytext=(0, 0),
                  arrowprops={'arrowstyle': '-|>', 'color': VIOLET, 'lw': 1.7, 'mutation_scale': 10})
    axis.scatter(0, 0, s=25, color=TEAL, edgecolor='white', linewidth=.55, zorder=5)
    axis.scatter(left, forward, marker='D', s=32, color=VIOLET, edgecolor='white', linewidth=.55, zorder=5)
    axis.annotate('Selected subgoal', (left, forward), xytext=(7, 5), textcoords='offset points',
                  fontsize=8, color=VIOLET)
    axis.annotate('Robot', (0, 0), xytext=(5, -13), textcoords='offset points', fontsize=8, color=TEAL)
    axis.text(0, -2.65, '3.5 m action radius', ha='center', fontsize=8, color=MUTED)
    limit = radius + .33
    axis.set(xlim=(limit, -limit), ylim=(-limit, limit), xticks=[3, 2, 1, 0, -1, -2, -3],
             yticks=range(-3, 4), xlabel='Robot y (m, + left)', ylabel='Robot x (m, + forward)')
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    exports = parser.add_mutually_exclusive_group()
    exports.add_argument('--maps-only', action='store_true', help='Export only the two 600 dpi PNG maps')
    exports.add_argument('--windows-only', action='store_true', help='Export both 12 m windows without labels')
    exports.add_argument('--unlabeled', action='store_true', help='Export the rolling pair without text or axes')
    exports.add_argument('--high-contrast', action='store_true', help='Export the unlabeled pair with dotted yellow new cells')
    parser.add_argument('--format', choices=('pdf', 'png'), default='pdf')
    parser.add_argument('--output-dir', type=Path, default=FIGURE_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile = json.loads((POLICY_DIR / 'robot_profile.json').read_text())
    mapping, previous_origin, first = schematic_map(profile)
    if args.unlabeled or args.high_contrast:
        draw_rolling_pair(mapping, first, args.output_dir, unlabeled=True, high_contrast=args.high_contrast)
        return
    if args.windows_only:
        draw_rolling_pair(mapping, first, args.output_dir, windows_only=True)
        return
    if args.maps_only:
        draw_original_map(mapping, args.output_dir)
        draw_rolling_pair(mapping, first, args.output_dir)
        return
    figures = (
        ('rolling_occupancy_map', draw_occupancy(mapping, previous_origin)),
        ('robot_heatmap', draw_heatmap('Robot position', ROBOT, mapping, TEAL)),
        ('goal_heatmap', draw_heatmap('Goal position', GOAL, mapping, GOLD)),
        ('continuous_subgoal_selection', draw_subgoal()),
    )
    for name, figure in figures:
        path = args.output_dir / f'{name}.{args.format}'
        figure.savefig(path, dpi=320, bbox_inches='tight', pad_inches=.12)
        plt.close(figure)
        print(path.resolve())


if __name__ == '__main__':
    main()
