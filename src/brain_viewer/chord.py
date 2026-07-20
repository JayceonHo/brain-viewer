"""Chord-diagram visualization for brain_viewer.

Renders salient functional connections as a circular "chord diagram",
matching the style of ``example.png``: ROIs are arranged around a circle,
grouped into contiguous colored arcs by functional network/community
(e.g. Yeo-7 + CB&SC), with each ROI labeled radially, and salient edges
drawn as curved chords through the circle's interior. This is a
purely-2D, schematic (non-anatomical) complement to
:func:`brain_viewer.viz.plot_salient_edges`'s glass-brain view -- built
directly on matplotlib (no new dependency).

Network/community membership and per-node labels are supplied via a
separate node file (see :func:`brain_viewer.io.read_node_file`,
e.g. ``cc200_.node``/``aal116_.node``) and an optional community-name
file (see :func:`brain_viewer.io.read_community_file`, e.g.
``community.txt``) -- kept as parallel inputs rather than attributes of
:class:`brain_viewer.atlases.Atlas`, since not every atlas has this
grouping defined and it's specific to this plot type.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import numpy as np

from brain_viewer.io import (
    CommunityName,
    MatrixInput,
    NodeCommunityInfo,
    read_community_file,
    read_edge_matrix,
    read_node_file,
)

# Default 8-network color palette, matching example.png's legend order
# (network id -> hex color). Falls back to a generated color for any
# network id not covered here (e.g. a custom/larger community scheme).
DEFAULT_NETWORK_COLORS = {
    0: "#e41a1c",  # CB&SC - red
    1: "#377eb8",  # VN - blue
    2: "#4daf4a",  # SMN - green
    3: "#984ea3",  # DAN - purple
    4: "#ff7f00",  # VAN - orange
    5: "#8c564b",  # LN - brown
    6: "#f781bf",  # FPN - pink
    7: "#999999",  # DMN - gray
}

CHORD_COLOR = "#6a8fbf"  # gray-blue, matching example.png's chord color
GAP_DEGREES = 2.0  # angular gap between consecutive network arcs


def plot_chord(
    edge_matrix: MatrixInput,
    node_file: Union[str, "NodeCommunityInfo"],
    *,
    community_file: Optional[Union[str, Dict[int, CommunityName]]] = None,
    top_edges: Optional[int] = None,
    title: Optional[str] = None,
    output_file: Optional[str] = None,
    network_colors: Optional[Dict[int, str]] = None,
    chord_color: str = CHORD_COLOR,
    label_fontsize: float = 5.5,
    legend_fontsize: float = 11,
    min_chord_width: float = 0.6,
    max_chord_width: float = 4.0,
    dpi: float = 300,
    figsize: float = 10.0,
):
    """Render a chord diagram of salient functional connections.

    Args:
        edge_matrix: N x N binary or weighted matrix (path to a text file
            or an ndarray; see :func:`brain_viewer.io.read_edge_matrix`).
            N must equal the number of rows in ``node_file``.
        node_file: Path to a BrainNet-Viewer-style ``.node`` file (see
            :func:`brain_viewer.io.read_node_file`), or an already-parsed
            :class:`~brain_viewer.io.NodeCommunityInfo`. Supplies each
            node's network/community id (used for arc grouping/coloring)
            and label (used for the radial text annotation), in the same
            row order as ``edge_matrix``.
        community_file: Optional path to a ``community.txt``-style file
            (see :func:`brain_viewer.io.read_community_file`) or an
            already-parsed ``{network_id: CommunityName}`` dict, used to
            build the legend (abbreviation shown per color). If omitted,
            the legend uses "Network <id>" as a fallback label.
        top_edges: If given, only the top-N salient edges by
            ``abs(weight)`` are drawn (ties broken by original row-major
            matrix order, for determinism); all other edges are dropped.
            If omitted, all nonzero edges are drawn.
        title: Optional plot title.
        output_file: If given, save the static plot to this path (e.g.
            "chord.png"); the figure is closed after saving.
        network_colors: Optional ``{network_id: color}`` override for the
            default 8-network palette (matching example.png).
        chord_color: Color used for all chords (edges).
        label_fontsize: Font size for the per-node radial text labels.
        legend_fontsize: Font size for the network legend.
        min_chord_width: Line width (points) for the weakest drawn edge.
        max_chord_width: Line width (points) for the strongest drawn edge.
            Edge weights are linearly scaled between
            ``min_chord_width`` and ``max_chord_width``; for binary
            (0/1) matrices every edge gets ``max_chord_width``.
        dpi: Resolution (dots per inch) used when saving the static plot.
        figsize: Figure size (inches, square) for the plot.

    Returns:
        The matplotlib :class:`~matplotlib.figure.Figure`. If
        ``output_file`` is given, the figure is saved and closed and
        ``None`` is returned (mirroring
        :func:`brain_viewer.viz.plot_salient_rois`'s convention).
    """
    import matplotlib.pyplot as plt

    info = node_file if isinstance(node_file, NodeCommunityInfo) else read_node_file(node_file)

    matrix = read_edge_matrix(edge_matrix)
    if matrix.shape[0] != info.n_rois:
        raise ValueError(
            f"Edge matrix shape {matrix.shape} does not match node file "
            f"with {info.n_rois} rows."
        )

    if community_file is None:
        community_names: Dict[int, CommunityName] = {}
    elif isinstance(community_file, dict):
        community_names = community_file
    else:
        community_names = read_community_file(community_file)

    colors = dict(DEFAULT_NETWORK_COLORS)
    if network_colors:
        colors.update(network_colors)

    order, node_angles, arc_bounds = _compute_layout(info.network_ids)

    edges = _select_edges(matrix, top_edges=top_edges)

    fig, ax = plt.subplots(figsize=(figsize, figsize), subplot_kw={"aspect": "equal"})
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")

    _draw_arcs(ax, arc_bounds, info.network_ids, order, colors)
    _draw_node_labels(ax, order, node_angles, info.labels, label_fontsize)
    _draw_chords(ax, edges, node_angles, chord_color, min_chord_width, max_chord_width)
    _draw_legend(ax, arc_bounds, colors, community_names, legend_fontsize)

    if title:
        ax.set_title(title)

    if output_file is not None:
        fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


def _compute_layout(network_ids: np.ndarray):
    """Group node indices contiguously by network id (in the order
    network ids first appear... actually: sorted by network id, in the
    *original* per-network row order -- see module docstring / design
    notes), and compute each node's angular position + each network arc's
    angular bounds around a full 360-degree circle, leaving a small gap
    between consecutive network arcs.

    Returns:
        order: array of original node indices, grouped by network (this
            is the "naive" per-network row order the user requested --
            i.e. just filter+concatenate, no re-sorting within a group).
        node_angles: dict {original_node_index: angle_in_degrees}, angle
            measured counter-clockwise from the positive x-axis, matching
            matplotlib's convention.
        arc_bounds: dict {network_id: (min_angle, max_angle)} in degrees
            (min_angle < max_angle always), spanning that network's
            contiguous block of nodes.
    """
    unique_networks = sorted(set(int(n) for n in network_ids))
    n_groups = len(unique_networks)
    total_gap = GAP_DEGREES * n_groups
    usable_degrees = 360.0 - total_gap
    n_total = len(network_ids)

    order = []
    arc_bounds = {}
    node_angles = {}

    # Start at the top (90 degrees) and go clockwise, matching example.png's
    # layout (first network starts near the top and wraps clockwise).
    cursor = 90.0
    for net_id in unique_networks:
        indices = [i for i, n in enumerate(network_ids) if int(n) == net_id]
        span = usable_degrees * (len(indices) / n_total)
        start = cursor
        end = cursor - span
        arc_bounds[net_id] = (end, start)

        if len(indices) == 1:
            node_angles[indices[0]] = (start + end) / 2.0
        else:
            step = span / len(indices)
            for k, idx in enumerate(indices):
                node_angles[idx] = start - step * (k + 0.5)

        order.extend(indices)
        cursor = end - GAP_DEGREES

    return order, node_angles, arc_bounds


def _select_edges(matrix: np.ndarray, top_edges: Optional[int]):
    """Return a list of (i, j, weight) for the upper triangle's nonzero
    entries (assumes a symmetric matrix; each undirected edge is listed
    once), optionally keeping only the top-N by |weight| (ties broken by
    row-major (i, j) order for determinism).
    """
    n = matrix.shape[0]
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            w = matrix[i, j]
            if w != 0:
                edges.append((i, j, float(w)))

    if top_edges is not None and top_edges < len(edges):
        edges = sorted(edges, key=lambda e: (-abs(e[2]), e[0], e[1]))[:top_edges]

    return edges


def _draw_arcs(ax, arc_bounds, network_ids, order, colors):
    import matplotlib.patches as mpatches

    ring_outer = 1.0
    ring_inner = 0.94
    for net_id, (min_angle, max_angle) in arc_bounds.items():
        color = colors.get(net_id, "#333333")
        wedge = mpatches.Wedge(
            (0, 0), ring_outer, min_angle, max_angle, width=ring_outer - ring_inner,
            facecolor=color, edgecolor="white", linewidth=0.5,
        )
        ax.add_patch(wedge)


def _draw_node_labels(ax, order, node_angles, labels, fontsize):
    radius = 1.03
    for idx in order:
        angle_deg = node_angles[idx]
        angle_rad = np.deg2rad(angle_deg)
        x, y = radius * np.cos(angle_rad), radius * np.sin(angle_rad)

        # Rotate label text to be readable, following the circle: right
        # half reads left-to-right outward, left half is flipped 180 so
        # it also reads outward instead of upside-down.
        rotation = angle_deg
        ha = "left"
        if 90 < (angle_deg % 360) < 270:
            rotation = angle_deg + 180
            ha = "right"

        ax.text(
            x, y, labels[idx],
            rotation=rotation, rotation_mode="anchor",
            ha=ha, va="center", fontsize=fontsize,
        )


def _draw_chords(ax, edges, node_angles, chord_color, min_width, max_width):
    if not edges:
        return

    weights = [abs(w) for _, _, w in edges]
    w_min, w_max = min(weights), max(weights)
    all_binary = w_min == w_max

    ring_inner = 0.94
    for i, j, w in edges:
        if all_binary:
            width = max_width
        else:
            frac = (abs(w) - w_min) / (w_max - w_min)
            width = min_width + frac * (max_width - min_width)

        a1 = np.deg2rad(node_angles[i])
        a2 = np.deg2rad(node_angles[j])
        p1 = np.array([ring_inner * np.cos(a1), ring_inner * np.sin(a1)])
        p2 = np.array([ring_inner * np.cos(a2), ring_inner * np.sin(a2)])

        _draw_bezier_chord(ax, p1, p2, chord_color, width)


def _draw_bezier_chord(ax, p1, p2, color, width):
    """Draw a quadratic Bezier curve from p1 to p2, bowing through (or
    near) the circle's center -- the same "chords through the middle"
    look used by example.png (and by Circos-style chord diagrams
    generally).
    """
    from matplotlib.path import Path as MplPath
    import matplotlib.patches as mpatches

    # Bow the control point toward the center, but not exactly at it, so
    # that many chords remain visually distinguishable instead of all
    # crossing through one exact point.
    control = 0.15 * (p1 + p2)

    path = MplPath(
        [tuple(p1), tuple(control), tuple(p2)],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
    )
    patch = mpatches.PathPatch(
        path, facecolor="none", edgecolor=color, linewidth=width, alpha=0.65,
    )
    ax.add_patch(patch)


def _draw_legend(ax, arc_bounds, colors, community_names, fontsize):
    import matplotlib.patches as mpatches

    handles = []
    labels = []
    for net_id in sorted(arc_bounds):
        color = colors.get(net_id, "#333333")
        name = community_names.get(net_id)
        label = name.abbr if name is not None else f"Network {net_id}"
        handles.append(mpatches.Patch(facecolor=color, edgecolor="none"))
        labels.append(label)

    ax.legend(
        handles, labels, loc="lower right", bbox_to_anchor=(1.35, -0.05),
        fontsize=fontsize, frameon=False, handlelength=1.2, handleheight=1.2,
    )
