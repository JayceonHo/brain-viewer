"""Visualization functions for brain_viewer.

Built on top of :mod:`nilearn.plotting`, which renders node coordinates and
an adjacency matrix on a glass-brain schematic (:func:`plot_connectome`) or
as an interactive 3-D HTML view (:func:`view_connectome`).

Two primary entry points:

* :func:`plot_salient_rois` -- highlight a user-supplied set of "salient"
  ROI indices as nodes on the brain, with all other regions hidden (no
  edges are drawn; this is a pure node/region highlight view).

* :func:`plot_salient_edges` -- visualize a salient functional connectivity
  pattern given as an N x N (binary or weighted) matrix, drawing edges
  between connected ROIs.

Both support an optional ``show_labels`` flag to annotate each plotted ROI
with its atlas region name (static plots only -- see the "Label support"
note below).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from brain_viewer.atlases import Atlas
from brain_viewer.io import MatrixInput, RoiInput, read_edge_matrix, read_roi_indices


def plot_salient_rois(
    roi_indices: RoiInput,
    atlas: Atlas,
    *,
    node_color: str = "crimson",
    node_size: float = 60,
    title: Optional[str] = None,
    output_file: Optional[str] = None,
    interactive: bool = False,
    display_mode: str = "ortho",
    show_labels: bool = False,
    label_fontsize: float = 7,
    dpi: float = 300,
):
    """Visualize a set of salient brain ROIs on a glass-brain schematic.

    Args:
        roi_indices: Salient ROI indices (1-based), as an iterable of ints
            or a path to a text file (see :func:`brain_viewer.io.read_roi_indices`).
        atlas: The :class:`~brain_viewer.atlases.Atlas` to use (AAL116 or CC200).
        node_color: Color for the highlighted ROI markers.
        node_size: Marker size for the highlighted ROIs.
        title: Optional plot title.
        output_file: If given, save the static plot to this path (e.g. "out.png").
            Ignored when ``interactive=True``.
        interactive: If True, return an interactive HTML view
            (:func:`nilearn.plotting.view_connectome`-based) instead of a
            static matplotlib figure. Note: region-name labels
            (``show_labels``) are only supported for static plots -- see
            "Label support" below.
        display_mode: Glass-brain display mode for static plots
            ("ortho", "x", "y", "z", "lyrz", etc.). Ignored when interactive.
        show_labels: If True, annotate each plotted ROI with its atlas
            region name (static plots only).
        label_fontsize: Font size for ROI name annotations.
        dpi: Resolution (dots per inch) used when saving the static plot.
            Defaults to 300, suitable for direct use in print/publication
            figures. Ignored when ``interactive=True`` or ``output_file``
            is not given.

    Label support:
        nilearn's ``view_connectome`` (used for ``interactive=True``) has no
        API for per-node hover/text labels, so ``show_labels`` has no effect
        in interactive mode; a warning is printed if both are requested
        together.

    Returns:
        A matplotlib :class:`~nilearn.plotting.displays.OrthoProjector` (or
        similar) display object for static plots, or an
        :class:`~nilearn.plotting.html_connectome.ConnectomeView` for
        interactive plots. Note: per nilearn's behavior, when
        ``output_file`` is given the static figure is saved and closed
        internally and this function returns ``None``.
    """
    from nilearn import plotting

    indices = read_roi_indices(roi_indices)
    _validate_indices(indices, atlas)

    coords = atlas.coords[indices - 1]
    labels = [atlas.label_for(int(i)) for i in indices]
    n = len(indices)

    # No edges are drawn for a pure ROI-highlight view; use a zero matrix.
    adjacency = np.zeros((n, n))

    if interactive:
        if show_labels:
            print(
                "Warning: show_labels has no effect for interactive plots "
                "(nilearn's view_connectome does not support node labels)."
            )
        return plotting.view_connectome(
            adjacency,
            coords,
            node_size=node_size,
            edge_threshold=None,
        )

    display = plotting.plot_connectome(
        adjacency,
        coords,
        node_color=node_color,
        node_size=node_size,
        edge_threshold="100%",  # hides all (zero) edges
        display_mode=display_mode,
        title=title,
        output_file=None,
    )

    if show_labels:
        _annotate_labels(display, coords, labels, label_fontsize)

    return _finalize_display(display, output_file, dpi)


def plot_salient_edges(
    edge_matrix: MatrixInput,
    atlas: Atlas,
    *,
    node_color: str = "black",
    node_size: float = 20,
    edge_cmap=None,
    edge_threshold: Optional[str] = None,
    title: Optional[str] = None,
    output_file: Optional[str] = None,
    interactive: bool = False,
    display_mode: str = "ortho",
    show_labels: bool = False,
    label_fontsize: float = 7,
    dpi: float = 300,
):
    """Visualize salient functional connections (edges) on a glass-brain.

    Args:
        edge_matrix: N x N binary (0/1) or weighted matrix, as a path to a
            text file or an ndarray (see
            :func:`brain_viewer.io.read_edge_matrix`). N must equal
            ``atlas.n_rois``.
        atlas: The :class:`~brain_viewer.atlases.Atlas` to use (AAL116 or CC200).
        node_color: Color for ROI node markers.
        node_size: Marker size for ROI nodes.
        edge_cmap: Optional matplotlib colormap for edges (passed through
            to :func:`nilearn.plotting.plot_connectome`).
        edge_threshold: Optional threshold string/number passed through to
            nilearn (e.g. "0%" to show all nonzero edges). Defaults to
            showing all nonzero edges.
        title: Optional plot title.
        output_file: If given, save the static plot to this path.
        interactive: If True, return an interactive HTML view instead of a
            static matplotlib figure. Note: region-name labels
            (``show_labels``) are only supported for static plots -- see
            "Label support" below.
        display_mode: Glass-brain display mode for static plots.
        show_labels: If True, annotate every plotted ROI with its atlas
            region name (static plots only).
        label_fontsize: Font size for ROI name annotations.
        dpi: Resolution (dots per inch) used when saving the static plot.
            Defaults to 300, suitable for direct use in print/publication
            figures. Ignored when ``interactive=True`` or ``output_file``
            is not given.

    Node filtering:
        Only ROIs that participate in at least one salient (nonzero) edge
        are drawn as nodes; all other atlas regions are omitted from the
        plot entirely (both static and interactive modes).

    Label support:
        nilearn's ``view_connectome`` (used for ``interactive=True``) has no
        API for per-node hover/text labels, so ``show_labels`` has no effect
        in interactive mode; a warning is printed if both are requested
        together.

    Returns:
        A matplotlib display object for static plots, or a
        :class:`~nilearn.plotting.html_connectome.ConnectomeView` for
        interactive plots. Note: per nilearn's behavior, when
        ``output_file`` is given the static figure is saved and closed
        internally and this function returns ``None``.
    """
    from nilearn import plotting

    matrix = read_edge_matrix(edge_matrix)
    if matrix.shape[0] != atlas.n_rois:
        raise ValueError(
            f"Edge matrix shape {matrix.shape} does not match atlas "
            f"'{atlas.name}' with {atlas.n_rois} ROIs."
        )

    if edge_threshold is None:
        edge_threshold = "0%"  # show all nonzero edges

    # Only show nodes that participate in at least one salient (nonzero)
    # edge; drop all other ROIs from both the matrix and coordinates so
    # nilearn doesn't render every atlas region as a node.
    active_mask = np.any(matrix != 0, axis=1) | np.any(matrix != 0, axis=0)
    active_indices = np.nonzero(active_mask)[0]
    active_matrix = matrix[np.ix_(active_indices, active_indices)]
    active_coords = atlas.coords[active_indices]
    active_labels = [atlas.labels[i] for i in active_indices]

    if interactive:
        if show_labels:
            print(
                "Warning: show_labels has no effect for interactive plots "
                "(nilearn's view_connectome does not support node labels)."
            )
        return plotting.view_connectome(
            active_matrix,
            active_coords,
            edge_threshold=edge_threshold,
            node_size=node_size,
        )

    display = plotting.plot_connectome(
        active_matrix,
        active_coords,
        node_color=node_color,
        node_size=node_size,
        edge_cmap=edge_cmap,
        edge_threshold=edge_threshold,
        display_mode=display_mode,
        title=title,
        output_file=None,
    )

    if show_labels:
        _annotate_labels(display, active_coords, active_labels, label_fontsize)

    return _finalize_display(display, output_file, dpi)


def _annotate_labels(
    display, coords: np.ndarray, labels: Sequence[str], fontsize: float
) -> None:
    """Add ROI name text annotations next to each node on a glass-brain plot.

    Projects each 3-D MNI coordinate into the 2-D data space of every
    glass-brain subplot (one per cut direction, e.g. x/y/z for
    ``display_mode="ortho"``) using the same projection nilearn itself uses
    to place node markers, then draws a small text label at that position.
    """
    from nilearn.plotting.displays._axes import coords_3d_to_2d

    coords = np.asarray(coords)
    for display_ax in display.axes.values():
        coords_2d, _ = coords_3d_to_2d(
            coords, display_ax.direction, return_direction=True
        )
        for (x, y), label in zip(coords_2d, labels):
            display_ax.ax.annotate(
                label,
                (x, y),
                fontsize=fontsize,
                xytext=(2, 2),
                textcoords="offset points",
            )


def _finalize_display(display, output_file: Optional[str], dpi: float = 300):
    """Save (if requested) and appropriately return/close a plot_connectome
    display object, mirroring nilearn's own output_file handling (save +
    close, return None) since we defer saving until after label annotation.
    """
    if output_file is not None:
        display.savefig(output_file, dpi=dpi)
        display.close()
        return None
    return display


def _validate_indices(indices: np.ndarray, atlas: Atlas) -> None:
    out_of_range = indices[(indices < 1) | (indices > atlas.n_rois)]
    if out_of_range.size > 0:
        raise ValueError(
            f"ROI indices {out_of_range.tolist()} are out of range for atlas "
            f"'{atlas.name}' (valid range: 1-{atlas.n_rois})."
        )
