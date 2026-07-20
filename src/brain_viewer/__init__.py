"""brain_viewer: visualize salient brain ROIs and functional connections.

Supports the AAL116 (anatomical) and CC200 (functional) brain atlases.
"""

from brain_viewer.atlases import Atlas, get_atlas
from brain_viewer.chord import plot_chord
from brain_viewer.io import read_roi_indices, read_edge_matrix, read_node_file, read_community_file
from brain_viewer.viz import plot_salient_rois, plot_salient_edges

__all__ = [
    "Atlas",
    "get_atlas",
    "read_roi_indices",
    "read_edge_matrix",
    "read_node_file",
    "read_community_file",
    "plot_salient_rois",
    "plot_salient_edges",
    "plot_chord",
]

__version__ = "0.1.0"
