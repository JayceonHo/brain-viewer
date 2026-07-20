"""Tests for brain_viewer.chord using synthetic node/edge data (no network
access required)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from brain_viewer.chord import (
    DEFAULT_NETWORK_COLORS,
    _compute_layout,
    _select_edges,
    plot_chord,
)
from brain_viewer.io import CommunityName, NodeCommunityInfo


@pytest.fixture
def synthetic_node_info() -> NodeCommunityInfo:
    """8 nodes, one per network id 0-7, with arbitrary coordinates."""
    coords = np.array([[float(i), float(i) * 2, float(i) * 3] for i in range(8)])
    network_ids = np.arange(8)
    labels = [f"NODE.{i}" for i in range(8)]
    return NodeCommunityInfo(coords=coords, network_ids=network_ids, labels=labels)


@pytest.fixture
def synthetic_community_names():
    return {i: CommunityName(abbr=f"NET{i}", full_name=f"Network {i}") for i in range(8)}


class TestComputeLayout:
    def test_all_networks_present(self, synthetic_node_info):
        order, node_angles, arc_bounds = _compute_layout(synthetic_node_info.network_ids)
        assert sorted(arc_bounds.keys()) == list(range(8))
        assert len(order) == 8
        assert len(node_angles) == 8

    def test_arc_bounds_ordered_min_max(self, synthetic_node_info):
        _, _, arc_bounds = _compute_layout(synthetic_node_info.network_ids)
        for net_id, (min_angle, max_angle) in arc_bounds.items():
            assert min_angle < max_angle

    def test_arc_bounds_do_not_overlap(self, synthetic_node_info):
        _, _, arc_bounds = _compute_layout(synthetic_node_info.network_ids)
        bounds = sorted(arc_bounds.values())
        for (min1, max1), (min2, max2) in zip(bounds, bounds[1:]):
            assert max1 <= min2

    def test_grouped_network_order_preserved(self):
        # network ids in original row order: 0, 1, 0, 1 -> grouped as
        # [node0, node2] (network 0) then [node1, node3] (network 1),
        # i.e. filter+concatenate per network, no re-sorting within group.
        network_ids = np.array([0, 1, 0, 1])
        order, _, _ = _compute_layout(network_ids)
        assert order == [0, 2, 1, 3]

    def test_single_network(self):
        network_ids = np.array([3, 3, 3])
        order, node_angles, arc_bounds = _compute_layout(network_ids)
        assert order == [0, 1, 2]
        assert list(arc_bounds.keys()) == [3]


class TestSelectEdges:
    def test_all_nonzero_edges_by_default(self):
        matrix = np.zeros((4, 4))
        matrix[0, 1] = matrix[1, 0] = 1
        matrix[2, 3] = matrix[3, 2] = 0.5
        edges = _select_edges(matrix, top_edges=None)
        assert set((i, j) for i, j, _ in edges) == {(0, 1), (2, 3)}

    def test_top_edges_ranks_by_abs_weight(self):
        matrix = np.zeros((6, 6))
        matrix[0, 1] = matrix[1, 0] = 0.9
        matrix[2, 3] = matrix[3, 2] = 0.1
        matrix[4, 5] = matrix[5, 4] = 0.5
        edges = _select_edges(matrix, top_edges=2)
        assert set((i, j) for i, j, _ in edges) == {(0, 1), (4, 5)}

    def test_top_edges_larger_than_available_returns_all(self):
        matrix = np.zeros((4, 4))
        matrix[0, 1] = matrix[1, 0] = 1
        edges = _select_edges(matrix, top_edges=100)
        assert len(edges) == 1

    def test_negative_weights_ranked_by_magnitude(self):
        matrix = np.zeros((4, 4))
        matrix[0, 1] = matrix[1, 0] = -0.9
        matrix[2, 3] = matrix[3, 2] = 0.1
        edges = _select_edges(matrix, top_edges=1)
        assert (0, 1, -0.9) in edges

    def test_tie_break_by_index_order(self):
        matrix = np.zeros((4, 4))
        matrix[0, 1] = matrix[1, 0] = 1
        matrix[2, 3] = matrix[3, 2] = 1
        edges = _select_edges(matrix, top_edges=1)
        assert edges == [(0, 1, 1.0)]

    def test_no_edges(self):
        matrix = np.zeros((3, 3))
        edges = _select_edges(matrix, top_edges=None)
        assert edges == []


class TestPlotChord:
    def test_returns_figure_without_output_file(self, synthetic_node_info):
        n = synthetic_node_info.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        fig = plot_chord(matrix, synthetic_node_info)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_saves_and_returns_none_with_output_file(self, synthetic_node_info, tmp_path):
        n = synthetic_node_info.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        out = tmp_path / "chord.png"
        result = plot_chord(matrix, synthetic_node_info, output_file=str(out))
        assert result is None
        assert out.exists()
        assert out.stat().st_size > 0

    def test_from_node_file_path(self, synthetic_node_info, tmp_path):
        node_path = tmp_path / "test.node"
        lines = []
        for coord, net, label in zip(
            synthetic_node_info.coords, synthetic_node_info.network_ids, synthetic_node_info.labels
        ):
            lines.append(f"{coord[0]} {coord[1]} {coord[2]} {net} 1 {label}")
        node_path.write_text("\n".join(lines))

        n = synthetic_node_info.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        out = tmp_path / "chord.png"
        result = plot_chord(matrix, str(node_path), output_file=str(out))
        assert result is None
        assert out.exists()

    def test_mismatched_matrix_size_raises(self, synthetic_node_info):
        wrong_size_matrix = np.zeros((3, 3))
        with pytest.raises(ValueError):
            plot_chord(wrong_size_matrix, synthetic_node_info)

    def test_top_edges_option(self, synthetic_node_info, tmp_path):
        n = synthetic_node_info.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 0.9
        matrix[2, 3] = matrix[3, 2] = 0.1
        out = tmp_path / "chord.png"
        result = plot_chord(matrix, synthetic_node_info, top_edges=1, output_file=str(out))
        assert result is None
        assert out.exists()

    def test_with_community_file_dict(self, synthetic_node_info, synthetic_community_names, tmp_path):
        n = synthetic_node_info.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        out = tmp_path / "chord.png"
        result = plot_chord(
            matrix,
            synthetic_node_info,
            community_file=synthetic_community_names,
            output_file=str(out),
        )
        assert result is None
        assert out.exists()

    def test_with_real_cc200_data(self, tmp_path):
        from pathlib import Path

        from brain_viewer.io import read_node_file

        repo_root = Path(__file__).resolve().parent.parent
        info = read_node_file(repo_root / "cc200_.node")
        n = info.n_rois
        rng = np.random.default_rng(0)
        matrix = np.zeros((n, n))
        upper = np.triu_indices(n, k=1)
        chosen = rng.choice(len(upper[0]), size=20, replace=False)
        for idx in chosen:
            i, j = upper[0][idx], upper[1][idx]
            matrix[i, j] = matrix[j, i] = rng.uniform(0.1, 1.0)

        out = tmp_path / "chord.png"
        result = plot_chord(
            matrix,
            info,
            community_file=repo_root / "community.txt",
            top_edges=15,
            output_file=str(out),
        )
        assert result is None
        assert out.exists()
        assert out.stat().st_size > 0

    def test_no_edges_does_not_crash(self, synthetic_node_info, tmp_path):
        n = synthetic_node_info.n_rois
        matrix = np.zeros((n, n))
        out = tmp_path / "chord.png"
        result = plot_chord(matrix, synthetic_node_info, output_file=str(out))
        assert result is None
        assert out.exists()


class TestDefaultNetworkColors:
    def test_covers_ids_zero_through_seven(self):
        assert set(DEFAULT_NETWORK_COLORS.keys()) == set(range(8))
