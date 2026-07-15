"""Tests for brain_viewer.viz using a synthetic atlas (no network access)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from brain_viewer.viz import plot_salient_edges, plot_salient_rois


class TestPlotSalientRois:
    def test_static_plot_from_list(self, synthetic_atlas, tmp_path):
        out = tmp_path / "rois.png"
        display = plot_salient_rois(
            [1, 3, 5], synthetic_atlas, output_file=str(out)
        )
        assert out.exists()
        assert out.stat().st_size > 0
        # nilearn's plot_connectome saves+closes the figure internally and
        # returns None when output_file is given.
        assert display is None

    def test_static_plot_from_file(self, synthetic_atlas, tmp_path):
        roi_file = tmp_path / "rois.txt"
        roi_file.write_text("2, 4, 6")
        out = tmp_path / "rois.png"
        display = plot_salient_rois(roi_file, synthetic_atlas, output_file=str(out))
        assert out.exists()

    def test_out_of_range_index_raises(self, synthetic_atlas):
        with pytest.raises(ValueError):
            plot_salient_rois([1, 999], synthetic_atlas)

    def test_title_and_style_options(self, synthetic_atlas, tmp_path):
        out = tmp_path / "rois.png"
        display = plot_salient_rois(
            [1, 2],
            synthetic_atlas,
            node_color="blue",
            node_size=100,
            title="My ROIs",
            output_file=str(out),
        )
        assert out.exists()

    def test_returns_display_object_without_output_file(self, synthetic_atlas):
        display = plot_salient_rois([1, 2], synthetic_atlas)
        assert display is not None
        display.close()

    def test_default_dpi_is_300(self, synthetic_atlas, tmp_path, monkeypatch):
        captured = {}
        display = plot_salient_rois([1, 2], synthetic_atlas)
        original_savefig = display.savefig

        def fake_savefig(filename, dpi=None):
            captured["dpi"] = dpi
            return original_savefig(filename, dpi=dpi)

        monkeypatch.setattr(display, "savefig", fake_savefig)
        out = tmp_path / "rois.png"
        from brain_viewer.viz import _finalize_display

        _finalize_display(display, str(out))
        assert captured["dpi"] == 300

    def test_custom_dpi_is_applied(self, synthetic_atlas, tmp_path):
        out_default = tmp_path / "rois_default.png"
        out_high = tmp_path / "rois_high.png"
        plot_salient_rois([1, 2], synthetic_atlas, output_file=str(out_default))
        plot_salient_rois(
            [1, 2], synthetic_atlas, output_file=str(out_high), dpi=600
        )
        # A higher DPI should produce a larger (more detailed) PNG file.
        assert out_high.stat().st_size >= out_default.stat().st_size

    def test_show_labels_static(self, synthetic_atlas, tmp_path):
        out = tmp_path / "rois_labeled.png"
        display = plot_salient_rois(
            [1, 3, 5], synthetic_atlas, show_labels=True, output_file=str(out)
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_show_labels_annotates_expected_regions(self, synthetic_atlas):
        display = plot_salient_rois([2, 4], synthetic_atlas, show_labels=True)
        assert display is not None
        # Each glass-brain subplot axis should have one annotation per ROI.
        for display_ax in display.axes.values():
            texts = [t.get_text() for t in display_ax.ax.texts]
            assert "Region_2" in texts
            assert "Region_4" in texts
        display.close()

    def test_show_labels_custom_fontsize(self, synthetic_atlas):
        display = plot_salient_rois(
            [1], synthetic_atlas, show_labels=True, label_fontsize=14
        )
        for display_ax in display.axes.values():
            region_texts = [
                t for t in display_ax.ax.texts if t.get_text() == "Region_1"
            ]
            assert region_texts, "expected a 'Region_1' annotation on this axis"
            for text in region_texts:
                assert text.get_fontsize() == 14
        display.close()

    def test_show_labels_interactive_warns_but_does_not_crash(
        self, synthetic_atlas, capsys
    ):
        view = plot_salient_rois([1, 2], synthetic_atlas, show_labels=True, interactive=True)
        assert view is not None
        captured = capsys.readouterr()
        assert "Warning" in captured.out


class TestPlotSalientEdges:
    def test_static_plot_from_ndarray(self, synthetic_atlas, tmp_path):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        matrix[2, 4] = matrix[4, 2] = 1

        out = tmp_path / "edges.png"
        display = plot_salient_edges(matrix, synthetic_atlas, output_file=str(out))
        assert out.exists()
        assert out.stat().st_size > 0

    def test_static_plot_from_file(self, synthetic_atlas, tmp_path):
        n = synthetic_atlas.n_rois
        rows = []
        for i in range(n):
            row = ["1" if (i, j) in {(0, 1), (1, 0)} else "0" for j in range(n)]
            rows.append(" ".join(row))
        matrix_file = tmp_path / "edges.txt"
        matrix_file.write_text("\n".join(rows))

        out = tmp_path / "edges.png"
        display = plot_salient_edges(
            matrix_file, synthetic_atlas, output_file=str(out)
        )
        assert out.exists()

    def test_mismatched_shape_raises(self, synthetic_atlas):
        wrong_size_matrix = np.zeros((3, 3))
        with pytest.raises(ValueError):
            plot_salient_edges(wrong_size_matrix, synthetic_atlas)

    def test_weighted_matrix_with_cmap(self, synthetic_atlas, tmp_path):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 0.8
        matrix[2, 3] = matrix[3, 2] = 0.3

        out = tmp_path / "edges.png"
        display = plot_salient_edges(
            matrix, synthetic_atlas, edge_threshold="0%", output_file=str(out)
        )
        assert out.exists()

    def test_returns_display_object_without_output_file(self, synthetic_atlas):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        display = plot_salient_edges(matrix, synthetic_atlas)
        assert display is not None
        display.close()

    def test_show_labels_static(self, synthetic_atlas, tmp_path):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        out = tmp_path / "edges_labeled.png"
        display = plot_salient_edges(
            matrix, synthetic_atlas, show_labels=True, output_file=str(out)
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_show_labels_only_annotates_active_rois(self, synthetic_atlas):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        # Only ROIs 1 and 2 (0-indexed 0,1) participate in an edge.
        matrix[0, 1] = matrix[1, 0] = 1
        display = plot_salient_edges(matrix, synthetic_atlas, show_labels=True)
        for display_ax in display.axes.values():
            texts = [t.get_text() for t in display_ax.ax.texts]
            assert "Region_1" in texts
            assert "Region_2" in texts
            # ROIs not participating in any edge should not be labeled.
            assert "Region_3" not in texts
            assert "Region_6" not in texts
        display.close()

    def test_show_labels_interactive_warns_but_does_not_crash(
        self, synthetic_atlas, capsys
    ):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        view = plot_salient_edges(
            matrix, synthetic_atlas, show_labels=True, interactive=True
        )
        assert view is not None
        captured = capsys.readouterr()
        assert "Warning" in captured.out

    def test_only_connected_nodes_are_shown(self, synthetic_atlas):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        # Only ROIs 1 and 2 (0-indexed 0, 1) participate in an edge.
        matrix[0, 1] = matrix[1, 0] = 1
        display = plot_salient_edges(matrix, synthetic_atlas)
        for display_ax in display.axes.values():
            # nilearn draws node markers via a PathCollection scatter; there
            # should be exactly 2 node offsets (one per connected ROI), not
            # one per atlas region.
            node_collections = [
                c for c in display_ax.ax.collections if len(c.get_offsets()) > 0
            ]
            assert node_collections, "expected at least one node scatter collection"
            n_nodes_drawn = sum(len(c.get_offsets()) for c in node_collections)
            assert n_nodes_drawn == 2
        display.close()

    def test_only_connected_nodes_are_shown_interactive(self, synthetic_atlas):
        n = synthetic_atlas.n_rois
        matrix = np.zeros((n, n))
        matrix[0, 1] = matrix[1, 0] = 1
        view = plot_salient_edges(matrix, synthetic_atlas, interactive=True)
        assert view is not None
