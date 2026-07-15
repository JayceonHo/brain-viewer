"""Tests for brain_viewer.cli — atlas fetching is monkeypatched to avoid
any network access."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import brain_viewer.cli as cli_module


@pytest.fixture(autouse=True)
def patch_get_atlas(monkeypatch, synthetic_atlas):
    """Replace brain_viewer.cli.get_atlas so the CLI never hits the network."""

    def fake_get_atlas(name, cache_dir=None):
        return synthetic_atlas

    monkeypatch.setattr(cli_module, "get_atlas", fake_get_atlas)


class TestRoisCommand:
    def test_static_output(self, tmp_path):
        out = tmp_path / "rois.png"
        code = cli_module.main(
            ["rois", "--atlas", "aal116", "--input", "1,2,3", "--output", str(out)]
        )
        assert code == 0
        assert out.exists()

    def test_from_file_input(self, tmp_path):
        roi_file = tmp_path / "rois.txt"
        roi_file.write_text("1 2 3")
        out = tmp_path / "rois.png"
        code = cli_module.main(
            ["rois", "--atlas", "cc200", "--input", str(roi_file), "--output", str(out)]
        )
        assert code == 0
        assert out.exists()

    def test_invalid_index_returns_error_code(self, capsys):
        code = cli_module.main(
            ["rois", "--atlas", "aal116", "--input", "1,999"]
        )
        assert code == 1
        captured = capsys.readouterr()
        assert "Error" in captured.err

    def test_show_labels_flag(self, tmp_path):
        out = tmp_path / "rois_labeled.png"
        code = cli_module.main(
            [
                "rois",
                "--atlas",
                "aal116",
                "--input",
                "1,2",
                "--output",
                str(out),
                "--show-labels",
                "--label-fontsize",
                "10",
            ]
        )
        assert code == 0
        assert out.exists()

    def test_dpi_flag(self, tmp_path):
        out = tmp_path / "rois_hires.png"
        code = cli_module.main(
            [
                "rois",
                "--atlas",
                "aal116",
                "--input",
                "1,2",
                "--output",
                str(out),
                "--dpi",
                "600",
            ]
        )
        assert code == 0
        assert out.exists()


class TestEdgesCommand:
    def test_static_output(self, tmp_path, synthetic_atlas):
        n = synthetic_atlas.n_rois
        matrix_file = tmp_path / "edges.txt"
        rows = []
        for i in range(n):
            row = ["1" if (i, j) in {(0, 1), (1, 0)} else "0" for j in range(n)]
            rows.append(" ".join(row))
        matrix_file.write_text("\n".join(rows))

        out = tmp_path / "edges.png"
        code = cli_module.main(
            [
                "edges",
                "--atlas",
                "aal116",
                "--input",
                str(matrix_file),
                "--output",
                str(out),
            ]
        )
        assert code == 0
        assert out.exists()

    def test_shape_mismatch_returns_error_code(self, tmp_path, capsys):
        matrix_file = tmp_path / "edges.txt"
        matrix_file.write_text("0 1\n1 0\n")
        code = cli_module.main(
            ["edges", "--atlas", "aal116", "--input", str(matrix_file)]
        )
        assert code == 1
        captured = capsys.readouterr()
        assert "Error" in captured.err

    def test_missing_input_file_returns_error_code(self, capsys):
        code = cli_module.main(
            ["edges", "--atlas", "aal116", "--input", "does_not_exist.txt"]
        )
        assert code == 1
        captured = capsys.readouterr()
        assert "Error" in captured.err

    def test_show_labels_flag(self, tmp_path, synthetic_atlas):
        n = synthetic_atlas.n_rois
        matrix_file = tmp_path / "edges.txt"
        rows = []
        for i in range(n):
            row = ["1" if (i, j) in {(0, 1), (1, 0)} else "0" for j in range(n)]
            rows.append(" ".join(row))
        matrix_file.write_text("\n".join(rows))

        out = tmp_path / "edges_labeled.png"
        code = cli_module.main(
            [
                "edges",
                "--atlas",
                "aal116",
                "--input",
                str(matrix_file),
                "--output",
                str(out),
                "--show-labels",
            ]
        )
        assert code == 0
        assert out.exists()

    def test_dpi_flag(self, tmp_path, synthetic_atlas):
        n = synthetic_atlas.n_rois
        matrix_file = tmp_path / "edges.txt"
        rows = []
        for i in range(n):
            row = ["1" if (i, j) in {(0, 1), (1, 0)} else "0" for j in range(n)]
            rows.append(" ".join(row))
        matrix_file.write_text("\n".join(rows))

        out = tmp_path / "edges_hires.png"
        code = cli_module.main(
            [
                "edges",
                "--atlas",
                "aal116",
                "--input",
                str(matrix_file),
                "--output",
                str(out),
                "--dpi",
                "600",
            ]
        )
        assert code == 0
        assert out.exists()


class TestParserBasics:
    def test_missing_command_exits_nonzero(self):
        with pytest.raises(SystemExit):
            cli_module.main([])

    def test_invalid_atlas_choice_exits_nonzero(self):
        with pytest.raises(SystemExit):
            cli_module.main(["rois", "--atlas", "bogus", "--input", "1,2"])
