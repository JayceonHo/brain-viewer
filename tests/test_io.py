"""Tests for brain_viewer.io — no network access required."""

from pathlib import Path

import numpy as np
import pytest

from brain_viewer.io import (
    read_community_file,
    read_edge_matrix,
    read_node_file,
    read_roi_indices,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestReadRoiIndices:
    def test_from_list(self):
        result = read_roi_indices([3, 1, 2, 1])
        np.testing.assert_array_equal(result, [1, 2, 3])

    def test_from_inline_string_comma(self):
        result = read_roi_indices("5, 3, 9")
        np.testing.assert_array_equal(result, [3, 5, 9])

    def test_from_inline_string_whitespace(self):
        result = read_roi_indices("5 3 9")
        np.testing.assert_array_equal(result, [3, 5, 9])

    def test_from_txt_file(self, tmp_path):
        f = tmp_path / "rois.txt"
        f.write_text("1\n5\n10, 12\n3")
        result = read_roi_indices(f)
        np.testing.assert_array_equal(result, [1, 3, 5, 10, 12])

    def test_from_path_object(self, tmp_path):
        f = tmp_path / "rois.txt"
        f.write_text("2 4 6")
        result = read_roi_indices(f)
        np.testing.assert_array_equal(result, [2, 4, 6])

    def test_duplicates_removed(self):
        result = read_roi_indices([1, 1, 1, 2])
        np.testing.assert_array_equal(result, [1, 2])

    def test_sorted_output(self):
        result = read_roi_indices([99, 1, 50])
        np.testing.assert_array_equal(result, [1, 50, 99])

    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            read_roi_indices([])

    def test_non_positive_raises(self):
        with pytest.raises(ValueError):
            read_roi_indices([0, 1, 2])

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            read_roi_indices([-1, 2, 3])

    def test_non_integer_string_raises(self):
        with pytest.raises(ValueError):
            read_roi_indices("1, foo, 3")

    def test_missing_file_raises(self):
        with pytest.raises((ValueError, OSError)):
            read_roi_indices("this_file_does_not_exist_12345.txt")

    def test_empty_file_raises(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("   \n  \n")
        with pytest.raises(ValueError):
            read_roi_indices(f)


class TestReadEdgeMatrix:
    def test_from_ndarray(self):
        arr = np.array([[0, 1], [1, 0]])
        result = read_edge_matrix(arr)
        np.testing.assert_array_equal(result, arr.astype(float))

    def test_from_txt_file_whitespace(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("0 1 0\n1 0 1\n0 1 0\n")
        result = read_edge_matrix(f)
        expected = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        np.testing.assert_array_equal(result, expected)

    def test_from_txt_file_commas(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("0,1,0\n1,0,1\n0,1,0\n")
        result = read_edge_matrix(f)
        expected = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        np.testing.assert_array_equal(result, expected)

    def test_weighted_matrix(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("0.0 0.5\n0.5 0.0\n")
        result = read_edge_matrix(f)
        expected = np.array([[0.0, 0.5], [0.5, 0.0]])
        np.testing.assert_array_equal(result, expected)

    def test_skips_blank_lines(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("0 1\n\n1 0\n\n")
        result = read_edge_matrix(f)
        expected = np.array([[0, 1], [1, 0]], dtype=float)
        np.testing.assert_array_equal(result, expected)

    def test_non_square_raises(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("0 1 0\n1 0 1\n")
        with pytest.raises(ValueError):
            read_edge_matrix(f)

    def test_non_square_ndarray_raises(self):
        arr = np.zeros((3, 4))
        with pytest.raises(ValueError):
            read_edge_matrix(arr)

    def test_inconsistent_row_lengths_raises(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("0 1 0\n1 0\n0 1 0\n")
        with pytest.raises(ValueError):
            read_edge_matrix(f)

    def test_missing_file_raises(self):
        with pytest.raises(ValueError):
            read_edge_matrix("this_file_does_not_exist_12345.txt")

    def test_non_numeric_raises(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("0 foo\nbar 0\n")
        with pytest.raises(ValueError):
            read_edge_matrix(f)

    def test_empty_file_raises(self, tmp_path):
        f = tmp_path / "matrix.txt"
        f.write_text("")
        with pytest.raises(ValueError):
            read_edge_matrix(f)


class TestReadNodeFile:
    def test_basic_parsing(self, tmp_path):
        f = tmp_path / "test.node"
        f.write_text(
            "-39.7\t-85.3\t0.2\t1\t1\tMOG.L.1\n"
            "-49.7\t-60.6\t22.2\t7\t1\tMTG.L.1\n"
            "13.1\t-64.7\t23.5\t1\t1\tPCUN.R.1\n"
        )
        info = read_node_file(f)
        assert info.n_rois == 3
        assert info.coords.shape == (3, 3)
        np.testing.assert_array_equal(info.network_ids, [1, 7, 1])
        assert info.labels == ["MOG.L.1", "MTG.L.1", "PCUN.R.1"]
        np.testing.assert_allclose(info.coords[0], [-39.7, -85.3, 0.2])

    def test_skips_blank_lines(self, tmp_path):
        f = tmp_path / "test.node"
        f.write_text("1 2 3 0 1 A\n\n4 5 6 1 1 B\n\n")
        info = read_node_file(f)
        assert info.n_rois == 2
        assert info.labels == ["A", "B"]

    def test_real_cc200_node_file(self):
        info = read_node_file(REPO_ROOT / "cc200_.node")
        assert info.n_rois == 200
        assert info.coords.shape == (200, 3)
        assert len(set(info.network_ids.tolist())) == 8
        assert len(set(info.labels)) == 200

    def test_missing_file_raises(self):
        with pytest.raises(ValueError):
            read_node_file("this_node_file_does_not_exist_12345.node")

    def test_empty_file_raises(self, tmp_path):
        f = tmp_path / "empty.node"
        f.write_text("")
        with pytest.raises(ValueError):
            read_node_file(f)

    def test_too_few_columns_raises(self, tmp_path):
        f = tmp_path / "test.node"
        f.write_text("1 2 3 0 1\n")  # missing label column
        with pytest.raises(ValueError):
            read_node_file(f)

    def test_non_numeric_coord_raises(self, tmp_path):
        f = tmp_path / "test.node"
        f.write_text("foo 2 3 0 1 A\n")
        with pytest.raises(ValueError):
            read_node_file(f)


class TestReadCommunityFile:
    def test_basic_parsing(self, tmp_path):
        f = tmp_path / "community.txt"
        f.write_text(
            "0\tCB&SC\tCerebellar & Subcortical\n"
            "1\tVN\tVisual Network\n"
        )
        result = read_community_file(f)
        assert set(result.keys()) == {0, 1}
        assert result[0].abbr == "CB&SC"
        assert result[0].full_name == "Cerebellar & Subcortical"
        assert result[1].abbr == "VN"
        assert result[1].full_name == "Visual Network"

    def test_real_community_file(self):
        result = read_community_file(REPO_ROOT / "community.txt")
        assert len(result) == 8
        assert result[7].abbr == "DMN"
        assert result[7].full_name == "Default Mode Network"

    def test_missing_file_raises(self):
        with pytest.raises(ValueError):
            read_community_file("this_community_file_does_not_exist_12345.txt")

    def test_empty_file_raises(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("")
        with pytest.raises(ValueError):
            read_community_file(f)

    def test_too_few_fields_raises(self, tmp_path):
        f = tmp_path / "community.txt"
        f.write_text("0 CB&SC\n")
        with pytest.raises(ValueError):
            read_community_file(f)

    def test_non_integer_id_raises(self, tmp_path):
        f = tmp_path / "community.txt"
        f.write_text("foo CB&SC Cerebellar\n")
        with pytest.raises(ValueError):
            read_community_file(f)
