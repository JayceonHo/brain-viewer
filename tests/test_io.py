"""Tests for brain_viewer.io — no network access required."""

import numpy as np
import pytest

from brain_viewer.io import read_edge_matrix, read_roi_indices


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
