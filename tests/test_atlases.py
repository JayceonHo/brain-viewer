"""Tests for the Atlas dataclass in brain_viewer.atlases (no network access)."""

import numpy as np
import pytest

from brain_viewer.atlases import Atlas, get_atlas


class TestAtlas:
    def test_construction(self, synthetic_atlas):
        assert synthetic_atlas.n_rois == 6
        assert len(synthetic_atlas.labels) == 6
        assert synthetic_atlas.coords.shape == (6, 3)

    def test_mismatched_labels_coords_raises(self):
        with pytest.raises(ValueError):
            Atlas(name="bad", labels=["a", "b"], coords=np.zeros((3, 3)))

    def test_label_for(self, synthetic_atlas):
        assert synthetic_atlas.label_for(1) == "Region_1"
        assert synthetic_atlas.label_for(6) == "Region_6"

    def test_coord_for(self, synthetic_atlas):
        np.testing.assert_array_equal(
            synthetic_atlas.coord_for(1), [-40.0, 20.0, 10.0]
        )

    def test_label_for_out_of_range_raises(self, synthetic_atlas):
        with pytest.raises(IndexError):
            synthetic_atlas.label_for(0)
        with pytest.raises(IndexError):
            synthetic_atlas.label_for(7)

    def test_coord_for_out_of_range_raises(self, synthetic_atlas):
        with pytest.raises(IndexError):
            synthetic_atlas.coord_for(100)


class TestGetAtlas:
    def test_unknown_atlas_raises(self):
        with pytest.raises(ValueError):
            get_atlas("not_a_real_atlas")
