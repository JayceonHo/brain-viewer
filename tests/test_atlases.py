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


class TestAnatomicalNamesForCoords:
    """Tests for the CC200-labeling helper using a small synthetic AAL
    volume + fetch_atlas_aal stand-in, so no network access is required."""

    def _make_fake_aal_dataset(self, tmp_path):
        import nibabel as nib

        # A tiny 3x3x3 volume with two labeled regions (codes 2001, 2002)
        # at opposite corners, identity-like affine mapping voxel (i, j, k)
        # -> MNI (i*10, j*10, k*10).
        data = np.zeros((3, 3, 3), dtype=np.int16)
        data[0, 0, 0] = 2001  # region A, centered at MNI (0, 0, 0)
        data[2, 2, 2] = 2002  # region B, centered at MNI (20, 20, 20)
        affine = np.diag([10.0, 10.0, 10.0, 1.0])
        img = nib.Nifti1Image(data, affine)
        maps_path = tmp_path / "fake_aal.nii.gz"
        nib.save(img, str(maps_path))

        class FakeAALDataset:
            maps = str(maps_path)
            indices = ["2001", "2002"]
            labels = ["Region_A", "Region_B"]

        return FakeAALDataset()

    def test_labels_coords_inside_regions(self, tmp_path, monkeypatch):
        from nilearn import datasets

        from brain_viewer import atlases

        fake_dataset = self._make_fake_aal_dataset(tmp_path)
        monkeypatch.setattr(datasets, "fetch_atlas_aal", lambda **kwargs: fake_dataset)
        # _load_aal116 also needs to resolve without hitting the network;
        # reuse the same fake dataset to build a matching Atlas.
        monkeypatch.setattr(
            atlases,
            "_load_aal116",
            lambda cache_dir: atlases.Atlas(
                name="aal116", labels=["Region_A", "Region_B"],
                coords=np.array([[0.0, 0.0, 0.0], [20.0, 20.0, 20.0]]),
            ),
        )

        coords = np.array([[0.0, 0.0, 0.0], [20.0, 20.0, 20.0]])
        names = atlases._anatomical_names_for_coords(coords, tmp_path)
        assert names == ["Region_A", "Region_B"]

    def test_falls_back_to_nearest_outside_all_regions(self, tmp_path, monkeypatch):
        from nilearn import datasets

        from brain_viewer import atlases

        fake_dataset = self._make_fake_aal_dataset(tmp_path)
        monkeypatch.setattr(datasets, "fetch_atlas_aal", lambda **kwargs: fake_dataset)
        monkeypatch.setattr(
            atlases,
            "_load_aal116",
            lambda cache_dir: atlases.Atlas(
                name="aal116", labels=["Region_A", "Region_B"],
                coords=np.array([[0.0, 0.0, 0.0], [20.0, 20.0, 20.0]]),
            ),
        )

        # A coordinate that maps to an unlabeled (code 0) voxel, closer to
        # Region_A's centroid than Region_B's.
        coords = np.array([[12.0, 0.0, 0.0]])
        names = atlases._anatomical_names_for_coords(coords, tmp_path)
        assert names == ["Region_A(nearest)"]
