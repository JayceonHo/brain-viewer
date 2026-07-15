"""Atlas abstraction for brain parcellations used by brain_viewer.

Two atlases are supported:

* ``AAL116`` -- the Automated Anatomical Labeling atlas (Tzourio-Mazoyer
  et al., 2002), a structural/anatomical deterministic parcellation with
  116 regions (90 cerebral + 26 cerebellar). Fetched via
  :func:`nilearn.datasets.fetch_atlas_aal`. Nilearn's raw AAL volume uses
  non-consecutive integer label codes (e.g. 2001, 5021, ...); this module
  remaps them to the conventional sequential 1-116 index ordering used in
  most functional-connectivity literature and toolboxes (e.g. DPABI/REST).

* ``CC200`` -- the Craddock 200 functional atlas (Craddock et al., 2012),
  generated via spatially-constrained spectral clustering of resting-state
  fMRI into 200 regions. Not bundled with nilearn; the labeled NIfTI volume
  is downloaded from the ABIDE Preprocessed Connectomes Project's public S3
  bucket. ROI centroid coordinates (MNI space) are computed directly from
  the volume using the center-of-mass of each label, transformed through
  the image affine. Since CC200 regions are functionally- (not
  anatomically-) defined, they have no official names; each region is
  labeled with the AAL116 anatomical region containing (or nearest to) its
  centroid, e.g. ``"CC200_ROI_42_Precentral_R"``.

Both atlases expose the same interface via the :class:`Atlas` dataclass:
``labels`` (region names, 1-indexed to match ``coords``) and ``coords``
(N x 3 array of MNI (x, y, z) coordinates), so downstream visualization
code (see ``viz.py``) can treat them interchangeably.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Optional

import numpy as np

CC200_URL = (
    "https://fcp-indi.s3.amazonaws.com/data/Projects/"
    "ABIDE_Initiative/Resources/cc200_roi_atlas.nii.gz"
)

DEFAULT_CACHE_DIR = Path(
    os.environ.get("BRAIN_VIEWER_CACHE", Path.cwd() / ".brain_viewer_cache")
)

# Pre-computed labels + MNI centroid coordinates are shipped with the
# package (see src/brain_viewer/data/) so that neither atlas requires a
# network download in the common case. These are the same derived
# coordinates that _load_aal116/_load_cc200 would otherwise compute from a
# freshly-downloaded atlas volume and write into the on-disk cache.
_BUNDLED_DATA_PACKAGE = "brain_viewer.data"

_SUPPORTED_ATLASES = ("aal116", "cc200")


@dataclass
class Atlas:
    """A brain atlas: region labels + MNI centroid coordinates.

    Attributes:
        name: Short atlas identifier, e.g. "aal116" or "cc200".
        labels: List of region names, ordered so that ``labels[i]``
            corresponds to the region with 1-based index ``i + 1``.
        coords: (n_rois, 3) array of MNI (x, y, z) centroid coordinates,
            row ``i`` corresponding to 1-based ROI index ``i + 1``.
        n_rois: Number of regions in the atlas.
    """

    name: str
    labels: list[str]
    coords: np.ndarray
    n_rois: int = field(init=False)

    def __post_init__(self) -> None:
        if self.coords.shape[0] != len(self.labels):
            raise ValueError(
                f"Atlas '{self.name}': got {len(self.labels)} labels but "
                f"{self.coords.shape[0]} coordinate rows; they must match."
            )
        self.n_rois = len(self.labels)

    def label_for(self, roi_index: int) -> str:
        """Return the region name for a 1-based ROI index."""
        self._check_index(roi_index)
        return self.labels[roi_index - 1]

    def coord_for(self, roi_index: int) -> np.ndarray:
        """Return the MNI coordinate for a 1-based ROI index."""
        self._check_index(roi_index)
        return self.coords[roi_index - 1]

    def _check_index(self, roi_index: int) -> None:
        if not (1 <= roi_index <= self.n_rois):
            raise IndexError(
                f"ROI index {roi_index} out of range for atlas '{self.name}' "
                f"with {self.n_rois} regions (valid range: 1-{self.n_rois})."
            )


def get_atlas(name: str, cache_dir: Optional[Path] = None) -> Atlas:
    """Load an :class:`Atlas` by name, downloading/caching data as needed.

    Args:
        name: One of "aal116" or "cc200" (case-insensitive).
        cache_dir: Directory used to cache downloaded atlas data and
            derived coordinates. Defaults to ``./.brain_viewer_cache`` in
            the current working directory (overridable via the
            ``BRAIN_VIEWER_CACHE`` env var).

    Returns:
        The requested :class:`Atlas` instance.

    Raises:
        ValueError: If ``name`` is not a supported atlas.
    """
    key = name.strip().lower()
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR

    if key == "aal116":
        return _load_aal116(cache_dir)
    if key == "cc200":
        return _load_cc200(cache_dir)
    raise ValueError(
        f"Unknown atlas '{name}'. Supported atlases: {_SUPPORTED_ATLASES}"
    )


def _load_bundled(atlas_name: str) -> Optional[Atlas]:
    """Load an atlas from the pre-computed data shipped with the package,
    if present. Returns ``None`` if no bundled file exists for this atlas
    (e.g. in an editable/source checkout that predates bundling).
    """
    filename = f"{atlas_name}_coords.npz"
    try:
        bundled = resources.files(_BUNDLED_DATA_PACKAGE).joinpath(filename)
        if not bundled.is_file():
            return None
        with resources.as_file(bundled) as path:
            data = np.load(path, allow_pickle=True)
            return Atlas(
                name=atlas_name,
                labels=list(data["labels"]),
                coords=data["coords"],
            )
    except (ModuleNotFoundError, FileNotFoundError):
        return None


# ---------------------------------------------------------------------------
# AAL116
# ---------------------------------------------------------------------------

def _load_aal116(cache_dir: Path) -> Atlas:
    """Build the AAL116 atlas with sequential 1-116 indexing.

    Nilearn's ``fetch_atlas_aal`` returns a labeled volume whose voxel
    values are non-consecutive AAL codes (e.g. 2001, 2002, ..., 9170), plus
    parallel ``labels``/``indices`` lists mapping code -> region name. We
    sort regions by their AAL code to obtain a stable, deterministic
    ordering and assign sequential indices 1..116 to match the conventional
    AAL116 numbering used in most FC toolboxes/papers.
    """
    bundled = _load_bundled("aal116")
    if bundled is not None:
        return bundled

    cache_file = cache_dir / "aal116_coords.npz"
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=True)
        return Atlas(
            name="aal116",
            labels=list(data["labels"]),
            coords=data["coords"],
        )

    import nibabel as nib
    from nilearn import datasets
    from scipy import ndimage

    aal = datasets.fetch_atlas_aal(version="SPM12", data_dir=str(cache_dir / "nilearn_data"))

    # aal.indices are strings of the raw AAL codes; aal.labels are names.
    # Sort by integer code to get a stable, reproducible 1..116 ordering.
    codes = [int(idx) for idx in aal.indices]
    order = np.argsort(codes)
    sorted_codes = [codes[i] for i in order]
    sorted_labels = [aal.labels[i] for i in order]

    img = nib.load(aal.maps)
    data_arr = np.asarray(img.dataobj)
    affine = img.affine

    coords = np.zeros((len(sorted_codes), 3), dtype=float)
    for i, code in enumerate(sorted_codes):
        mask = data_arr == code
        if not mask.any():
            raise RuntimeError(
                f"AAL116 label code {code} ('{sorted_labels[i]}') not found "
                "in fetched atlas volume; the nilearn AAL dataset format may "
                "have changed."
            )
        com_voxel = ndimage.center_of_mass(mask)
        coords[i] = nib.affines.apply_affine(affine, com_voxel)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, labels=np.array(sorted_labels, dtype=object), coords=coords)

    return Atlas(name="aal116", labels=sorted_labels, coords=coords)


# ---------------------------------------------------------------------------
# CC200
# ---------------------------------------------------------------------------

def _load_cc200(cache_dir: Path) -> Atlas:
    """Build the CC200 atlas by downloading the parcellation volume and
    computing region centroids in MNI space.

    CC200 regions are functionally- (not anatomically-) defined, so they
    have no official semantic names. To give each region a human-readable
    label, we look up which AAL116 anatomical region contains (or is
    nearest to) each CC200 centroid, and label it e.g.
    ``"CC200_ROI_42_Precentral_R"``. This is the standard convention used
    to give data-driven functional atlases interpretable anatomical labels.
    """
    bundled = _load_bundled("cc200")
    if bundled is not None:
        return bundled

    cache_file = cache_dir / "cc200_coords.npz"
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=True)
        return Atlas(
            name="cc200",
            labels=list(data["labels"]),
            coords=data["coords"],
        )

    import nibabel as nib
    from scipy import ndimage

    nifti_path = _download_cc200_nifti(cache_dir)

    img = nib.load(str(nifti_path))
    data_arr = np.asarray(img.dataobj)
    affine = img.affine

    region_ids = sorted(int(v) for v in np.unique(data_arr) if v != 0)
    if len(region_ids) == 0:
        raise RuntimeError("CC200 atlas volume contains no non-zero labels.")

    coords = np.zeros((len(region_ids), 3), dtype=float)
    for i, region_id in enumerate(region_ids):
        mask = data_arr == region_id
        com_voxel = ndimage.center_of_mass(mask)
        coords[i] = nib.affines.apply_affine(affine, com_voxel)

    anatomical_names = _anatomical_names_for_coords(coords, cache_dir)
    labels = [
        f"CC200_ROI_{region_id}_{anatomical_names[i]}"
        for i, region_id in enumerate(region_ids)
    ]

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, labels=np.array(labels, dtype=object), coords=coords)

    return Atlas(name="cc200", labels=labels, coords=coords)


def _anatomical_names_for_coords(coords: np.ndarray, cache_dir: Path) -> list[str]:
    """Label each MNI coordinate with the name of the AAL116 region that
    contains it (or, if the point falls outside every AAL region -- e.g. in
    white matter, CSF, or outside the brain mask -- the nearest AAL region
    by centroid distance, suffixed ``"(nearest)"``).
    """
    import nibabel as nib
    from nilearn import datasets

    aal = datasets.fetch_atlas_aal(
        version="SPM12", data_dir=str(cache_dir / "nilearn_data")
    )
    code_to_label = dict(zip((int(idx) for idx in aal.indices), aal.labels))

    img = nib.load(aal.maps)
    data_arr = np.asarray(img.dataobj)
    inv_affine = np.linalg.inv(img.affine)

    aal_atlas = _load_aal116(cache_dir)

    names = []
    for coord in coords:
        voxel = nib.affines.apply_affine(inv_affine, coord)
        voxel_idx = tuple(int(round(v)) for v in voxel)
        code = 0
        if all(0 <= voxel_idx[d] < data_arr.shape[d] for d in range(3)):
            code = int(data_arr[voxel_idx])

        if code != 0 and code in code_to_label:
            names.append(code_to_label[code])
        else:
            # Fall back to the nearest AAL region centroid.
            dists = np.linalg.norm(aal_atlas.coords - coord, axis=1)
            nearest_label = aal_atlas.labels[int(np.argmin(dists))]
            names.append(f"{nearest_label}(nearest)")

    return names


def _download_cc200_nifti(cache_dir: Path) -> Path:
    """Download the CC200 parcellation NIfTI file, caching it locally."""
    dest = cache_dir / "cc200_roi_atlas.nii.gz"
    if dest.exists():
        return dest

    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(CC200_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(tmp_dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
        tmp_dest.rename(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise RuntimeError(
            f"Failed to download CC200 atlas from {CC200_URL}. "
            "Check network connectivity, or place a pre-downloaded "
            f"'cc200_roi_atlas.nii.gz' file at {dest}."
        ) from None

    return dest
