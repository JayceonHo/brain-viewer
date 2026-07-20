"""Generate aal116_.node: a copy of aal116.node with column 4 (community/
network label) replaced by the same Yeo-7 + CB&SC (8-network) labeling
paradigm used in cc200_.node / cc200.node, instead of the inconsistent
6-group scheme aal116.node currently uses (verified, in conversation, to
mix Somatomotor cortex into a Default-Mode-like group, merge Ventral
Attention with Somatomotor, and pool cortical Limbic regions with
subcortical nuclei that Yeo's cortical-surface parcellation doesn't cover
at all).

Method:
  1. Subcortical + cerebellar AAL116 regions (Cerebellum, Vermis, Caudate,
     Putamen, Pallidum, Thalamus, Hippocampus, ParaHippocampal, Amygdala)
     are assigned directly to network 0 ("CB&SC"), since Yeo's 7-network
     atlas is a cortical-surface-only parcellation and does not model these
     structures at all -- matching the same CB&SC catch-all category used
     in cc200.node/cc200_.node.
  2. All other (cortical) AAL116 regions are classified by majority vote
     of the real Yeo 2011 7-network volume (nilearn's
     fetch_atlas_yeo_2011, "thick_7") within a small neighborhood
     (+/- 4mm) around each region's centroid, excluding background voxels
     where possible. This uses the actual published Yeo network boundaries
     rather than a cruder nearest-single-point classification.

Columns 1-3 (x, y, z) and 6 (AAL abbreviation label) are copied verbatim
from aal116.node; column 5 (size) is also copied verbatim. Only column 4
is replaced, using network IDs 0-7 in the same order/meaning as
cc200.node's column 4 (0=CB&SC, 1=VN, 2=SMN, 3=DAN, 4=VAN, 5=LN, 6=FPN,
7=DMN).

NOTE: a couple of AAL regions straddle a genuine Yeo network boundary at
their centroid (e.g. Precentral_L lands just inside the DAN side of the
SMN/DAN boundary, while Precentral_R lands on the SMN side) -- this
reflects the real spatial relationship between AAL's region centroids and
Yeo's published network boundaries, not a computation error (verified by
inspecting the local voxel neighborhood at multiple radii).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
NODE_FILE = ROOT / "aal116.node"
OUTPUT = ROOT / "aal116_.node"

NETWORK_NAMES = {
    0: "CB&SC",
    1: "VN",
    2: "SMN",
    3: "DAN",
    4: "VAN",
    5: "LN",
    6: "FPN",
    7: "DMN",
}

# AAL116 name prefixes with no Yeo-7 cortical-surface equivalent; always
# assigned directly to CB&SC (network 0), matching cc200's convention.
SUBCORTICAL_CEREBELLAR_PREFIXES = (
    "Cerebelum",
    "Vermis",
    "Caudate",
    "Putamen",
    "Pallidum",
    "Thalamus",
    "Hippocampus",
    "ParaHippocampal",
    "Amygdala",
)


def is_subcortical_or_cerebellar(aal_full_name: str) -> bool:
    return any(aal_full_name.startswith(p) for p in SUBCORTICAL_CEREBELLAR_PREFIXES)


def majority_vote_network(coord: np.ndarray, yeo_data: np.ndarray, inv_affine: np.ndarray, radius_vox: int = 4) -> int:
    """Return the majority Yeo-7 network label (1-7) in a small voxel
    neighborhood around `coord`, or 0 if the neighborhood is entirely
    background (non-cortex).
    """
    import nibabel as nib

    voxel = nib.affines.apply_affine(inv_affine, coord)
    center = np.round(voxel).astype(int)
    lo = np.maximum(center - radius_vox, 0)
    hi = np.minimum(center + radius_vox + 1, yeo_data.shape)
    block = yeo_data[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    vals, counts = np.unique(block, return_counts=True)
    nonzero = vals != 0
    if nonzero.any():
        vals, counts = vals[nonzero], counts[nonzero]
    return int(vals[np.argmax(counts)])


def main() -> None:
    import nibabel as nib
    from nilearn import datasets

    with open(NODE_FILE) as f:
        raw_lines = [line for line in f.read().splitlines() if line.strip()]

    coords = []
    aal_labels = []
    rest_columns = []  # (size,) preserved verbatim
    for line in raw_lines:
        parts = line.split()
        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        coords.append((x, y, z))
        rest_columns.append(parts[4])
        aal_labels.append(parts[5])
    coords_arr = np.array(coords)

    cache_dir = ROOT / ".brain_viewer_cache"
    yeo = datasets.fetch_atlas_yeo_2011(data_dir=str(cache_dir / "nilearn_data"))
    yeo_img = nib.load(yeo["thick_7"])
    yeo_data = np.asarray(yeo_img.dataobj)[..., 0]
    inv_affine = np.linalg.inv(yeo_img.affine)

    # Need the full AAL116 name (e.g. "Cerebelum_6_L") to check the
    # subcortical/cerebellar prefix list; the aal116.node abbreviation
    # ("CRBL6.L") doesn't retain enough info, so load our own bundled
    # AAL116 atlas (same coordinate order/source) for that check.
    d = np.load(ROOT / "src" / "brain_viewer" / "data" / "aal116_coords.npz", allow_pickle=True)
    full_aal_labels = list(d["labels"])
    if len(full_aal_labels) != len(aal_labels):
        raise RuntimeError(
            f"aal116.node has {len(aal_labels)} rows but bundled AAL116 data "
            f"has {len(full_aal_labels)}; expected them to match 1:1 in order."
        )

    network_ids = []
    for full_name, coord in zip(full_aal_labels, coords_arr):
        if is_subcortical_or_cerebellar(full_name):
            network_ids.append(0)
        else:
            network_ids.append(majority_vote_network(coord, yeo_data, inv_affine))

    with open(OUTPUT, "w") as f:
        for (x, y, z), size, net_id, label in zip(coords, rest_columns, network_ids, aal_labels):
            f.write(f"{x}\t{y}\t{z}\t{net_id}\t{size}\t{label}\n")

    print(f"Wrote {OUTPUT} ({len(aal_labels)} rows)")
    from collections import Counter

    counts = Counter(network_ids)
    print("Per-network counts:", {NETWORK_NAMES[k]: v for k, v in sorted(counts.items())})


if __name__ == "__main__":
    main()
