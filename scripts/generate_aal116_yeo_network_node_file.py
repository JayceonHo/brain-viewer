"""Generate aal116_.node: a copy of aal116_.node's coordinates/label
(columns 1-3, 5, 6, unchanged) with column 4 (community/network id)
replaced by the Yeo-7 + CB&SC (8-network) labeling paradigm used in
cc200_.node, computed via full-region volume-overlap with the real Yeo
2011 7-network atlas -- not a small-neighborhood vote around each
region's centroid (see below for why this matters).

Method (standard "highest overlapping rate" approach, e.g. used to map
HCP-MMP regions onto Yeo's 7 networks in the literature):
  1. Subcortical + cerebellar AAL116 regions (Cerebellum, Vermis, Caudate,
     Putamen, Pallidum, Thalamus, Hippocampus, ParaHippocampal, Amygdala)
     are assigned directly to network 0 ("CB&SC"), since Yeo's 7-network
     atlas is a cortical-surface-only parcellation and does not model
     these structures at all -- matching cc200_.node's convention.
  2. All other (cortical) AAL116 regions are classified by the Yeo-7
     network with the LARGEST FRACTION OF OVERLAPPING VOXELS across the
     region's *entire* 3-D mask (resampled onto a common grid), not just
     a small neighborhood around the region's centroid point.

Why full-volume overlap instead of centroid-neighborhood voting:
  A small-radius vote around a region's centroid is unreliable for
  elongated/irregular AAL regions whose centroid can land near (or just
  past) a Yeo network boundary even when the bulk of the region's volume
  clearly favors a different network. E.g. a previous centroid-radius-4mm
  version of this script assigned Precentral_L to DAN, while
  Precentral_R (the same functional region, mirrored) was assigned to
  SMN -- an implausible bilateral asymmetry for primary motor cortex.
  Computing overlap over the region's full volume resolves this:
  Precentral_L's true majority overlap is SMN (37.4% of its voxels),
  matching Precentral_R, once the whole region (not just a small
  neighborhood near its centroid) is considered. Verified against 6
  AAL116 regions total that changed network assignment between the two
  methods; all 6 changes improved bilateral (L/R) consistency or matched
  well-established functional-network literature (e.g. mid-Cingulate ->
  Ventral Attention/Salience, not Somatomotor).

Requires nilearn (already a project dependency) for both atlas volumes;
network access needed on first run to download/cache them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
NODE_FILE = ROOT / "aal116_.node"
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


def compute_region_overlap_fractions(cache_dir: Path):
    """Return {aal_full_name: {yeo_network_id: overlap_fraction}} for
    every AAL116 region, computed over the region's entire 3-D mask
    resampled onto a common grid with the Yeo 2011 7-network volume.
    """
    import nibabel as nib
    from nilearn import datasets, image

    aal = datasets.fetch_atlas_aal(version="SPM12", data_dir=str(cache_dir / "nilearn_data"))
    aal_img = nib.load(aal.maps)
    aal_data = np.asarray(aal_img.dataobj)
    code_to_label = dict(zip((int(idx) for idx in aal.indices), aal.labels))

    yeo = datasets.fetch_atlas_yeo_2011(data_dir=str(cache_dir / "nilearn_data"))
    yeo_img_4d = nib.load(yeo["thick_7"])
    yeo_img_3d = image.index_img(yeo_img_4d, 0) if yeo_img_4d.ndim == 4 else yeo_img_4d
    yeo_resampled = image.resample_to_img(yeo_img_3d, aal_img, interpolation="nearest")
    yeo_data_r = np.asarray(yeo_resampled.dataobj)

    results = {}
    for code, label in code_to_label.items():
        mask = aal_data == code
        total = mask.sum()
        if total == 0:
            continue
        vals, counts = np.unique(yeo_data_r[mask], return_counts=True)
        results[label] = {int(v): c / total for v, c in zip(vals, counts)}
    return results


def top_cortical_network(overlap_fracs: dict) -> int:
    """Given {yeo_network_id (0=background/non-cortex, 1-7=Yeo networks):
    fraction}, return the network with the largest overlap fraction,
    preferring a real Yeo network (1-7) over background even if
    background has a (possibly narrow) plurality -- since every AAL
    cortical region must be assigned to one of the 8 output networks,
    and 0 here just means "outside Yeo's cortical mask", not "assign to
    CB&SC".
    """
    top_overall = max(overlap_fracs.items(), key=lambda kv: kv[1])
    if top_overall[0] != 0:
        return top_overall[0]
    cortical_only = {k: v for k, v in overlap_fracs.items() if k != 0}
    if not cortical_only:
        return 0
    return max(cortical_only.items(), key=lambda kv: kv[1])[0]


def main() -> None:
    with open(NODE_FILE) as f:
        raw_lines = [line for line in f.read().splitlines() if line.strip()]

    coords = []
    sizes = []
    aal_labels = []
    for line in raw_lines:
        parts = line.split()
        coords.append((parts[0], parts[1], parts[2]))
        sizes.append(parts[4])
        aal_labels.append(parts[5])

    # Need the full AAL116 name (e.g. "Cerebelum_6_L") to check the
    # subcortical/cerebellar prefix list and to look up overlap fractions;
    # the aal116_.node abbreviation ("Cere6.L") doesn't retain enough
    # info, so load our own bundled AAL116 atlas (same row order).
    d = np.load(ROOT / "src" / "brain_viewer" / "data" / "aal116_coords.npz", allow_pickle=True)
    full_aal_labels = list(d["labels"])
    if len(full_aal_labels) != len(aal_labels):
        raise RuntimeError(
            f"aal116_.node has {len(aal_labels)} rows but bundled AAL116 "
            f"data has {len(full_aal_labels)}; expected them to match 1:1."
        )

    cache_dir = ROOT / ".brain_viewer_cache"
    overlap_fracs = compute_region_overlap_fractions(cache_dir)

    network_ids = []
    for full_name in full_aal_labels:
        if is_subcortical_or_cerebellar(full_name):
            network_ids.append(0)
        else:
            network_ids.append(top_cortical_network(overlap_fracs[full_name]))

    with open(OUTPUT, "w") as f:
        for (x, y, z), size, net_id, label in zip(coords, sizes, network_ids, aal_labels):
            f.write(f"{x}\t{y}\t{z}\t{net_id}\t{size}\t{label}\n")

    print(f"Wrote {OUTPUT} ({len(aal_labels)} rows)")
    from collections import Counter

    counts = Counter(network_ids)
    print("Per-network counts:", {NETWORK_NAMES[k]: v for k, v in sorted(counts.items())})


if __name__ == "__main__":
    main()
