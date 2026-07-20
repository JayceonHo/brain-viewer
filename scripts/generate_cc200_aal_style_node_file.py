"""Generate cc200_.node.txt: a copy of cc200.node.txt with column 6
(anatomical label) relabeled using the AAL-style abbreviated naming
convention seen in example.png (e.g. "MTG.R.4", "PCUN.L.1"), instead of
the coarser Talairach-style gyrus names ("MiddletemporalG", "Precuneus")
that cc200.node.txt currently uses.

Method (see conversation/README context for rationale):
  1. For each of the 200 CC200 ROIs, take its real MNI centroid coordinate
     (columns 1-3 of cc200.node.txt, unchanged) and determine hemisphere
     from the x-coordinate sign ("L" if x < 0, else "R").
  2. Determine the containing (or nearest, as fallback) AAL116 region for
     that coordinate, via brain_viewer.atlases._anatomical_names_for_coords
     (already implemented and tested).
  3. Map the full AAL116 region name (e.g. "Precentral_L") to its standard
     short AAL abbreviation ("PreCG") using the table below, built from the
     abbreviations actually visible in example.png's chord-plot node labels
     (standard AAL abbreviation convention, e.g. DPABI/GRETNA style).
  4. Assign a per (abbreviation, hemisphere) instance suffix (".1", ".2",
     ...) in CC200 ROI-index order to disambiguate repeated regions, since
     many CC200 ROIs fall within the same AAL parent region.

Columns 1-5 (x, y, z, network/color id, size) are copied verbatim from
cc200.node.txt; only column 6 is replaced.

NOTE: this labeling is independently derived from real coordinates and
verified network/anatomy consistency (see conversation), but the specific
per-region instance numbers (the ".<N>" suffix) are not guaranteed to match
example.png's own numbering 1:1, since that image has no coordinates to
cross-validate exact instance ordering against. Minor mismatches in the
instance-number suffix (but not in the region/hemisphere itself) are
expected and acceptable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
NODE_TXT = ROOT / "cc200.node.txt"
OUTPUT = ROOT / "cc200_.node.txt"

# Standard AAL116 full-name -> short abbreviation table (hemisphere-agnostic;
# "_L"/"_R" suffix is stripped and handled separately). Matches the
# abbreviations visible in example.png's node labels (e.g. PreCG, SFGdor,
# MTG, PCUN, IOG, ...).
AAL_ABBREVIATIONS = {
    "Precentral": "PreCG",
    "Frontal_Sup": "SFGdor",
    "Frontal_Sup_Orb": "ORBsup",
    "Frontal_Mid": "MFG",
    "Frontal_Mid_Orb": "ORBmid",
    "Frontal_Inf_Oper": "IFGoperc",
    "Frontal_Inf_Tri": "IFGtriang",
    "Frontal_Inf_Orb": "ORBinf",
    "Rolandic_Oper": "ROL",
    "Supp_Motor_Area": "SMA",
    "Olfactory": "OLF",
    "Frontal_Sup_Medial": "SFGmed",
    "Frontal_Med_Orb": "ORBsupmed",
    "Rectus": "REC",
    "Insula": "INS",
    "Cingulum_Ant": "ACG",
    "Cingulum_Mid": "DCG",
    "Cingulum_Post": "PCG",
    "Hippocampus": "HIP",
    "ParaHippocampal": "PHG",
    "Amygdala": "AMYG",
    "Calcarine": "CAL",
    "Cuneus": "CUN",
    "Lingual": "LING",
    "Occipital_Sup": "SOG",
    "Occipital_Mid": "MOG",
    "Occipital_Inf": "IOG",
    "Fusiform": "FFG",
    "Postcentral": "PoCG",
    "Parietal_Sup": "SPG",
    "Parietal_Inf": "IPL",
    "SupraMarginal": "SMG",
    "Angular": "ANG",
    "Precuneus": "PCUN",
    "Paracentral_Lobule": "PCL",
    "Caudate": "CAU",
    "Putamen": "PUT",
    "Pallidum": "PAL",
    "Thalamus": "THA",
    "Heschl": "HES",
    "Temporal_Sup": "STG",
    "Temporal_Pole_Sup": "TPOsup",
    "Temporal_Mid": "MTG",
    "Temporal_Pole_Mid": "TPOmid",
    "Temporal_Inf": "ITG",
    # Cerebellum + vermis: example.png uses "Cere<N>"/"Verm<N>" style.
    "Cerebelum_Crus1": "CereCrus1",
    "Cerebelum_Crus2": "CereCrus2",
    "Cerebelum_3": "Cere3",
    "Cerebelum_4_5": "Cere4_5",
    "Cerebelum_6": "Cere6",
    "Cerebelum_7b": "Cere7b",
    "Cerebelum_8": "Cere8",
    "Cerebelum_9": "Cere9",
    "Cerebelum_10": "Cere10",
    "Vermis_1_2": "Verm1_2",
    "Vermis_3": "Verm3",
    "Vermis_4_5": "Verm4_5",
    "Vermis_6": "Verm6",
    "Vermis_7": "Verm7",
    "Vermis_8": "Verm8",
    "Vermis_9": "Verm9",
    "Vermis_10": "Verm10",
}


def abbreviate_aal_name(aal_name: str) -> tuple[str, bool]:
    """Convert a full AAL116 region name (e.g. "Precentral_L", or the
    "<name>(nearest)" fallback form) into ("<ABBR>.<L|R>", is_nearest).
    """
    is_nearest = aal_name.endswith("(nearest)")
    if is_nearest:
        aal_name = aal_name[: -len("(nearest)")]

    # Vermis regions have no hemisphere suffix in the AAL116 name.
    if aal_name.startswith("Vermis"):
        base = aal_name
        hemi = ""
    else:
        base, hemi_full = aal_name.rsplit("_", 1)
        hemi = hemi_full  # "L" or "R"

    abbr = AAL_ABBREVIATIONS.get(base)
    if abbr is None:
        raise KeyError(f"No abbreviation mapping for AAL region '{base}'")

    label = f"{abbr}.{hemi}" if hemi else abbr
    return label, is_nearest


def main() -> None:
    from brain_viewer.atlases import _anatomical_names_for_coords

    with open(NODE_TXT) as f:
        raw_lines = [line.rstrip("\n") for line in f if line.strip()]

    coords = []
    rest_columns = []  # (color, size) as raw strings, to preserve formatting
    for line in raw_lines:
        parts = line.split()
        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        coords.append((x, y, z))
        rest_columns.append((parts[3], parts[4]))

    coords_arr = np.array(coords)

    cache_dir = ROOT / ".brain_viewer_cache"
    aal_full_names = _anatomical_names_for_coords(coords_arr, cache_dir)
    short_labels_and_flags = [abbreviate_aal_name(name) for name in aal_full_names]
    short_labels = [label for label, _ in short_labels_and_flags]

    # Assign per (abbreviation.hemisphere) instance suffixes in ROI-index
    # order, matching the ".<N>" convention seen in example.png. Regions
    # that fell back to the "nearest AAL region" heuristic (rather than
    # falling directly inside an AAL region) are not flagged in the label
    # text itself, to keep the naming convention consistent with
    # example.png.
    instance_counters: dict[str, int] = {}
    final_labels = []
    for label, _is_nearest in short_labels_and_flags:
        instance_counters[label] = instance_counters.get(label, 0) + 1
        final_labels.append(f"{label}.{instance_counters[label]}")

    with open(OUTPUT, "w") as f:
        for (x, y, z), (color, size), label in zip(coords, rest_columns, final_labels):
            f.write(f"{x}\t{y}\t{z}\t{color}\t{size}\t{label}\n")

    print(f"Wrote {OUTPUT} ({len(final_labels)} rows)")
    print("Sample of first 10 rows:")
    for line in final_labels[:10]:
        print(" ", line)


if __name__ == "__main__":
    main()
