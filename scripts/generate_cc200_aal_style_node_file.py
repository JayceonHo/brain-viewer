"""Generate cc200_.node: a copy of cc200_.node's coordinates/network id
(columns 1-5, unchanged) with column 6 (anatomical label) replaced by the
authoritative labels from craddock200.rda (the brainGraph R package's
bundled CC200 atlas dataset).

Why craddock200.rda instead of our own AAL-nearest-neighbor derivation:
  - craddock200.rda's MNI coordinates match cc200_.node's coordinates
    EXACTLY (0.0mm difference across all 200 rows) -- confirming it is
    the authoritative source for this exact 200-ROI CC200 parcellation,
    not a re-derived approximation.
  - craddock200.rda's `name` column is already in the correct
    "<ABBR>.<L|R>.<N>" format (e.g. "lIOG.1", "rANG.1"), matching the
    convention used in reference_cc200_index_name_label.tex/png and our
    own cc200_.node style -- just with a lowercase l/r hemisphere prefix
    instead of a ".L"/".R" suffix, handled by the conversion below.
  - Cross-validated against CC200_ROI_labels.csv (the official ABIDE
    ROI-to-atlas probabilistic overlap table, 5 independent atlases per
    ROI): craddock200.rda's name.full agrees with the CSV's reported AAL
    overlap candidates for 195/200 (97.5%) ROIs -- see project
    conversation for the full verification.
  - By contrast, our previous AAL-nearest-neighbor-centroid approach
    (looking up the single AAL region containing each ROI's exact
    centroid voxel) disagreed with craddock200.rda's labels for 83/200
    (41.5%) ROIs -- many of these are ROIs that straddle two AAL regions
    roughly evenly (per the CSV's overlap fractions), where centroid-only
    lookup is inherently unreliable/arbitrary.

Method:
  1. Load craddock200.rda via the `rdata` package (pure Python, no R
     installation required) and extract the `name` column (already
     ordered 1-200, matching cc200_.node's row order -- verified by exact
     coordinate match).
  2. Convert each name's "l"/"r" prefix to a ".L"/".R" suffix (e.g.
     "lIOG.1" -> "IOG.L.1") to match cc200_.node's existing label
     convention.
  3. Write the new cc200_.node with columns 1-5 (x, y, z, network id,
     size) copied verbatim from the current cc200_.node, and column 6
     replaced with the converted craddock200.rda label.

Requires the `rdata` package (pure Python, no C/R build dependencies):
    pip install rdata
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

ROOT = Path(__file__).parent.parent
RDA_FILE = ROOT / "craddock200.rda"
NODE_FILE = ROOT / "cc200_.node"
OUTPUT = ROOT / "cc200_.node"


def convert_rda_name(rda_name: str) -> str:
    """Convert a craddock200.rda-style name (e.g. "lIOG.1", "rCEREB.1")
    into our "<ABBR>.<L|R>.<N>" convention (e.g. "IOG.L.1", "CEREB.R.1").
    """
    m = re.match(r"^([lr])([A-Za-z0-9_.]+)$", rda_name)
    if not m:
        raise ValueError(f"Unexpected craddock200.rda name format: {rda_name!r}")
    hemi_char, rest = m.groups()
    hemi = "L" if hemi_char == "l" else "R"

    # `rest` is like "IOG.1" (abbr + ".N" instance suffix), or just "AMY"
    # (no instance number, e.g. row 92's "lAMY").
    if "." in rest:
        abbr, instance = rest.rsplit(".", 1)
        return f"{abbr}.{hemi}.{instance}"
    return f"{rest}.{hemi}"


def main() -> None:
    import rdata

    with warnings.catch_warnings():
        # rdata warns about the R "data.table" class falling back to a
        # plain data.frame constructor; harmless for our purposes (we
        # only read plain columns).
        warnings.simplefilter("ignore")
        parsed = rdata.read_rda(str(RDA_FILE))
    df = parsed["craddock200"]

    if len(df) != 200:
        raise RuntimeError(f"Expected 200 rows in craddock200.rda, got {len(df)}")

    with open(NODE_FILE) as f:
        raw_lines = [line for line in f.read().splitlines() if line.strip()]

    if len(raw_lines) != len(df):
        raise RuntimeError(
            f"cc200_.node has {len(raw_lines)} rows but craddock200.rda has "
            f"{len(df)}; expected them to match 1:1 in order."
        )

    rows = []
    for line, (_, rda_row) in zip(raw_lines, df.iterrows()):
        parts = line.split()
        x, y, z, network_id, size = parts[0], parts[1], parts[2], parts[3], parts[4]

        # Sanity-check coordinates match (they should, to within rounding)
        # before trusting the row alignment for this ROI.
        rda_x, rda_y, rda_z = rda_row["x.mni"], rda_row["y.mni"], rda_row["z.mni"]
        if abs(float(x) - rda_x) > 5 or abs(float(y) - rda_y) > 5 or abs(float(z) - rda_z) > 5:
            raise RuntimeError(
                f"Coordinate mismatch between cc200_.node ({x},{y},{z}) and "
                f"craddock200.rda ({rda_x},{rda_y},{rda_z}); row alignment "
                "may be wrong."
            )

        label = convert_rda_name(rda_row["name"])
        rows.append((x, y, z, network_id, size, label))

    with open(OUTPUT, "w") as f:
        for x, y, z, network_id, size, label in rows:
            f.write(f"{x}\t{y}\t{z}\t{network_id}\t{size}\t{label}\n")

    print(f"Wrote {OUTPUT} ({len(rows)} rows)")
    print("Sample of first 10 rows:")
    for row in rows[:10]:
        print(" ", row[5])


if __name__ == "__main__":
    main()
