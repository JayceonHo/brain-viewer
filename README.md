# brain-viewer

A small Python toolbox for visualizing salient brain regions (ROIs) and
salient functional connections on a glass-brain schematic, using either the
**AAL116** (anatomical) or **CC200** (functional) brain atlas.

Built on top of [nilearn](https://nilearn.github.io/)'s
`plot_connectome` / `view_connectome`.

## Features

- **Salient ROI visualization** — highlight a user-supplied list of brain
  regions (by index) as nodes on the brain.
- **Salient edge visualization** — plot a user-supplied N×N matrix (binary
  significance mask or weighted values) as functional connections between
  regions.
- **Chord-diagram visualization** — render salient functional connections
  as a circular chord diagram, with nodes grouped and colored by
  functional network (e.g. Yeo-7 + cerebellar/subcortical), independent
  of the glass-brain views above.
- **Two atlases**:
  - `aal116` — Automated Anatomical Labeling atlas, 116 anatomical regions
    (Tzourio-Mazoyer et al., 2002). Fetched automatically via nilearn, with
    the conventional sequential 1–116 numbering used in most FC literature.
  - `cc200` — Craddock 200 functional atlas, 200 functionally-derived
    regions (Craddock et al., 2012). Downloaded from the ABIDE Preprocessed
    Connectomes Project; ROI centroids are computed directly from the
    parcellation volume.
- Both a **Python API** and a **command-line interface**.
- Atlas data (labels + MNI centroid coordinates) is cached locally after
  first use, so repeated calls are fast and don't require network access.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This installs the `brain-viewer` CLI command and the `brain_viewer` Python
package. Requires Python ≥ 3.9.

Pre-computed atlas data (region labels + MNI centroid coordinates) for both
`aal116` and `cc200` ships with the package itself
(`src/brain_viewer/data/*.npz`), so **no network access or download is
required** to use either atlas out of the box. If you delete/replace those
bundled files, brain-viewer falls back to downloading the atlas data (from
nilearn's AAL source or the ABIDE S3 bucket respectively) and caching it
under `./.brain_viewer_cache` in the current working directory (override
with the `BRAIN_VIEWER_CACHE` environment variable, or `--cache-dir` on the
CLI).

## ROI indexing convention

ROI indices are **1-based** and follow each atlas's natural region count:

- `aal116`: indices 1–116, in the standard AAL116 order (e.g. index 1 =
  `Precentral_L`, index 2 = `Precentral_R`, ...).
- `cc200`: indices 1–200, corresponding to the CC200 parcellation's region
  IDs (CC200 regions are functionally-, not anatomically-, defined, so they
  don't have semantic names).

## Command-line usage

### Visualize salient ROIs

Given a file `example_rois.txt` containing region indices:

```
3
17
42
90
```

```bash
brain-viewer rois \
    --atlas aal116 \
    --input ./examples/example_rois.txt \
    --output salient_rois.png \
    --title "Salient ROIs" \
    --node-color crimson \
    --node-size 60
```

You can also pass indices inline instead of a file:

```bash
brain-viewer rois --atlas cc200 --input "3,17,42,90" --output rois.png
```

### Visualize salient functional connections

Given a file `salient_edges.txt` containing an N×N binary matrix (N = 116
for `aal116`, N = 200 for `cc200`), whitespace- or comma-separated:

```
0 1 0 0 ...
1 0 0 1 ...
0 0 0 0 ...
...
```

```bash
brain-viewer edges \
    --atlas aal116 \
    --input ./examples/example_edges_aal116.txt \
    --output salient_edges.png \
    --title "Salient functional connections"
```

Weighted matrices work the same way — edge color/intensity will reflect the
matrix values:

```bash
brain-viewer edges --atlas cc200 --input weighted_matrix.txt --output edges.png
```

Only ROIs that participate in at least one salient (nonzero) edge are drawn
as nodes — regions with no salient connections are omitted from the plot
entirely (in both static and `--interactive` modes).


### Interactive HTML view

Both subcommands support `--interactive` to produce an interactive,
rotatable 3-D HTML view instead of a static PNG:

```bash
brain-viewer rois --atlas aal116 --input "1,2,3" --interactive --output rois.html
brain-viewer edges --atlas cc200 --input edges.txt --interactive --output edges.html
```

### Show ROI name labels

Both subcommands support `--show-labels` to annotate each plotted ROI with
its atlas region name (e.g. `Precentral_L`, or `CC200_ROI_42_Precentral_R`),
placed next to its marker on the static plot. Use `--label-fontsize` to
control the annotation font size (default: `7`).

```bash
brain-viewer rois --atlas aal116 --input "1,42,90,116" --output rois.png --show-labels
brain-viewer edges --atlas aal116 --input salient_edges.txt --output edges.png --show-labels --label-fontsize 6
```

For `edges`, only ROIs that participate in at least one salient connection
are labeled. Labels are **not supported for interactive (`--interactive`)
plots** — nilearn's `view_connectome` has no API for per-node text/hover
labels, so `--show-labels` is ignored (with a warning) in that mode. Dense
matrices with many active ROIs can produce overlapping labels; this is most
useful with a moderate number of salient ROIs/edges.

### Chord diagram

`brain-viewer chord` renders salient functional connections as a circular
chord diagram — ROIs are arranged around a ring, grouped into contiguous
colored arcs by functional network (e.g. Yeo-7 + a cerebellar/subcortical
group), with each ROI labeled radially and salient edges drawn as curved
chords through the circle's interior. This is a schematic, non-anatomical
complement to the glass-brain `edges` view above, and is independent of the
`--atlas` flag — instead it requires a *node file* describing each ROI's
network membership and label (in the same row order as the edge matrix):

```bash
brain-viewer chord \
    --input ./examples/example_edges_cc200.txt \
    --node-file cc200_.node \
    --community-file community.txt \
    --top-edges 30 \
    --output chord.png \
    --title "Salient connections (top 30)"
```

- `--node-file` is a BrainNet-Viewer-style `.node` file (`x y z
  network_id size label`, whitespace-separated), supplying each ROI's
  network/community id (for arc grouping/coloring) and label (for the
  radial text annotation). `cc200_.node` and `aal116_.node` (bundled in
  the repo root) provide this for the CC200 and AAL116 atlases
  respectively, using an 8-network Yeo-7 + CB&SC (cerebellar/subcortical)
  scheme.
- `--community-file` is an optional `network_id  abbreviation  full name`
  file (e.g. `community.txt`) used to label the legend with each network's
  abbreviation (e.g. `DMN`); if omitted, the legend falls back to
  `Network <id>`.
- `--top-edges N` only draws the N strongest salient edges (ranked by
  `|weight|`, ties broken by row/column order), useful for decluttering
  dense matrices. Omit it to draw every nonzero edge.
- Edge weight controls chord width — for a weighted matrix, stronger
  connections are drawn as thicker chords; binary (0/1) matrices draw
  every edge at a fixed width.
- Unlike `edges`, the chord diagram always shows every ROI in the node
  file around the ring (not just ones with salient connections), since the
  ring itself represents the full atlas/parcellation.



### Example data

`examples/example_edges_aal116.txt` and `examples/example_edges_cc200.txt`
are pre-generated random salient-edge matrices (116×116 and 200×200,
respectively, ~3% edge density, symmetric and zero-diagonal) you can use to
try out the `edges` subcommand without preparing your own data:

```bash
brain-viewer edges --atlas aal116 --input examples/example_edges_aal116.txt --output demo.png
```

Regenerate them (or create differently-sized/denser examples by editing the
script) via:

```bash
python examples/generate_example_matrices.py
```

### All CLI options

```bash
brain-viewer rois --help
brain-viewer edges --help
brain-viewer chord --help
```

Common options: `--atlas {aal116,cc200}`, `--input`, `--output`, `--title`,
`--node-color`, `--node-size`, `--display-mode` (`ortho`, `x`, `y`, `z`,
`lyrz`, ...), `--interactive`, `--show-labels`, `--label-fontsize`, `--dpi`
(default `300`, for publication-quality static PNGs), `--cache-dir`.
`edges` additionally has `--edge-threshold` (default `"0%"`, i.e. show all
nonzero edges). `chord` takes `--node-file`, `--community-file`, and
`--top-edges` instead of `--atlas` (see "Chord diagram" above).

## Python API usage

```python
from brain_viewer import get_atlas, plot_salient_rois, plot_salient_edges

# Load an atlas (downloaded + cached on first use)
atlas = get_atlas("aal116")  # or "cc200"

# 1. Visualize salient ROIs from a Python list
plot_salient_rois([3, 17, 42, 90], atlas, output_file="rois.png", title="Salient ROIs")

# ...or from a text file of indices
plot_salient_rois("salient_rois.txt", atlas, output_file="rois.png")

# 2. Visualize salient functional connections from an N x N matrix
import numpy as np
matrix = np.zeros((atlas.n_rois, atlas.n_rois))
matrix[2, 16] = matrix[16, 2] = 1  # a salient edge between ROI 3 and ROI 17

plot_salient_edges(matrix, atlas, output_file="edges.png", title="Salient edges")

# ...or from a text file containing the matrix
plot_salient_edges("salient_edges.txt", atlas, output_file="edges.png")

# 3. Show ROI name labels next to each plotted node (static plots only)
plot_salient_rois([3, 17, 42], atlas, output_file="rois_labeled.png", show_labels=True)
plot_salient_edges(matrix, atlas, output_file="edges_labeled.png", show_labels=True, label_fontsize=6)

# Interactive HTML view (returns a nilearn ConnectomeView)
view = plot_salient_rois([3, 17, 42], atlas, interactive=True)
view.save_as_html("rois.html")
```

Chord diagram (independent of `Atlas`/`get_atlas` — uses a node file instead):

```python
from brain_viewer import plot_chord, read_node_file, read_community_file

node_info = read_node_file("cc200_.node")          # per-ROI network id + label
community = read_community_file("community.txt")   # network id -> abbr/full name

matrix = np.zeros((node_info.n_rois, node_info.n_rois))
matrix[1, 41] = matrix[41, 1] = 0.8  # a weighted salient edge

plot_chord(
    matrix,
    node_info,
    community_file=community,
    top_edges=30,
    output_file="chord.png",
    title="Salient connections (top 30)",
)
```

Inspecting atlas metadata:

```python
atlas = get_atlas("aal116")
print(atlas.n_rois)          # 116
print(atlas.label_for(1))    # "Precentral_L"
print(atlas.coord_for(1))    # array([-38.9, -7.0, 49.6]) (MNI coords)
```

## Project layout

```
src/brain_viewer/
├── atlases.py   # Atlas abstraction: AAL116 (nilearn) / CC200 (S3 download), centroid computation, caching
├── data/        # Bundled pre-computed atlas coordinates (aal116_coords.npz, cc200_coords.npz) — no download needed
├── io.py        # Parsing of ROI index lists, N x N edge matrices, and .node/community.txt files from text files
├── viz.py       # plot_salient_rois / plot_salient_edges (built on nilearn.plotting)
├── chord.py     # plot_chord (matplotlib-based circular chord diagram)
└── cli.py       # `brain-viewer rois` / `edges` / `chord` command-line entry points
scripts/
├── regenerate_bundled_atlas_data.py           # Rebuilds src/brain_viewer/data/*.npz from scratch (network required)
├── generate_cc200_aal_style_node_file.py      # Regenerates cc200_.node's labels from cc200.node + real coordinates
└── generate_aal116_yeo_network_node_file.py   # Regenerates aal116_.node's network ids from aal116.node + real Yeo-7 atlas
examples/
├── generate_example_matrices.py   # Script that (re)generates the example matrices below
├── example_edges_aal116.txt       # Pre-generated random 116x116 salient-edge matrix
└── example_edges_cc200.txt        # Pre-generated random 200x200 salient-edge matrix
cc200_.node, aal116_.node   # Node files used by `chord` (network id + AAL-style label per ROI)
cc200.node, aal116.node     # Original/raw node files these were derived from (see scripts/ above);
                            # kept as the source input for regenerating cc200_.node/aal116_.node
community.txt               # Network id -> abbreviation/full name mapping for the chord diagram legend
example.png                  # Reference chord-diagram style (ABIDE-I, from an external paper/figure)
tests/           # Unit tests using synthetic atlas data (no network required)
```

## Running tests

```bash
pip install -e ".[dev]"
pytest tests/
```

Tests use a small synthetic 6-region atlas and don't require network
access. (End-to-end verification with real AAL116/CC200 data uses the
bundled coordinate files by default and also doesn't require network
access — unless the bundled `.npz` files are removed, in which case the
real download path is exercised.)

## Notes on the atlases

- **AAL116** is a *structural/anatomical* atlas — regions are defined by
  anatomical landmarks on the MNI template, not by function. It's
  deterministic and does not depend on any particular dataset.
- **CC200** is a *functional* atlas — regions were derived by
  spatially-constrained spectral clustering of resting-state fMRI data
  (originally from the ABIDE dataset). Because CC200's regions are
  data-driven, they have no official anatomical names; brain-viewer labels
  each region as `CC200_ROI_<id>_<aal_region>`, where `<aal_region>` is the
  AAL116 anatomical region containing (or, failing that, nearest to) the
  CC200 region's centroid — e.g. `CC200_ROI_42_Precentral_R`. A handful of
  centroids that fall outside every AAL region (e.g. in ventricles/CSF) are
  labeled with their nearest AAL region, suffixed `(nearest)`.
- Both atlases report ROI centroid coordinates in MNI space, which is what
  nilearn's `plot_connectome`/`view_connectome` expect for node placement.
