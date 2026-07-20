"""Parsing utilities for brain_viewer inputs.

Three kinds of user-supplied data are handled:

* Salient ROI indices -- either a Python list/iterable of ints, or a
  plain-text file listing indices one-per-line and/or comma/whitespace
  separated.

* Salient edge matrices -- a plain-text file containing an N x N matrix
  (binary 0/1 salience mask, or weighted values), one row per line with
  values separated by whitespace or commas.

* Node/community files (BrainNet-Viewer-style ``.node`` format) -- a
  plain-text file with one row per ROI: ``x y z network_id size label``,
  used by the chord-diagram plot to group and label nodes by functional
  network (e.g. ``cc200_.node``, ``aal116_.node``). A companion
  ``community.txt`` maps each integer network id to its abbreviation and
  full name (e.g. ``0  CB&SC  Cerebellar & Subcortical``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Union

import numpy as np

RoiInput = Union[str, Path, Iterable[int]]
MatrixInput = Union[str, Path, np.ndarray]

_SPLIT_RE = re.compile(r"[,\s]+")


def read_roi_indices(source: RoiInput) -> np.ndarray:
    """Parse salient ROI indices from a list or a text file.

    Args:
        source: Either an iterable of integer ROI indices (1-based), or a
            path to a ``.txt`` file containing indices separated by
            whitespace, commas, and/or newlines.

    Returns:
        A 1-D numpy array of unique, sorted, positive integer ROI indices.

    Raises:
        ValueError: If no valid indices are found, if indices are not
            positive integers, or if duplicate handling produces an
            empty result.
    """
    if isinstance(source, (str, Path)) and _looks_like_path(source):
        text = Path(source).read_text()
        tokens = [tok for tok in _SPLIT_RE.split(text.strip()) if tok]
        if not tokens:
            raise ValueError(f"No ROI indices found in file: {source}")
        try:
            values = [int(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(
                f"Could not parse ROI indices in file {source}: {exc}"
            ) from exc
    elif isinstance(source, str):
        # A plain string that isn't a path: treat as inline separated values.
        tokens = [tok for tok in _SPLIT_RE.split(source.strip()) if tok]
        if not tokens:
            raise ValueError(f"No ROI indices found in string: {source!r}")
        values = [int(tok) for tok in tokens]
    else:
        values = [int(v) for v in source]
        if not values:
            raise ValueError("ROI index list is empty.")

    if any(v <= 0 for v in values):
        raise ValueError(
            "ROI indices must be positive integers (1-based); "
            f"got: {[v for v in values if v <= 0]}"
        )

    return np.array(sorted(set(values)), dtype=int)


def read_edge_matrix(source: MatrixInput) -> np.ndarray:
    """Parse a salient-edge N x N matrix from a text file or array.

    Args:
        source: Either a path to a ``.txt`` file containing an N x N
            matrix (rows on separate lines, values separated by
            whitespace or commas), or an already-loaded 2-D numpy array.

    Returns:
        A 2-D numpy float array of shape (N, N).

    Raises:
        ValueError: If the parsed data is not a square 2-D matrix.
    """
    if isinstance(source, np.ndarray):
        matrix = np.asarray(source, dtype=float)
    else:
        path = Path(source)
        if not path.exists():
            raise ValueError(f"Edge matrix file not found: {source}")
        rows = []
        for line_no, line in enumerate(path.read_text().splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            tokens = [tok for tok in _SPLIT_RE.split(stripped) if tok]
            try:
                rows.append([float(tok) for tok in tokens])
            except ValueError as exc:
                raise ValueError(
                    f"Could not parse row {line_no} of matrix file "
                    f"{source}: {exc}"
                ) from exc
        if not rows:
            raise ValueError(f"No matrix data found in file: {source}")
        row_lengths = {len(r) for r in rows}
        if len(row_lengths) != 1:
            raise ValueError(
                f"Inconsistent row lengths in matrix file {source}: "
                f"found lengths {sorted(row_lengths)}"
            )
        matrix = np.array(rows, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Edge matrix must be square (N x N); got shape {matrix.shape}"
        )

    return matrix


def _looks_like_path(source: Union[str, Path]) -> bool:
    """Heuristically decide whether a string source refers to a file path."""
    if isinstance(source, Path):
        return True
    return Path(source).exists() or source.endswith((".txt", ".csv", ".dat"))


@dataclass
class NodeCommunityInfo:
    """Per-node network/community membership + label, parsed from a
    BrainNet-Viewer-style ``.node`` file (columns: x y z network_id size
    label). Used by :func:`brain_viewer.chord.plot_chord` to group and
    label nodes by functional network; kept separate from
    :class:`brain_viewer.atlases.Atlas` (see project conversation/README
    for rationale -- it's a parallel, optional input rather than a core
    atlas attribute).

    Attributes:
        coords: (n_rois, 3) array of MNI (x, y, z) coordinates, in file
            row order.
        network_ids: 1-D int array of per-node network/community ids, in
            file row order.
        labels: List of per-node label strings (e.g. "PoCG.L.1"), in file
            row order.
        n_rois: Number of rows (ROIs) in the file.
    """

    coords: np.ndarray
    network_ids: np.ndarray
    labels: List[str]
    n_rois: int = field(init=False)

    def __post_init__(self) -> None:
        n = len(self.labels)
        if self.coords.shape[0] != n or self.network_ids.shape[0] != n:
            raise ValueError(
                "NodeCommunityInfo: coords, network_ids, and labels must "
                f"all have the same length; got {self.coords.shape[0]}, "
                f"{self.network_ids.shape[0]}, {n}."
            )
        self.n_rois = n


def read_node_file(path: Union[str, Path]) -> NodeCommunityInfo:
    """Parse a BrainNet-Viewer-style ``.node`` file.

    Expected format: one row per ROI, columns separated by whitespace:
    ``x y z network_id size label`` (the "size" column is accepted for
    format compatibility but not used).

    Args:
        path: Path to the ``.node`` file (e.g. ``cc200_.node``,
            ``aal116_.node``).

    Returns:
        A :class:`NodeCommunityInfo` with per-row coordinates, network
        ids, and labels.

    Raises:
        ValueError: If the file is missing, empty, or a row doesn't have
            at least 6 whitespace-separated columns.
    """
    node_path = Path(path)
    if not node_path.exists():
        raise ValueError(f"Node file not found: {path}")

    coords = []
    network_ids = []
    labels = []
    for line_no, line in enumerate(node_path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 6:
            raise ValueError(
                f"Node file {path}, line {line_no}: expected at least 6 "
                f"columns (x y z network_id size label), got {len(parts)}."
            )
        try:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            network_id = int(float(parts[3]))
        except ValueError as exc:
            raise ValueError(
                f"Node file {path}, line {line_no}: could not parse "
                f"coordinates/network id: {exc}"
            ) from exc
        coords.append((x, y, z))
        network_ids.append(network_id)
        labels.append(parts[5])

    if not labels:
        raise ValueError(f"No rows found in node file: {path}")

    return NodeCommunityInfo(
        coords=np.array(coords, dtype=float),
        network_ids=np.array(network_ids, dtype=int),
        labels=labels,
    )


def read_community_file(path: Union[str, Path]) -> Dict[int, "CommunityName"]:
    """Parse a ``community.txt`` file mapping network id -> (abbr, full name).

    Expected format: one row per network, tab/whitespace-separated:
    ``network_id  abbreviation  full name`` (the full name may itself
    contain spaces, e.g. ``7  DMN  Default Mode Network``).

    Args:
        path: Path to the ``community.txt`` file.

    Returns:
        A dict mapping integer network id to a :class:`CommunityName`
        (``abbr``, ``full_name``).

    Raises:
        ValueError: If the file is missing, empty, or a row doesn't have
            at least 3 whitespace-separated fields.
    """
    community_path = Path(path)
    if not community_path.exists():
        raise ValueError(f"Community file not found: {path}")

    result: Dict[int, CommunityName] = {}
    for line_no, line in enumerate(community_path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(maxsplit=2)
        if len(parts) < 3:
            raise ValueError(
                f"Community file {path}, line {line_no}: expected at least "
                f"3 fields (network_id, abbreviation, full name), got "
                f"{len(parts)}."
            )
        try:
            network_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(
                f"Community file {path}, line {line_no}: could not parse "
                f"network id: {exc}"
            ) from exc
        result[network_id] = CommunityName(abbr=parts[1], full_name=parts[2])

    if not result:
        raise ValueError(f"No rows found in community file: {path}")

    return result


@dataclass
class CommunityName:
    """A network/community's short abbreviation and full descriptive name
    (e.g. ``abbr="DMN"``, ``full_name="Default Mode Network"``)."""

    abbr: str
    full_name: str
