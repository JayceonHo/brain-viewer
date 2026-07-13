"""Parsing utilities for brain_viewer inputs.

Two kinds of user-supplied data are handled:

* Salient ROI indices -- either a Python list/iterable of ints, or a
  plain-text file listing indices one-per-line and/or comma/whitespace
  separated.

* Salient edge matrices -- a plain-text file containing an N x N matrix
  (binary 0/1 salience mask, or weighted values), one row per line with
  values separated by whitespace or commas.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Union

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
