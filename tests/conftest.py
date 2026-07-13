"""Shared pytest fixtures for brain_viewer tests.

Uses a matplotlib non-interactive backend so plotting tests run headless
without needing a display, and provides a small synthetic Atlas so tests
never need network access to fetch AAL/CC200 data.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from brain_viewer.atlases import Atlas


@pytest.fixture
def synthetic_atlas() -> Atlas:
    """A tiny 6-region synthetic atlas with arbitrary MNI-like coordinates."""
    labels = [f"Region_{i}" for i in range(1, 7)]
    coords = np.array(
        [
            [-40.0, 20.0, 10.0],
            [40.0, 20.0, 10.0],
            [-40.0, -20.0, 10.0],
            [40.0, -20.0, 10.0],
            [0.0, 30.0, 40.0],
            [0.0, -30.0, 40.0],
        ]
    )
    return Atlas(name="synthetic6", labels=labels, coords=coords)
