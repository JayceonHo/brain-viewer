"""Regenerate the pre-computed atlas data bundled with the package
(``src/brain_viewer/data/{aal116,cc200}_coords.npz``).

These files let brain-viewer ship with ready-to-use AAL116/CC200 labels +
MNI centroid coordinates so end users don't need network access. Re-run
this script (which *does* require network access, to fetch the AAL116 and
CC200 atlas volumes) whenever the underlying labeling logic in
``brain_viewer.atlases`` changes -- e.g. after updating how CC200 regions
are given anatomical names.

Usage:
    python scripts/regenerate_bundled_atlas_data.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent.parent / "src" / "brain_viewer" / "data"


def main() -> None:
    from brain_viewer import atlases

    # _load_aal116 / _load_cc200 check the bundled .npz files first and
    # short-circuit if present, so temporarily move them aside to force a
    # from-scratch rebuild using the (possibly updated) labeling logic.
    bundled_paths = [DATA_DIR / f"{name}_coords.npz" for name in ("aal116", "cc200")]
    backups = []
    for path in bundled_paths:
        if path.exists():
            backup = path.with_suffix(path.suffix + ".bak")
            shutil.move(str(path), str(backup))
            backups.append((path, backup))

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_cache = Path(tmp)

            for atlas_name, loader in (
                ("aal116", atlases._load_aal116),
                ("cc200", atlases._load_cc200),
            ):
                print(f"Building {atlas_name} from scratch (network required)...")
                atlas = loader(tmp_cache)
                out_path = DATA_DIR / f"{atlas_name}_coords.npz"
                np.savez(
                    out_path,
                    labels=np.array(atlas.labels, dtype=object),
                    coords=atlas.coords,
                )
                print(f"Wrote {out_path} ({atlas.n_rois} regions)")
    except Exception:
        # Restore the original bundled files on failure so the package
        # isn't left without usable atlas data.
        for path, backup in backups:
            shutil.move(str(backup), str(path))
        raise
    else:
        for _, backup in backups:
            backup.unlink()


if __name__ == "__main__":
    main()
