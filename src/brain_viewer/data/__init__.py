"""Pre-computed atlas coordinate data bundled with brain_viewer.

Contains ``aal116_coords.npz`` and ``cc200_coords.npz`` -- the derived
region labels + MNI centroid coordinates for the AAL116 and CC200 atlases,
respectively. Shipping these pre-computed files means ``get_atlas()`` does
not need network access to fetch/derive atlas data in the common case; see
``brain_viewer.atlases._load_bundled``.
"""
