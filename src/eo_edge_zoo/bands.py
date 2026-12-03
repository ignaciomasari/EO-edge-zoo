"""Sentinel-2 band names and reordering. Pure Python (no torch import)."""
from collections.abc import Sequence

# SSL4EO-S12 band order (torchgeo _sentinel2_toa_bands): the input order S2 SSL weights expect
S2_SSL_ORDER = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
RGB = ("B04", "B03", "B02")


def band_index(src_names: Sequence[str], wanted: Sequence[str]) -> list[int]:
    """Indices into `src_names` that select bands in `wanted` order. Raises if any wanted band is missing."""
    if missing := set(wanted) - set(src_names):
        raise ValueError(f"missing bands: {sorted(missing)}")
    return [list(src_names).index(band) for band in wanted]
