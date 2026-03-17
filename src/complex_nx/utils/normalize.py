import math
import numpy as np


def _normalize_values(values: np.ndarray, out_min: float, out_max: float) -> np.ndarray:
    """Linearly map a 1D array to [out_min, out_max]."""
    if values.size == 0:
        return np.array([])
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if math.isclose(vmin, vmax):
        return np.full_like(values, (out_min + out_max) / 2.0)
    norm = (values - vmin) / (vmax - vmin)
    return out_min + norm * (out_max - out_min)


def _normalize_0_1(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array to [0, 1]."""
    if values.size == 0:
        return np.array([])
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if math.isclose(vmin, vmax):
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)
