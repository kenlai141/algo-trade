"""State construction: feature row + agent-internal scalars → observation vector."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as rl_config

BARS_PER_DAY = rl_config.BARS_PER_DAY


def build_state(
    features: pd.Series,
    position: int,
    bars_held: int,
    bars_left: int,
) -> np.ndarray:
    """Concatenate feature row + agent-state scalars into observation vector.

    Args:
        features: one row (bar t) from features_stationary, already NaN-filled.
        position: -1 / 0 / +1 current contract held.
        bars_held: bars since last position change (0 if just entered).
        bars_left: bars remaining in trading day.

    Returns:
        1-D float64 array of shape (n_features + n_extras,)
    """
    feat_vec = features.to_numpy(dtype=np.float64)
    extras = []
    if rl_config.ADD_POSITION:
        extras.append(float(position))
    if rl_config.ADD_BARS_HELD:
        extras.append(bars_held / BARS_PER_DAY)
    if rl_config.ADD_BARS_LEFT:
        extras.append(bars_left / BARS_PER_DAY)
    if extras:
        return np.concatenate([feat_vec, np.asarray(extras, dtype=np.float64)])
    return feat_vec
