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
    timestamp: pd.Timestamp | None = None,
) -> np.ndarray:
    """Concatenate feature row + agent-state scalars into observation vector.

    Args:
        features: one row (bar t) from features_stationary, already NaN-filled.
        position: -1 / 0 / +1 current contract held.
        bars_held: bars since last position change (0 if just entered).
        bars_left: bars remaining in trading day.
        timestamp: bar wall-clock timestamp (naive HKT). Required when
            ADD_TIME_OF_DAY is on — encoded cyclically as sin/cos of the day.

    Returns:
        1-D float64 array of shape (n_features + n_extras,)
    """
    if rl_config.ADD_TIME_OF_DAY and timestamp is None:
        raise ValueError(
            "build_state: timestamp is required when ADD_TIME_OF_DAY is enabled"
        )
    feat_vec = features.to_numpy(dtype=np.float64)
    extras = []
    if rl_config.ADD_POSITION:
        extras.append(float(position))
    if rl_config.ADD_BARS_HELD:
        extras.append(bars_held / BARS_PER_DAY)
    if rl_config.ADD_BARS_LEFT:
        extras.append(bars_left / BARS_PER_DAY)
    if rl_config.ADD_TIME_OF_DAY:
        # Cyclic encoding: continuous across the day boundary, lets the MLP
        # learn intraday seasonality (session opens, liquidity pockets).
        tod = timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second
        theta = 2.0 * np.pi * tod / rl_config.TIME_CYCLE_SECONDS
        extras.append(np.sin(theta))
        extras.append(np.cos(theta))
    if extras:
        return np.concatenate([feat_vec, np.asarray(extras, dtype=np.float64)])
    return feat_vec
