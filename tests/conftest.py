"""Shared fixtures. The 6 MB CSV is read and prepared exactly once per session."""
import numpy as np
import pandas as pd
import pytest

from alpharesearch.data import prepare


def synth_week_bars(monday, n_days=5, n_bars=12, start_hour=6):
    """Fake M5 bars for `n_days` dates from `monday`, `n_bars` bars per date.

    12 bars/day keeps the frame tiny while still printing five distinct weekday dates,
    which is what the annotator's week-completeness rule counts. `n_days=6` adds the
    Saturday tail the real data has (the Friday session runs into early Saturday HKT).
    """
    idx = pd.DatetimeIndex([])
    for d in range(n_days):
        idx = idx.append(pd.date_range(
            pd.Timestamp(monday) + pd.Timedelta(days=d, hours=start_hour),
            periods=n_bars, freq="5min"))
    px = 100.0 + np.arange(len(idx)) * 0.01
    return pd.DataFrame({"open": px, "high": px + 1.0, "low": px - 1.0,
                         "close": px + 0.5, "volume": 0.0}, index=idx)


@pytest.fixture
def synth_week():
    """Factory form of `synth_week_bars`, for tests that build their own weeks."""
    return synth_week_bars


@pytest.fixture(scope="session")
def bars():
    """Full prepared frame: OHLCV + trading_day + session + bar ordinals."""
    return prepare()


@pytest.fixture(scope="session")
def small(bars):
    """First ~18 trading days. Enough for rolling windows to be populated while
    keeping leak-detection tests fast."""
    return bars.iloc[:5000].copy()


@pytest.fixture(scope="session")
def feats(bars):
    """The full feature frame, built once. build_features costs ~10s."""
    from alpharesearch.features import build_features
    return build_features(bars)


@pytest.fixture(scope="session")
def labels(bars):
    from alpharesearch.data import make_labels
    return make_labels(bars)


@pytest.fixture(scope="session")
def lab(labels):
    """The primary horizon's label column, so no test hard-codes the naming."""
    from alpharesearch import config
    return labels[f"label_{config.PRIMARY_HORIZON}"]
