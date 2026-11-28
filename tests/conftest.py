"""Shared fixtures. The 6 MB CSV is read and prepared exactly once per session."""
import pytest

from alpharesearch.data import prepare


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
