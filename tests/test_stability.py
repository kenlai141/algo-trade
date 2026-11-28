"""Task 6: feature stability, redundancy and dimensionality.

PSI is the drift gate that decides whether a feature trained on early data still
describes late data. If psi() were silently NaN or trivially small, every feature
would pass and the walk-forward results would be built on moved distributions.
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
from alpharesearch.feature_stability import (
    cluster_redundant, effective_dimensions, fold_stability, forward_fill_safety,
    ks_drift, psi, vif,
)


@pytest.fixture
def rng():
    return np.random.default_rng(11)


# ----------------------------------------------------------------------- PSI
def test_psi_is_zero_against_itself(rng):
    x = pd.Series(rng.standard_normal(5000))
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_distribution_shift(rng):
    base = pd.Series(rng.standard_normal(5000))
    slight = base + 0.2
    heavy = base + 3.0
    p_slight, p_heavy = psi(base, slight), psi(base, heavy)
    assert 0 < p_slight < p_heavy
    # PSI convention: >0.25 is a material move
    assert p_heavy > 0.25


def test_psi_catches_volatility_expansion(rng):
    base = pd.Series(rng.standard_normal(5000))
    spread = base * 3.0
    assert psi(base, spread) > 0.25


def test_psi_is_nan_or_zero_when_too_thin():
    """A degenerate input must not invent a drift number."""
    v = psi(pd.Series([1.0, 2.0]), pd.Series([3.0, 4.0]))
    assert v != v or v == 0.0  # NaN (refused) or 0, never a confident large value


# ------------------------------------------------------------------------ KS
def test_ks_drift_rejects_a_shifted_sample(rng):
    base = pd.Series(rng.standard_normal(4000))
    stat, p = ks_drift(base, base + 1.0)
    assert stat > 0.2
    assert p < 1e-10
    _, p_same = ks_drift(base, pd.Series(rng.standard_normal(4000)))
    assert p_same > 0.01


# ----------------------------------------------------------------------- VIF
def test_vif_flags_collinear_columns(rng):
    a = pd.Series(rng.standard_normal(2000))
    b = a * 2 + pd.Series(rng.standard_normal(2000)) * 0.01
    c = pd.Series(rng.standard_normal(2000))
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    out = vif(df)
    assert out["a"] > 20 and out["b"] > 20
    assert out["c"] < 5


def test_vif_on_independent_columns(rng):
    df = pd.DataFrame({k: pd.Series(rng.standard_normal(2000)) for k in "xyz"})
    assert (vif(df) < 3).all()


# --------------------------------------------------------------- redundancy
def test_cluster_redundant_collapses_duplicates(rng):
    n = 3000
    a = pd.Series(rng.standard_normal(n))
    lab = pd.Series(rng.standard_normal(n))
    df = pd.DataFrame({"a": a, "a_copy": a * 1.0, "b": pd.Series(rng.standard_normal(n))})
    kept, dropped, tbl = cluster_redundant(df, lab, thresh=0.9)
    assert len(kept) == 2
    assert len(dropped) == 1
    assert dropped[0] in ("a", "a_copy")
    assert not set(kept) & set(dropped)


def test_cluster_redundant_keeps_the_informative_member(rng):
    """The representative must be the one with more signal, not the alphabetical one."""
    n = 4000
    true = pd.Series(rng.standard_normal(n))
    lab = true * 2 + pd.Series(rng.standard_normal(n)) * 0.5
    noisy_a = true + pd.Series(rng.standard_normal(n)) * 3.0
    noisy_b = true + pd.Series(rng.standard_normal(n)) * 0.3
    df = pd.DataFrame({"noisy_a": noisy_a, "noisy_b": noisy_b}, index=range(n))
    kept, dropped, tbl = cluster_redundant(df, lab, thresh=0.5)
    if dropped:  # they clustered
        assert kept == ["noisy_b"]


def test_cluster_redundant_with_no_label_still_returns_a_table(rng):
    df = pd.DataFrame({k: pd.Series(rng.standard_normal(1000)) for k in "ab"})
    kept, dropped, tbl = cluster_redundant(df, None)
    assert len(kept) + len(dropped) == 2


# ------------------------------------------------------------ NaN handling
def test_short_nan_gap_is_filled_but_a_long_one_is_not():
    """The whole point of the max_gap argument: bridge an inter-session break, refuse
    to carry a stale value across a holiday. Returning a filled frame regardless would
    silently manufacture constant features."""
    s = pd.Series(np.arange(200, dtype=float))
    s.iloc[50:54] = np.nan      # 4 bars: within MAX_NAN_FFILL
    s.iloc[100:160] = np.nan    # 60 bars: far beyond it
    out = forward_fill_safety(pd.DataFrame({"x": s}))
    assert out["x"].iloc[50:54].notna().all(), "short session gap should bridge"
    assert out["x"].iloc[120:140].isna().all(), "long gap must stay NaN"


def test_forward_fill_never_invents_data_outside_the_gap():
    s = pd.Series(np.arange(100, dtype=float))
    s.iloc[10:12] = np.nan
    out = forward_fill_safety(pd.DataFrame({"x": s}))
    obs = s.notna()
    assert np.allclose(out["x"][obs], s[obs])


def test_forward_fill_preserves_shape_and_index(feats):
    sub = feats.iloc[:3000]
    out = forward_fill_safety(sub)
    assert out.shape == sub.shape
    assert out.index.equals(sub.index)
    assert out.notna().sum().sum() >= sub.notna().sum().sum()


# ------------------------------------------------------------------ folds
def test_fold_stability_marks_a_drifting_feature(rng):
    n = 12000
    idx = pd.date_range("2025-01-01", periods=n, freq="5min")
    stable = pd.Series(rng.standard_normal(n), index=idx)
    drifting = pd.Series(rng.standard_normal(n) + np.linspace(0, 20, n), index=idx)
    lab = pd.Series(rng.standard_normal(n) * 0.1 + stable * 0.5, index=idx)
    day = pd.Series(np.arange(n) // 240, index=idx)
    folds = [(np.arange(0, 6000), np.arange(6000 + 24 * i, 8000 + 24 * i)) for i in range(4)]
    feat = pd.DataFrame({"stable": stable, "drifting": drifting,
                         "trading_day": day})
    out = fold_stability(feat[["stable", "drifting"]], lab, folds)
    assert set(out["feature"]) == {"stable", "drifting"}
    d = out.set_index("feature")
    assert d.loc["drifting", "psi_max"] > d.loc["stable", "psi_max"]


def test_effective_dimensions_finds_one_bet_written_ten_times(rng):
    n = 4000
    common = pd.Series(rng.standard_normal(n))
    df = pd.DataFrame({f"f{i}": common + rng.standard_normal(n) * 0.02 for i in range(10)})
    out = effective_dimensions(df)
    assert out["n_components_90pct"] <= 3


def test_effective_dimensions_counts_independent_columns(rng):
    n = 4000
    df = pd.DataFrame({f"f{i}": pd.Series(rng.standard_normal(n)) for i in range(10)})
    out = effective_dimensions(df)
    assert out["n_components_90pct"] >= 6


def test_effective_dimensions_on_real_features(feats):
    sub = feats.iloc[:8000].dropna(axis=1)
    out = effective_dimensions(sub)
    n = sub.shape[1]
    assert 0 < out["n_components_90pct"] < n, \
        "95 features that are ~95 independent bets would mean no redundancy at all"
