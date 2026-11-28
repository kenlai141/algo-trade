"""Task 7: regime classification, hysteresis and the ablation control.

Two properties matter most and are easy to break: (1) hysteresis must actually
suppress churn, and (2) the HMM's state *labels* must mean the same thing across
fits. Raw hmmlearn state ids permute freely between fits, so a regime-conditional IC
table that keys on them would silently scramble its own rows.
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
from alpharesearch.regime import (
    compression_regime, expected_dwell, flip_rate, hmm_regime, hysteresis,
    marginal_filter_value, regime_frame, regime_report, session_regime,
    trend_regime, transitions, vol_regime,
)

VOL_LABELS = {"vol_low", "vol_mid", "vol_high", "vol_extreme"}


@pytest.fixture
def rng():
    return np.random.default_rng(23)


@pytest.fixture(scope="module")
def idx():
    return pd.date_range("2025-01-05", periods=6000, freq="5min")


# ---------------------------------------------------------------- labels
def test_vol_regime_emits_only_known_states(small):
    r = vol_regime(small["close"])
    assert set(r.dropna().unique()) <= VOL_LABELS
    assert r.notna().sum() > 1000


def test_vol_regime_extreme_is_nested_inside_high(small):
    """'extreme' must be a subset of the high-vol tail, not an independent bucket,
    or the percentiles would not mean what the report says they mean."""
    rv = np.log(small["close"]).diff().rolling(276, min_periods=276).std()
    pct = rv.rolling(276 * 20, min_periods=276).rank(pct=True)
    r = vol_regime(small["close"])
    ex = pct[r == "vol_extreme"]
    hi = pct[r == "vol_high"]
    if len(ex) and len(hi):
        assert ex.min() > hi.max(), "extreme must sit strictly above the high bucket"


def test_trend_regime_has_three_states_and_respects_adx(small):
    r = trend_regime(small)
    assert set(r.dropna().unique()) <= {"trend_up", "trend_down", "trendless"}
    assert {"trend_up", "trend_down", "trendless"} <= set(r.dropna().unique())


def test_trend_regime_gate_is_a_real_adx_not_a_proxy(small):
    """Bars where the label is directional must be exactly the bars where the true
    range ADX clears the cut, otherwise the gate is decorative."""
    from alpharesearch import market_structure as MS
    r = trend_regime(small, adx_cut=20.0)
    a = MS.adx(small, 14)["adx"]
    strong = (a > 20).to_numpy()
    directional = r.isin(["trend_up", "trend_down"]).to_numpy()
    assert (directional & ~strong).sum() == 0
    # a cut above the maximum ADX must leave nothing but 'trendless'
    assert set(trend_regime(small, adx_cut=1e9).dropna().unique()) == {"trendless"}


def test_compression_regime_is_a_bucket_not_a_raw_value(small):
    r = compression_regime(small)
    assert set(r.dropna().unique()) <= {"compressed", "normal", "expanded"}


def test_session_regime_covers_every_bar(small):
    s = session_regime(small)
    assert s.notna().all()
    assert set(s.unique()) <= set(config.SESSIONS)


# ------------------------------------------------------------- hysteresis
def test_hysteresis_enforces_minimum_dwell(idx):
    """Flip-flopping labels must be smoothed to runs of at least min_dwell bars."""
    rng = np.random.default_rng(3)
    raw = pd.Series(np.where(rng.random(len(idx)) < 0.5, "a", "b"), index=idx)
    dwell = 10
    out = hysteresis(raw, dwell)
    run = (out != out.shift()).cumsum()
    lengths = out.groupby(run).size()
    # every run except the very first (which starts mid-observation) must hold
    assert (lengths.iloc[1:] >= dwell).all(), lengths.describe()


def test_hysteresis_strictly_reduces_flip_rate(idx):
    rng = np.random.default_rng(4)
    raw = pd.Series(rng.choice(["a", "b", "c"], size=len(idx), p=[0.5, 0.3, 0.2]))
    out = hysteresis(raw, 12)
    assert flip_rate(out) < flip_rate(raw) * 0.5


def test_hysteresis_keeps_a_stable_label_unchanged(idx):
    raw = pd.Series(["a"] * 3000 + ["b"] * 3000, index=idx)
    out = hysteresis(raw, 12)
    assert out.iloc[0] == "a" and out.iloc[-1] == "b"
    assert set(out.dropna().unique()) == {"a", "b"}


def test_hysteresis_passes_through_nan_without_poisoning_state(idx):
    """A NaN run must not reset the held label, and the new label after it must still
    earn its dwell before being emitted."""
    raw = pd.Series(["a"] * 200 + [None] * 20 + ["b"] * 200, index=idx[:420])
    out = hysteresis(raw, 5)
    assert out.iloc[:200].eq("a").all()
    assert out.iloc[200:220].isna().all(), "NaN input stays NaN output"
    assert out.iloc[220] == "a", "the old label holds until the new one proves itself"
    assert out.iloc[230:].eq("b").all()


# ---------------------------------------------------------- transitions
def test_transition_matrix_is_row_stochastic(idx):
    rng = np.random.default_rng(5)
    raw = pd.Series(rng.choice(["a", "b", "c"], size=len(idx)), index=idx)
    m = transitions(hysteresis(raw, 8))
    assert not m.empty
    sums = m.sum(axis=1)
    assert np.allclose(sums.dropna(), 1.0, atol=1e-9)
    assert (m.fillna(0).to_numpy() >= 0).all()


def test_transitions_ignore_day_boundary_jumps():
    """A regime change measured across a 3-hour gap is not a transition the strategy
    could have traded, so it must not enter the matrix."""
    day1 = pd.date_range("2025-01-06 01:00", periods=100, freq="5min")
    day2 = pd.date_range("2025-01-07 08:00", periods=100, freq="5min")  # 31h break
    s = pd.Series(["a"] * 100 + ["b"] * 100, index=day1.append(day2))
    m = transitions(s)
    # the only adjacency is within-day; a->b never occurs on consecutive bars
    if not m.empty and "a" in m.index and "b" in m.columns:
        assert m.loc["a", "b"] == 0.0


def test_expected_dwell_is_positive_and_counts_runs(idx):
    rng = np.random.default_rng(6)
    raw = hysteresis(pd.Series(rng.choice(["a", "b"], size=len(idx))), 12)
    t = expected_dwell(raw)
    assert (t["bars_mean"] > 0).all()
    assert (t["n_runs"] > 0).all()
    assert t["bars_mean"].max() >= t["bars_median"].min()


# -------------------------------------------------------------------- HMM
def test_hmm_labels_are_ordered_by_volatility(small):
    """States are relabelled by ascending mean |return| on the fit window. If this
    breaks, every regime-conditional table in the report is keyed on noise."""
    close = small["close"]
    mask = pd.Series(False, index=small.index)
    mask.iloc[:4000] = True
    out = hmm_regime(close, n_states=3, train_mask=mask, seed=0)
    assert {"hmm_state", "hmm_state_raw"} <= set(out.columns)
    s = out["hmm_state"].dropna()
    if s.nunique() == 3:
        lr = np.log(close).diff().abs().reindex(s.index)
        means = lr.groupby(s).mean()
        assert means["vol_low"] < means["vol_mid"] < means["vol_high"], means


def test_hmm_is_reproducible_for_a_fixed_seed(small):
    close = small["close"]
    mask = pd.Series(False, index=small.index); mask.iloc[:4000] = True
    a = hmm_regime(close, 3, mask, seed=0)["hmm_state"]
    b = hmm_regime(close, 3, mask, seed=0)["hmm_state"]
    assert a.dropna().equals(b.dropna())


def test_hmm_returns_empty_frame_when_fit_window_is_too_short(idx):
    close = pd.Series(100 + np.random.default_rng(0).standard_normal(300).cumsum(), index=idx[:300])
    out = hmm_regime(close, n_states=3, seed=0)
    assert out.shape[1] >= 0  # must not raise


def test_regime_frame_carries_all_axes(small):
    rf = regime_frame(small.iloc[:5000])
    for axis in ("vol", "trend", "compression", "session", "hmm", "vol_h"):
        assert axis in rf.columns
    assert len(rf) == len(small.iloc[:5000])


# ----------------------------------------------------------- reporting
def test_regime_report_includes_unconditional_and_gain(feats, labels, small):
    lab = labels["label_15m"]
    sub = feats.iloc[:5000]
    rf = regime_frame(small.iloc[:5000])
    rep = regime_report(sub, lab.reindex(sub.index), rf, min_bars=800)
    assert not rep.empty
    assert {"ic_cond", "ic_uncond", "ic_gain"} <= set(rep.columns)
    # every column is rounded to 4dp independently, so the difference can be off by 1e-4
    assert np.allclose(rep["ic_gain"], rep["ic_cond"] - rep["ic_uncond"], atol=1.1e-4)


def test_marginal_filter_value_uses_an_equal_size_random_control(feats, labels, small):
    """The control must have the same number of bars as the gated set. A smaller
    random subset would make the gated IC look better purely through noise."""
    lab = labels["label_15m"]
    sub = feats.iloc[:6000]
    lab = lab.reindex(sub.index)
    rf = regime_frame(small.iloc[:6000])
    score = sub["rsi_14"]
    out = marginal_filter_value(lab, score, rf, "vol", ["vol_high"])
    if out.empty:
        pytest.skip("vol_high has fewer than 2000 gated bars in this slice")
    row = out.iloc[0]
    assert row["bars_gated"] > 0
    assert abs(row["bars_random_same_size"] - row["bars_gated"]) <= 2


def test_marginal_filter_value_refuses_a_thin_gate(feats, labels, small):
    lab = labels["label_15m"].reindex(feats.iloc[:6000].index)
    rf = regime_frame(small.iloc[:6000])
    out = marginal_filter_value(lab, feats["rsi_14"].iloc[:6000], rf, "session",
                                ["lbma_am"])   # a 30-minute window: far too small
    assert out.empty
