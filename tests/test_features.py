import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
from alpharesearch.features import (FAMILY, FEATURE_SPECS, SPECS, build_features,
                                    adx, rsi, supertrend)


# ------------------------------------------------------------------ registry
def test_specs_and_family_agree():
    assert set(FEATURE_SPECS) == set(FAMILY) == set(SPECS)
    assert len(SPECS) >= 90


def test_every_spec_has_a_formula_and_family():
    assert all(f and d for f, d in SPECS.values())


def test_families_present():
    assert set(FAMILY.values()) == {"trend", "momentum", "mean_reversion",
                                    "volatility", "microstructure", "structure",
                                    "session"}


# ------------------------------------------------------------------- output
def test_index_contract(bars, feats):
    assert len(feats) == len(bars)
    assert feats.index.equals(bars.index)


def test_column_set_is_exactly_the_registry(feats):
    assert list(feats.columns) == list(SPECS)


def test_no_duplicate_or_constant_columns(feats):
    f = feats.iloc[3000:]
    assert not f.T.duplicated().any()
    nun = f.nunique()
    assert (nun == 1).sum() <= 1, f"constant features: {list(nun[nun == 1])}"


def test_all_finite_after_warmup(feats):
    """A feature that is NaN for the whole sample is a silent no-op, usually a
    window that never fills or a map on the wrong key."""
    core = feats.iloc[3000:]
    dead = [c for c in core.columns if core[c].isna().all()]
    assert not dead, f"permanently-NaN features: {dead}"


def test_no_inf_values(feats):
    vals = feats.to_numpy(dtype=float)
    assert not np.isinf(vals[~np.isnan(vals)]).any(), "inf present"


def test_missing_required_column_raises(small):
    with pytest.raises(ValueError, match="trading_day"):
        build_features(small.drop(columns=["trading_day"]))


# ------------------------------------------------------- EMA250 displacement
# Hypothesis: trade the *shape* of forward return vs signed distance from a 250-period
# M5 EMA (follow trend when near, fade when stretched). Both legs need these two columns.
def test_ema250_features_declared():
    assert "dist_ema_250_atr" in SPECS
    assert "ema250_slope" in SPECS


def test_ema250_features_produced(feats):
    assert "dist_ema_250_atr" in feats.columns
    assert "ema250_slope" in feats.columns


def test_dist_ema_250_sign_matches_price_vs_ema(bars, feats):
    """dist is positive exactly where price sits above the EMA250."""
    from alpharesearch import market_structure as MS
    e250 = bars["close"].ewm(span=250, adjust=False).mean()
    expected = np.sign(bars["close"] - e250)
    got = feats["dist_ema_250_atr"]
    m = got.notna() & expected.notna() & (expected != 0)
    assert np.sign(got[m]).eq(expected[m]).all()


def test_ema250_slope_matches_manual(bars, feats):
    """Recompute (EMA250 - EMA250[-12]) / ATR14 independently and require agreement."""
    from alpharesearch import market_structure as MS
    e250 = bars["close"].ewm(span=250, adjust=False).mean()
    a = MS.atr(bars, 14).replace(0.0, np.nan)
    expected = (e250 - e250.shift(12)) / a
    got = feats["ema250_slope"]
    m = got.notna() & expected.notna()
    assert np.allclose(got[m], expected[m], rtol=0, atol=0)


# ------------------------------------------------------- the central leak test
def test_no_future_information(bars, feats):
    """Mutating only the TAIL of the sample must not move any earlier value.

    The comparison stops `margin` bars before the mutation point: a pivot at bar i
    needs bars i-k..i+k to be decided, so marks inside that band are legitimately
    allowed to change. Everything before it is not.
    """
    f = feats
    cut = 40000
    margin = 20
    mutated = bars.copy()
    for col in ("open", "high", "low", "close"):
        mutated.iloc[cut:, mutated.columns.get_loc(col)] *= 1.5
    f2 = build_features(mutated)
    a = f.iloc[:cut - margin].to_numpy(dtype=float)
    b = f2.iloc[:cut - margin].to_numpy(dtype=float)
    same = np.isclose(a, b, equal_nan=True, rtol=0, atol=0)
    if not same.all():
        bad = f.columns[~same.all(axis=0)]
        raise AssertionError(f"future information reached these features: {list(bad)}")


def test_features_use_only_the_past_of_a_truncated_sample(bars, feats):
    """Building on a truncated history must reproduce the same values as building on
    the full history, up to the truncation point. Complements the mutation test,
    which cannot catch a feature that normalises over the whole sample."""
    cut = 60000
    trunc = build_features(bars.iloc[:cut])
    a = feats.iloc[:cut - 20].to_numpy(dtype=float)
    b = trunc.iloc[:cut - 20].to_numpy(dtype=float)
    assert np.isclose(a, b, equal_nan=True, rtol=0, atol=0).all()


def test_day_mapped_features_are_constant_within_a_day(bars, feats):
    """gap_* are pure day attributes. dist_to_year_high varies because its numerator
    is the live close, so what must be day-constant is its denominator."""
    f = feats
    for col in ("gap_abs", "gap_atr"):
        mask = f[col].notna()
        d = f.loc[mask, col].groupby(bars.loc[mask, "trading_day"]).nunique()
        assert (d <= 1).all(), f"{col} varies inside a trading day"
    mask = f["dist_to_year_high"].notna()
    denom = (bars.loc[mask, "close"] / (1 + f.loc[mask, "dist_to_year_high"])).round(6)
    denom = denom.groupby(bars.loc[mask, "trading_day"]).nunique()
    assert (denom <= 1).all(), "prior-year high is not day-constant"


# ------------------------------------------------------------------ correctness
def test_rsi_bounds_and_direction(small):
    r = rsi(small["close"], 14).dropna()
    assert r.between(0, 100).all()
    up = small["close"].iloc[-1] > small["close"].iloc[-15]
    assert (r.iloc[-1] > 50) == up


def test_adx_range_and_directional_integrity(small):
    a = adx(small, 14).dropna()
    assert (a["adx"] >= 0).all() and (a["adx"] <= 100).all()
    assert (a["plus_di"] >= 0).all() and (a["minus_di"] >= 0).all()


def test_supertrend_is_binary_and_holds_direction(small):
    st = supertrend(small, 10, 3.0)
    assert set(st.unique()) <= {-1.0, 1.0}
    # cumsum of the flip flag ids each constant run; a run must hold one value
    run = (st.diff().fillna(0) != 0).cumsum()
    assert st.groupby(run).nunique().max() == 1


def test_z_close_is_standardised(feats):
    tail = feats["z_close_288"].dropna().iloc[-2000:]
    assert abs(tail.mean()) < 1.0
    assert 0.2 < tail.std() < 5.0


def test_session_dummies_are_one_hot(bars, feats):
    cols = [f"session_{s}" for s in config.SESSION_ORDER]
    assert (feats[cols].sum(axis=1) == 1).all()
    dow = [f"dow_{d}" for d in range(5)]
    assert (feats[dow].sum(axis=1) == bars["dow"].isin(range(5))).all()


def test_round_flags_are_rare(feats):
    assert 0 < feats["is_at_round_50"].mean() < 0.5
    assert feats["is_at_round_100"].mean() < feats["is_at_round_50"].mean()


def test_breakout_distance_bounded_by_window(bars, feats):
    """breakout_dist_h <= 0 unless price made a new 288-bar high."""
    mask = feats["breakout_dist_h"].notna()
    f = feats.loc[mask, "breakout_dist_h"]
    new_high = (bars["close"] >= bars["high"].rolling(288).max().shift(1)).loc[mask]
    assert (f[new_high] >= 0).all()
    assert (f[~new_high] < 0).all()


def test_volatility_estimators_positive(feats):
    for c in ("rv_12", "rv_288", "parkinson_288", "garman_klass_288", "atr_pct"):
        assert (feats[c].dropna() >= 0).all(), c


def test_parkinson_and_gk_agree_with_rv_order(feats):
    """All three estimate the same daily vol, so their medians should be within a
    factor of ~2 of each other. A sign or divisor slip shows up immediately."""
    f = feats.dropna()
    rv = f["rv_288"].median() * np.sqrt(288)
    pk = f["parkinson_288"].median() * np.sqrt(288)
    gk = f["garman_klass_288"].median() * np.sqrt(288)
    assert 0.4 < pk / rv < 2.5
    assert 0.4 < gk / rv < 2.5


def test_mins_to_close_decreases_within_a_day(bars, feats):
    day = bars["trading_day"].iloc[20000]
    v = feats.loc[bars["trading_day"] == day, "mins_to_close"]
    assert v.is_monotonic_decreasing


def test_no_volume_derived_features(bars):
    """volume is identically zero; nothing may divide by it or rank on it."""
    assert "volume" not in FEATURE_SPECS
    assert not [k for k, v in SPECS.items() if "volume" in v[1].lower()
                and "zero" not in v[1].lower()]
