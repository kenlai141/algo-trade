import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
from alpharesearch.features import (FAMILY, FEATURE_SPECS, SPECS, build_features,
                                    adx, realized_vol, rsi, supertrend,
                                    _c2c_return, _rolling_ar2)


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


# ------------------------------------------------------------- gap-masked returns
# A halt/weekend bar in the XAUUSD feed spans 65 min to ~2 days of real price
# movement inside a nominal 5-min slot. Every rolling return feature is
# contaminated by that compressed outlier; _c2c_return zeroes it.
def test_c2c_return_zeroes_halt_bar():
    idx = pd.to_datetime(["2026-01-05 06:00", "2026-01-05 06:05",
                          "2026-01-05 07:10",   # 65-min halt gap
                          "2026-01-05 07:15",
                          "2026-01-08 06:00"])  # 3-day weekend gap
    close = pd.Series([2500.00, 2500.10, 2505.20, 2505.30, 2520.00], index=idx)
    r = _c2c_return(close)
    assert np.isnan(r.iloc[0])                              # no prior bar
    assert abs(r.iloc[1] - np.log(2500.10 / 2500.00)) < 1e-9  # normal 5-min
    assert r.iloc[2] == 0.0                                 # halt gap -> zeroed
    assert abs(r.iloc[3] - np.log(2505.30 / 2505.20)) < 1e-9  # normal
    assert r.iloc[4] == 0.0                                 # weekend gap -> zeroed


def test_c2c_return_no_effect_on_contiguous_sample():
    """Where every index step is exactly 5 min, _c2c_return must equal log(close).diff()."""
    idx = pd.date_range("2026-01-05", periods=500, freq="5min")
    c = pd.Series(2500.0 + np.cumsum(np.random.default_rng(0).normal(size=500)),
                  index=idx)
    r = _c2c_return(c)
    assert np.allclose(r.dropna(), np.log(c).diff().dropna())


def test_realized_vol_zeroes_halt_contribution():
    """A halt bar (index step > 5 min) with a huge price jump must not leak
    its jump into the rolling return std."""
    # Two contiguous 5-min chunks separated by a 65-min halt at position 100
    idx = pd.DatetimeIndex(list(pd.date_range("2026-01-05 06:00", periods=100, freq="5min"))
                           + list(pd.date_range("2026-01-05 15:20", periods=100, freq="5min")))
    close = pd.Series(2500.0, index=idx)
    # jump 100 USD exactly at the halt-crossing bar, then flat again
    close.iloc[100:] = 2600.0
    rv = realized_vol(close, 12).iloc[100:].dropna()
    raw = np.log(close).diff().rolling(12).std().iloc[100:].dropna()
    # With masking, the halt bar contributes 0 to every window -> rv stays 0.
    assert (rv < 1e-9).all(), f"gap bar leaked into rv: max={rv.max()}"
    # Without masking (the previous behaviour), the 100 USD jump appears in rv.
    assert (raw > 1e-3).any(), "raw baseline should show the halt spike"


# ------------------------------------------------------------- AR structure
AR_FEATURES = ["ar_phi_1_72", "ar_phi_2_72", "ar_innov_z_72",
               "ar_phi_1_144", "ar_phi_2_144", "ar_innov_z_144"]


def test_ar_features_declared_in_specs():
    for name in AR_FEATURES:
        assert name in SPECS, f"{name} missing from SPECS"
        assert FAMILY[name] == "mean_reversion"


def test_ar_features_produced(feats):
    for name in AR_FEATURES:
        assert name in feats.columns
        assert feats[name].notna().sum() > 1000, f"{name} is nearly all-NaN"


def test_ar_phi_matches_manual_ols():
    """The closed-form rolling AR(2) must match a direct np.linalg.lstsq fit
    with intercept on the same trailing window."""
    rng = np.random.default_rng(42)
    y = pd.Series(rng.normal(size=600),
                  index=pd.date_range("2026-01-05", periods=600, freq="5min"))
    phi1, phi2, _ = _rolling_ar2(y, 72)
    t = 500
    W = 72
    targets = y.iloc[t - W + 1:t + 1].to_numpy()
    X = np.column_stack([
        y.iloc[t - W:t].to_numpy(),        # y_{k-1}
        y.iloc[t - W - 1:t - 1].to_numpy() # y_{k-2}
    ])
    Xd = np.column_stack([np.ones(W), X])
    beta, *_ = np.linalg.lstsq(Xd, targets, rcond=None)
    _, a1, a2 = beta
    assert abs(a1 - phi1.iloc[t]) < 1e-6, f"phi1 {phi1.iloc[t]} vs OLS {a1}"
    assert abs(a2 - phi2.iloc[t]) < 1e-6, f"phi2 {phi2.iloc[t]} vs OLS {a2}"


def test_ar_degenerate_window_returns_nan():
    """A constant series produces a singular X'X -> phi and e must be NaN,
    never a huge number or an exception."""
    idx = pd.date_range("2026-01-05", periods=500, freq="5min")
    y = pd.Series(1.0, index=idx)
    phi1, phi2, e = _rolling_ar2(y, 72)
    tail = slice(-100, None)
    assert np.isnan(phi1.iloc[tail]).all()
    assert np.isnan(phi2.iloc[tail]).all()
    assert np.isnan(e.iloc[tail]).all()


def test_ar_innov_z_is_standardized(feats):
    """Over a healthy tail window, ar_innov_z should be roughly N(0, 1).
    The upper bound is loose because kurtosis of M5 gold returns > 3."""
    for W in (72, 144):
        s = feats[f"ar_innov_z_{W}"].dropna().iloc[-5000:]
        assert abs(s.mean()) < 0.5, f"ar_innov_z_{W} mean={s.mean()}"
        assert 0.3 < s.std() < 3.0, f"ar_innov_z_{W} std={s.std()}"


def test_ar_phi_stays_in_plausible_range(feats):
    """AR(2) coefficients outside the stationarity triangle would indicate
    a numerical blow-up, not real data."""
    for W in (72, 144):
        p1 = feats[f"ar_phi_1_{W}"].dropna()
        p2 = feats[f"ar_phi_2_{W}"].dropna()
        assert p1.abs().max() < 2.5, f"ar_phi_1_{W} max={p1.abs().max()}"
        assert p2.abs().max() < 2.5, f"ar_phi_2_{W} max={p2.abs().max()}"


def test_ar_innov_z_has_no_extreme_spikes_at_gap_bars(bars, feats):
    """The core reason for the gap fix: Monday-open and halt-open bars must
    not produce extreme z in ar_innov_z. Prior to the fix these were the
    biggest values in the column purely from the multi-hour return."""
    delta = bars.index.to_series().diff()
    gap = (delta > pd.Timedelta(minutes=5))
    for W in (72, 144):
        z = feats[f"ar_innov_z_{W}"]
        # at a gap bar r_t is 0, so the innovation is small relative to sigma_e;
        # a value much larger than a few sigma signals the mask didn't take
        assert z[gap].abs().dropna().quantile(0.99) < 8.0, (
            f"ar_innov_z_{W} spikes at gap bars: "
            f"p99={z[gap].abs().dropna().quantile(0.99)}")
