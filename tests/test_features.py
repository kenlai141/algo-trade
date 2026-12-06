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


# ------------------------------------------------- prior-day range levels (spec §2)
# The GBT prior-level study trades the *previous trading day's* high and low, which until now
# existed only inside study scripts (asia_breakout_fade_study.add_prev_day_levels) and never
# reached the model. `breakout_dist_h` is a rolling 288-bar extreme - a different object. These
# six features register the levels as first-class columns. Declarations first: the membership
# assertion is the RED signal that separates "not registered" from "computed wrong", and the
# central leak tests iterate the whole registry, so causality is covered for free once the
# columns exist.
PREV_LEVEL_FEATURES = ("dist_prev_high_atr", "dist_prev_low_atr",
                       "broke_prev_high_today", "broke_prev_low_today",
                       "prev_high_break_progress", "prev_range_atr")


def _prev_levels(bars):
    """Independent reference construction: the *previous* day's extremes, mapped onto
    every bar of the following day. Shifted at day level, so a day can never see its own
    or a future extreme."""
    g = bars.groupby("trading_day", sort=True)
    daily = pd.DataFrame({"hi": g["high"].max(), "lo": g["low"].min()}).shift(1)
    return (bars["trading_day"].map(daily["hi"]),
            bars["trading_day"].map(daily["lo"]))


def test_prev_level_features_declared():
    missing = [c for c in PREV_LEVEL_FEATURES if c not in SPECS]
    assert not missing, f"prior-level features not registered in SPECS: {missing}"


def test_prev_level_features_produced(feats):
    missing = [c for c in PREV_LEVEL_FEATURES if c not in feats.columns]
    assert not missing, f"declared but not produced by build_features: {missing}"


def test_dist_prev_high_matches_manual(bars, feats):
    """(prev_high - close) / ATR14, recomputed independently. The sign convention is the
    whole point: positive means room left below yesterday's ceiling, non-positive means
    the level has been taken."""
    from alpharesearch import market_structure as MS
    ph, _ = _prev_levels(bars)
    a = MS.atr(bars, 14).replace(0.0, np.nan)
    expected = (ph - bars["close"]) / a
    got = feats["dist_prev_high_atr"]
    m = got.notna() & expected.notna()
    assert m.sum() > 1000, "almost nothing computed - check the day map key"
    assert np.isclose(got[m], expected[m], rtol=0, atol=0).all()
    assert np.sign(got[m & (got != 0)]) \
        .equals(np.sign(expected[m & (got != 0)]))


def test_dist_prev_low_matches_manual_and_sign(bars, feats):
    """Mirror of the high side: positive above yesterday's floor, non-positive once taken."""
    from alpharesearch import market_structure as MS
    _, pl = _prev_levels(bars)
    a = MS.atr(bars, 14).replace(0.0, np.nan)
    expected = (bars["close"] - pl) / a
    got = feats["dist_prev_low_atr"]
    m = got.notna() & expected.notna()
    assert np.isclose(got[m], expected[m], rtol=0, atol=0).all()
    # where the flag says the low is taken, the close must actually be at/below the level
    taken = m & (got <= 0)
    assert (bars.loc[taken, "close"] <= pl[taken]).all()


def test_broke_prev_high_is_latching_within_day(bars, feats):
    """Binary and one-way: once today's running high has taken yesterday's, the flag stays
    set for the rest of the day. A flag that could switch back off would let a strategy
    re-trade a break that already happened - and a non-causal cummax would set it early."""
    ph, _ = _prev_levels(bars)
    got = feats["broke_prev_high_today"]
    assert set(got.dropna().unique()) <= {0.0, 1.0}
    expected = (bars.groupby("trading_day")["high"].cummax() > ph).astype(float)
    m = got.notna() & ph.notna()
    assert got[m].eq(expected[m]).all(), "flag is not the running intraday take-out"
    # diff *within* each day: a plain diff would compare a day's first bar against
    # yesterday's last and report the legitimate overnight reset as a violation
    d = got.groupby(bars["trading_day"]).diff()[m]
    assert (d.dropna() >= 0).all(), "flag went back to 0 inside a trading day"


def test_broke_prev_low_is_latching_within_day(bars, feats):
    pl = _prev_levels(bars)[1]
    got = feats["broke_prev_low_today"]
    assert set(got.dropna().unique()) <= {0.0, 1.0}
    expected = (bars.groupby("trading_day")["low"].cummin() < pl).astype(float)
    m = got.notna() & pl.notna()
    assert got[m].eq(expected[m]).all(), "flag is not the running intraday breakdown"
    d = got.groupby(bars["trading_day"]).diff()[m]
    assert (d.dropna() >= 0).all(), "flag went back to 0 inside a trading day"


def test_prev_high_break_progress_declared_and_raw_age_retired(feats):
    """The raw bar-age failed the stationarity gate (NaN on ~60% of bars: everything
    before the day's first break). It is re-encoded as a bounded within-day progress
    and the old column must not survive beside it - two encodings of one signal,
    one of which the model can never see, is registry noise."""
    assert "prev_high_break_progress" in SPECS
    assert "bars_since_prev_high_break" not in SPECS
    assert "bars_since_prev_high_break" not in feats.columns


def test_prev_high_break_progress_is_bounded_zero_to_one(bars, feats):
    got = feats["prev_high_break_progress"]
    v = got.dropna()
    assert len(v) > 1000
    assert (v >= 0.0).all() and (v <= 1.0).all(), "progress left [0, 1]"


def test_prev_high_break_progress_zero_before_the_break_then_ramps(bars, feats):
    """A day that takes the level: 0 on every bar up to AND including the first
    take-out (age 0 there, the convention the retired raw-age column already
    pinned), strictly increasing after it, and at most 1 by the day's last bar."""
    got = feats["prev_high_break_progress"]
    broke = feats["broke_prev_high_today"] == 1
    ph, _ = _prev_levels(bars)
    for day, idx in bars.groupby("trading_day").groups.items():
        if not broke.loc[idx].any() or ph.loc[idx].isna().any():
            continue
        g, b = got.loc[idx], broke.loc[idx]
        assert (g[~b] == 0.0).all(), f"{day}: progress before the break"
        assert g[b].iloc[0] == 0.0, f"{day}: break bar should age 0"
        post = g[b].iloc[1:]
        assert (post > 0.0).all(), f"{day}: no progress after the break"
        assert post.is_monotonic_increasing, f"{day}: progress fell inside the day"
        assert g.max() <= 1.0, f"{day}: progress exceeded 1"


def test_prev_high_break_progress_unbroken_days_are_all_zero(bars, feats):
    got = feats["prev_high_break_progress"]
    broke = feats["broke_prev_high_today"]
    for day, idx in bars.groupby("trading_day").groups.items():
        if broke.loc[idx].isna().any():
            continue                       # no prior-day level, covered elsewhere
        if not broke.loc[idx].astype(bool).any():
            assert (got.loc[idx] == 0.0).all(), f"{day}: progress without a break"


def test_prev_high_break_progress_steps_uniformly_within_day(bars, feats):
    """One signal, one monotone ramp: inside a day the value never falls, and every
    post-break step equals 1 / bars_in_day (within-day diff, never a cross-day one)."""
    got = feats["prev_high_break_progress"]
    d = got.groupby(bars["trading_day"]).diff()
    m = got.notna() & d.notna()
    assert (d[m] >= -1e-12).all(), "progress fell inside a trading day"
    bid = bars.groupby("trading_day")["bar_of_day"].transform("max") + 1
    steps = d[m & (d > 0) & (got > 0)]
    assert np.allclose(steps, 1.0 / bid[m & (d > 0) & (got > 0)]), \
        "post-break steps are not 1/bars_in_day"


def test_prev_high_break_progress_first_step_follows_the_break_bar(bars, feats):
    """Progress leaves 0 on the bar AFTER the first take-out, so the bar that made
    it step up must itself have high > prev_high - the ramp can never start on a
    bar that did not break the level."""
    got = feats["prev_high_break_progress"]
    ph, _ = _prev_levels(bars)
    broke = feats["broke_prev_high_today"] == 1
    d = got.groupby(bars["trading_day"]).diff()
    first = got.notna() & ph.notna() & broke & (d > 0) & (got > 0)
    assert first.sum() > 1000
    prev_broke = broke.shift(1, fill_value=False).reindex(bars.index, fill_value=False)
    assert prev_broke[first].all(), \
        "progress stepped up on the wrong bar after the break"
    running_max = bars.groupby("trading_day")["high"].cummax()
    assert (running_max[first] > ph[first]).all(), \
        "progress started without the prior high having been taken"


def test_prev_range_atr_level_is_day_constant(bars, feats):
    """Yesterday's width over today's ATR14: the numerator is a pure day attribute, so the
    recovered level must be constant within a day while the ratio varies only through ATR
    (same shape as the dist_to_year_high constancy test). Must be positive whenever defined."""
    from alpharesearch import market_structure as MS
    got = feats["prev_range_atr"]
    a = MS.atr(bars, 14).replace(0.0, np.nan)
    m = got.notna()
    assert (got[m] > 0).all(), "a range width cannot be negative"
    # round before counting: (level / atr) * atr is not bitwise the level, and a
    # raw nunique would report float roundoff as a day-boundary leak
    width = (got * a)[m].round(6)
    n = width.groupby(bars.loc[m, "trading_day"]).nunique()
    assert (n <= 1).all(), "prev-day range level varies inside a trading day"
    ph, pl = _prev_levels(bars)
    expected = (ph - pl) / a
    mm = m & expected.notna()
    assert np.isclose(got[mm], expected[mm], rtol=0, atol=0).all()


# ------------------------------------------------------- indicator velocity (spec §2b)
# A tree model sees one bar per row and cannot difference a series itself, so "the level is being
# closed on" only exists if it is a column. These two add that. They also must not collapse into
# their own level: rsi_14 and rsi_reversion already sit in the registry at correlation -1.0, and a
# velocity column that is just the level in disguise would add dimension without adding information.
VELOCITY_FEATURES = ("dist_prev_high_delta", "rsi_14_delta")


def test_velocity_features_declared():
    missing = [c for c in VELOCITY_FEATURES if c not in SPECS]
    assert not missing, f"velocity features not registered in SPECS: {missing}"


def test_dist_prev_high_delta_is_same_day_six_bar_change(bars, feats):
    """The USD gap to yesterday's high, differenced over 6 bars and divided by ATR once.

    The single denominator matters: differencing the already-normalised distance puts the
    level over two different ATRs, and that normaliser drift dwarfs the price move.
    Also NaN whenever the lookback reaches into yesterday, because the level resets there.
    """
    from alpharesearch import market_structure as MS
    ph, _ = _prev_levels(bars)
    a = MS.atr(bars, 14).replace(0.0, np.nan)
    gap = ph - bars["close"]
    same_day = bars["trading_day"].eq(bars["trading_day"].shift(6))
    expected = ((gap - gap.shift(6)) / a).where(same_day)
    got = feats["dist_prev_high_delta"]
    m = got.notna() & expected.notna()
    assert m.sum() > 1000, "almost nothing computed - check the same-day mask"
    assert np.isclose(got[m], expected[m], rtol=0, atol=0).all()
    # the first six bars of every day must be NaN: their lookback crosses the reset
    d = feats["dist_prev_high_atr"]
    head_of_day = (bars.groupby("trading_day").cumcount() < 6) & d.notna()
    assert got[head_of_day].isna().all(), "delta spans the overnight level reset"


def test_dist_prev_high_delta_is_motion_not_another_level(bars, feats):
    """Falling into the level must shrink the distance, so the delta moves against price.
    Correlated with the ATR-scaled 6-bar move, but never a copy of the level itself."""
    from alpharesearch import market_structure as MS
    got = feats["dist_prev_high_delta"]
    a = MS.atr(bars, 14).replace(0.0, np.nan)
    motion = (-bars["close"].diff(6) / a).reindex(got.index)
    m = got.notna() & motion.notna()
    assert np.corrcoef(got[m], motion[m])[0, 1] > 0.90, \
        "delta is not the speed of approach to the level"
    lvl = feats["dist_prev_high_atr"]
    mm = m & lvl.notna()
    assert abs(np.corrcoef(got[mm], lvl[mm])[0, 1]) < 0.95, \
        "delta is the level in disguise, not a velocity"


def test_dist_prev_high_delta_is_not_atr_drift_in_disguise(bars, feats):
    """The failure this guards: differencing a normalised distance leaves the level divided
    by two different ATRs, a term whose variance swamps the price move it claims to measure.
    If that creeps back in, the column still looks alive but reports volatility, not approach."""
    from alpharesearch import market_structure as MS
    got = feats["dist_prev_high_delta"]
    a = MS.atr(bars, 14).replace(0.0, np.nan)
    drift = (a - a.shift(6)).reindex(got.index)
    m = got.notna() & drift.notna()
    assert abs(np.corrcoef(got[m], drift[m])[0, 1]) < 0.30, \
        "delta tracks ATR drift, not the approach to the level"


def test_rsi_14_delta_is_12_bar_change(bars, feats):
    """rsi_14[t] - rsi_14[t-12]. No same-day mask: RSI is one continuous recursion across
    days, so the lookback crossing a boundary is harmless here."""
    got = feats["rsi_14_delta"]
    expected = feats["rsi_14"] - feats["rsi_14"].shift(12)
    m = got.notna() & expected.notna()
    assert m.sum() > 1000
    assert np.isclose(got[m], expected[m], rtol=0, atol=0).all()
    # RSI lives in [0, 100], so a 12-bar change cannot exceed that range
    assert got.dropna().abs().max() <= 100.0


def test_rsi_14_delta_is_not_the_level_or_the_reversion(feats):
    """The whole reason to add it: it must carry information the level and the (already
    duplicated) rsi_reversion do not."""
    got = feats["rsi_14_delta"]
    for base in ("rsi_14", "rsi_reversion"):
        b = feats[base]
        m = got.notna() & b.notna()
        c = abs(np.corrcoef(got[m], b[m])[0, 1])
        assert c < 0.95, f"rsi_14_delta is just {base} again (|corr|={c:.3f})"
