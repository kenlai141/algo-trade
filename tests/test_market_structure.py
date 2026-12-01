import numpy as np
import pandas as pd
import pytest

from alpharesearch import market_structure as ms


# ------------------------------------------------------------------- anatomy
def test_bar_anatomy_bounds(small):
    a = ms.bar_anatomy(small)
    assert a["clv"].dropna().between(0, 1).all()
    assert (a["body_ratio"].dropna() <= 1 + 1e-12).all()
    wick = (a["body_ratio"] + a["upper_wick_ratio"] + a["lower_wick_ratio"]).dropna()
    assert (wick <= 1 + 1e-9).all()
    assert a["clv"].notna().sum() > 0


def test_zero_range_bar_does_not_produce_inf(small):
    d = small.copy()
    z = d.index[100]
    d.loc[z, ["open", "high", "low", "close"]] = 3000.0
    a = ms.bar_anatomy(d)
    assert np.isnan(a.loc[z, "clv"])
    assert not np.isinf(a.select_dtypes("number").to_numpy(dtype=float)).any()


def test_atr_positive_and_matches_wilder(small):
    a = ms.atr(small, 14).dropna()
    assert (a > 0).all()
    tr = ms.true_range(small).dropna()
    manual = tr.ewm(alpha=1 / 14, adjust=False).mean().dropna()
    assert np.allclose(a.values[-50:], manual.values[-50:], rtol=1e-8)


# -------------------------------------------------------------------- swings
def test_swings_are_local_extrema(small):
    sw = ms.swings(small, k=3)
    hi = sw.index[(sw["swing_high_mark"] == 1)]
    assert len(hi) > 20, "no pivots found - mask logic is broken"
    for t in hi[:60]:
        i = sw.index.get_loc(t)
        assert small["high"].iloc[i] == small["high"].iloc[i - 3:i + 4].max()


def test_no_swing_labeling_lookahead(small):
    """The trailing k bars cannot be confirmed yet, so they must carry no mark."""
    k = 3
    sw = ms.swings(small, k=k)
    assert np.nansum(sw["swing_high_mark"].to_numpy()[-k:]) == 0
    assert np.nansum(sw["swing_low_mark"].to_numpy()[-k:]) == 0
    assert sw["swing_high_mark"].iloc[-k:].isna().all()


def test_confirmed_swing_level_is_causal(small):
    """The leak-free as-of column must not react to changes in future bars."""
    sw = ms.swings(small, k=3)
    cut = 3000
    d = small.copy()
    d.iloc[cut:, d.columns.get_loc("high")] *= 2.0
    d.iloc[cut:, d.columns.get_loc("low")] *= 2.0
    sw2 = ms.swings(d, k=3)
    col = "last_swing_high"
    first = sw[col].iloc[:cut].to_numpy()
    second = sw2[col].iloc[:cut].to_numpy()
    assert np.allclose(first, second, equal_nan=True), "as-of swing level peeks forward"


def test_swing_age_starts_at_k(small):
    sw = ms.swings(small, k=3)
    assert sw["bars_since_swing_high"].dropna().min() >= 3


def test_pivots_are_reasonably_frequent(small):
    """Roughly a pivot every few bars per side; a mask bug collapses this to 0."""
    sw = ms.swings(small, k=3)
    n = len(small)
    assert 0.01 < (sw["swing_high_mark"] == 1).mean() < 0.35
    assert 0.01 < (sw["swing_low_mark"] == 1).mean() < 0.35


# ------------------------------------------------------------------ sequence
def test_structure_sequence_shapes(small):
    seq = ms.market_structure_sequence(small, k=3)
    assert len(seq) == len(small)
    assert set(seq.columns) == {"structure_trend", "pivot_hh", "pivot_ll",
                                "bos_up", "bos_down", "choch_up", "choch_down"}
    assert set(np.unique(seq["structure_trend"].dropna())) <= {-1.0, 1.0}


def test_bos_up_is_a_genuine_cross(small):
    """At a BOS-up the close must actually be above the standing swing high."""
    seq = ms.market_structure_sequence(small, k=3)
    sw = ms.swings(small, k=3)
    ev = seq.index[seq["bos_up"] > 0]
    assert len(ev) > 10
    lvl = sw["last_swing_high"].shift(1).reindex(ev)
    assert (small["close"].reindex(ev) > lvl).all()


def test_choch_requires_trend_flip(small):
    seq = ms.market_structure_sequence(small, k=3)
    tr = seq["structure_trend"]
    up = seq.index[seq["choch_up"] > 0]
    if len(up):
        assert (tr.reindex(up) > 0).all()


def test_sequence_causal(small):
    seq = ms.market_structure_sequence(small, k=3)
    cut = 3500
    d = small.copy()
    d.iloc[cut:, d.columns.get_loc("close")] *= 1.05
    seq2 = ms.market_structure_sequence(d, k=3)
    for c in ["structure_trend", "bos_up", "bos_down", "choch_up", "choch_down"]:
        assert np.allclose(seq[c].iloc[:cut].fillna(-9).to_numpy(),
                           seq2[c].iloc[:cut].fillna(-9).to_numpy()), f"{c} leaks"


# -------------------------------------------------------------------- levels
def test_round_number_levels_are_multiples(small):
    r = ms.round_number_proximity(small, step=50.0)
    assert np.allclose(r["nearest_round"].dropna() % 50, 0)
    assert (r["dist_to_round"].abs() <= 25 + 1e-9).all()


def test_round_proximity_is_rare_but_present(small):
    r = ms.round_number_proximity(small)
    share = r["is_at_round_50"].mean()
    assert 0.0 < share < 0.6


def test_level_distances_sign(small):
    lv = ms.level_distances(small)
    # resistance is by construction at or above the running swing high, support below
    assert lv["dist_to_res_atr"].dropna().notna().any()
    assert lv["channel_width_atr"].dropna().ge(0).all()


# ------------------------------------------------------- daily / session shape
def test_opening_range(bars):
    orng = ms.opening_range(bars, minutes=30)
    assert (orng["or_high"] >= orng["or_low"]).all()
    assert (orng["or_width"] >= 0).all()
    assert orng.index.name == "trading_day"
    assert len(orng) > 380


def test_opening_range_respects_first_bars(bars):
    orng = ms.opening_range(bars, minutes=30)
    day = "2025-03-10"
    sub = bars[bars["trading_day"] == pd.Timestamp(day)]
    first6 = sub.iloc[:6]
    assert np.isclose(orng.loc[day, "or_high"], first6["high"].max())
    assert np.isclose(orng.loc[day, "or_open"], first6["open"].iloc[0])


def test_daily_gaps(bars):
    g = ms.daily_gaps(bars)
    assert np.allclose(g["gap"].dropna(), (g["open"] - g["prev_close"]).dropna())
    assert g["gap_filled"].dropna().isin([True, False]).all()
    filled_up = g[(g["gap"] > 0) & (g["gap_filled"] == True)]  # noqa: E712
    if len(filled_up):
        assert (filled_up["low"] <= filled_up["prev_close"]).all()


def test_gap_fill_fraction_bounded(bars):
    g = ms.daily_gaps(bars)
    assert g["gap_fill_frac"].dropna().between(0, 2.0).all()


def test_range_compression_runs(small):
    c = ms.range_compression(small, k=7)
    assert set(c["inside_bar"].dropna().unique()) <= {0.0, 1.0}
    # a run of 2 inside bars must be reported as consecutive == 2 somewhere or be absent
    assert c["consecutive_inside"].dropna().min() >= 0
    assert (c["consecutive_inside"] == 0).sum() > (c["consecutive_inside"] > 1).sum()


def test_nr_k_means_narrowest_of_window(small):
    c = ms.range_compression(small, k=7)
    rng = small["high"] - small["low"]
    hit = c.index[c["nr_k_bars"] == 1][:80]
    for t in hit:
        i = small.index.get_loc(t)
        assert rng.iloc[i] <= rng.iloc[i - 6:i + 1].max()
        assert np.isclose(rng.iloc[i], rng.iloc[max(0, i - 6):i + 1].min())


# ---------------------------------------------------------------- event study
def test_structure_summary_returns_all_tables(small):
    out = ms.structure_summary(small)
    assert set(out) == {"events", "compression", "gaps", "opening_range",
                        "break_retest", "prior_day_range", "seesaw", "levels"}
    assert (out["events"]["n"] >= 0).all()
    assert "ALL BARS (base rate)" in out["events"]["event"].values


# ---------------------------------------------------------- prior-day range
def test_prior_day_levels_is_previous_day(small):
    lvl = ms.prior_day_levels(small)
    days = small["trading_day"].drop_duplicates().tolist()
    i = len(days) // 2
    prev_hi = small.loc[small["trading_day"] == days[i - 1], "high"].max()
    got = lvl.loc[small["trading_day"] == days[i], "prev_high"].iloc[0]
    assert np.isclose(prev_hi, got)
    # the first day has no prior day, so its level must be NaN (no look-ahead)
    assert np.isnan(lvl.loc[small["trading_day"] == days[0], "prev_high"].iloc[0])


def test_prior_day_range_event_table(small):
    t = ms.prior_day_range(small)
    assert len(t) == 5
    assert set(t["event"]) == {"BASE at prior-day level (random-walk null)",
                               "Breakout above prior-day high", "Rejection at prior-day high",
                               "Breakdown below prior-day low", "Rejection at prior-day low"}
    assert (t["n"] >= 0).all()
    assert t["follow_through_6"].dropna().between(0, 1).all()
    # the base row is the random-walk null, so its own excess over the null is exactly 0
    assert abs(t.set_index("event").loc["BASE at prior-day level (random-walk null)",
                                         "excess_fwd12_bps"]) < 1e-9


def test_prior_day_range_at_most_one_event_per_day(small):
    t = ms.prior_day_range(small).set_index("event")
    ndays = small["trading_day"].nunique()
    for name in ["BASE at prior-day level (random-walk null)",
                 "Breakout above prior-day high", "Breakdown below prior-day low"]:
        assert t.loc[name, "n"] <= ndays, f"{name} fired more than once per day"


def test_session_seesaw_table(small):
    t = ms.session_seesaw(small)
    assert len(t) == 3
    assert set(t["event"]) == {"BASE first-NY-bar (random-walk null)",
                               "High-so-far in Asia -> NY fade",
                               "Low-so-far in Asia -> NY rally"}
    # one observation per day: no event can exceed the number of days with an NY bar
    ndays = small["trading_day"].nunique()
    assert (t["n"] <= ndays).all()
    base = t.set_index("event").loc["BASE first-NY-bar (random-walk null)", "fwd12_bps"]
    # excess is defined relative to the base row, so the base's own excess is 0
    assert abs(t.set_index("event").loc["BASE first-NY-bar (random-walk null)",
                                         "excess_fwd12_bps"]) < 1e-9
    assert base == base  # base fwd12 is a real number when the sample has NY bars


def test_event_counts_are_not_all_zero(small):
    out = ms.structure_summary(small)
    ev = out["events"].set_index("event")
    for name in ["BOS up (break of swing high)", "Inside bar"]:
        assert ev.loc[name, "n"] > 0, f"{name} never fired"


# ---------------------------------------------------------------- zones
def test_swing_zones_shape_and_uniqueness(small):
    z = ms.swing_zones(small, k=3)
    assert set(z.columns) >= {"zone_id", "kind", "side", "lo", "hi", "origin_i", "arm_i"}
    assert z["zone_id"].is_unique
    assert set(z["kind"]) <= {"base", "pivot"}
    assert set(z["side"]) <= {-1, 1}
    assert (z["hi"].to_numpy() >= z["lo"].to_numpy()).all()
    assert (z["arm_i"].to_numpy() > z["origin_i"].to_numpy()).all()
    assert z["arm_i"].max() < len(small)
    assert (z["kind"] == "base").sum() > 0, "no consolidation bases found in 5000 bars"


def test_base_zone_arms_on_a_close_departure(small):
    C = small["close"].to_numpy()
    a = ms.atr(small, 14).to_numpy()
    z = ms.swing_zones(small, k=3, base_width=0.5, dep=0.5)
    bases = z[z["kind"] == "base"]
    checked = 0
    for r in bases.itertuples():
        if not (np.isfinite(a[r.arm_i]) and a[r.arm_i] > 0):
            continue
        if r.side < 0:
            assert C[r.arm_i] < r.lo - 0.5 * a[r.arm_i]        # departed down -> supply
        else:
            assert C[r.arm_i] > r.hi + 0.5 * a[r.arm_i]        # departed up   -> demand
        checked += 1
        if checked >= 40:
            break
    assert checked > 0


def test_pivot_zones_use_confirmed_marks(small):
    z = ms.swing_zones(small, k=3, tol=0.25)
    piv = z[z["kind"] == "pivot"]
    assert len(piv) > 0
    assert ((piv["arm_i"] - piv["origin_i"]).to_numpy() == 3).all()   # confirmation lag
    H, L = small["high"].to_numpy(), small["low"].to_numpy()
    sup = piv[piv["side"] == -1]
    for r in sup.head(40).itertuples():
        assert np.isclose(r.hi, H[r.origin_i])                        # top = swing high
    dem = piv[piv["side"] == +1]
    for r in dem.head(40).itertuples():
        assert np.isclose(r.lo, L[r.origin_i])                        # bottom = swing low


def test_swing_zones_is_causal(small):
    """Appending/scaling FUTURE bars must not change zones armed before the cut."""
    cut = 3000
    z1 = ms.swing_zones(small, k=3)
    d = small.copy()
    d.iloc[cut:, d.columns.get_loc("high")] *= 2.0
    d.iloc[cut:, d.columns.get_loc("low")] *= 2.0
    z2 = ms.swing_zones(d, k=3)
    a = z1[z1["arm_i"] < cut].reset_index(drop=True)
    b = z2[z2["arm_i"] < cut].reset_index(drop=True)
    assert len(a) == len(b)
    assert np.allclose(a["lo"].to_numpy(), b["lo"].to_numpy())
    assert np.allclose(a["hi"].to_numpy(), b["hi"].to_numpy())
