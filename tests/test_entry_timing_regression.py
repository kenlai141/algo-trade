"""Tests for the entry-time regression harness (scripts/entry_timing_regression.py).

Pure-function TDD tests. The synthetic bar builder makes clean, self-consistent trading days
(so _day_end_index / bar_from_end / FLAT_BUFFER logic hold) and a long warm-up so ATR(300) and
volpct are populated. Production guards (finite atr/vol, day length) are respected by design.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import entry_timing_regression as R  # noqa: E402


def _synth_bars(n_days=6, per_day=240, seed=0, start="2025-01-06 06:00", daily_drift=0.0):
    """Deterministic synthetic M5 bars: `n_days` trading days of `per_day` bars each. bar_from_end
    counts down inside each day so the day-end / flat-buffer rules are exercised realistically.
    `daily_drift` lifts each day's base level by `k*drift`, so a positive drift makes every day
    break the prior day's high (used to make the breakout adapters fire deterministically)."""
    rng = np.random.default_rng(seed)
    blocks = []
    d0 = pd.Timestamp(start)
    for k in range(n_days):
        day_start = d0 + pd.Timedelta(days=k)
        times = day_start + pd.to_timedelta(np.arange(per_day) * 5, unit="m")
        c = 2600 + daily_drift * k + rng.normal(0, 2.0, per_day).cumsum()
        spread = rng.uniform(0.4, 2.0, per_day)
        blocks.append(pd.DataFrame({
            "open": c,
            "high": c + spread,
            "low": c - spread,
            "close": c + rng.normal(0, 0.4, per_day),
            "trading_day": (times - pd.Timedelta(hours=6)).normalize(),
            "hour": times.hour,
            "bar_from_end": (per_day - 1 - np.arange(per_day)),
        }, index=times))
    bars = pd.concat(blocks)
    bars["session"] = np.where(bars["hour"].between(0, 7), "asia",
                      np.where(bars["hour"].between(13, 16), "ny_am", "london_am"))
    return bars


def _rich_bars(n_days=8, per_day=240, seed=1):
    """Bars decorated so EVERY adapter deterministically fires on the fixture (no vacuous test
    guards). Construction is deliberate:
      * daily_drift makes each day break the prior high -> gbt (all) & h11 (asia) breakouts;
      * volpct forced low (0.1, warm-up NaNs preserved) -> h10's vol<0.40 guard is satisfiable;
      * efficiency_ratio_288 saw-tooths 0.3->0.7 within each day -> one H10 cross-up/day;
      * dist_ema_250_atr saw-tooths per day with NaN at the day's open -> dual-mode position is
        flat at the open and turns active mid-day -> guaranteed EMA250 run head/day."""
    bars = _synth_bars(n_days, per_day, seed, daily_drift=400.0)
    bars = R.add_prev_day_levels(bars)
    bars = R.add_ema100(bars)
    bars = R.add_entry_volpct(bars)
    vp = bars["volpct"]
    bars["volpct"] = np.where(vp.isna(), np.nan, 0.1)   # low but finite past warm-up
    day = bars["trading_day"].to_numpy()
    er = np.empty(len(bars))
    dist = np.empty(len(bars))
    for d in pd.unique(day):
        m = day == d
        er[m] = np.linspace(0.3, 0.7, m.sum())
        dist[m] = np.linspace(-3.5, 3.5, m.sum())
    dist[~bars["trading_day"].duplicated().to_numpy()] = np.nan   # flat position at each day open
    bars["efficiency_ratio_288"] = er
    bars["dist_ema_250_atr"] = dist
    bars["ema250_slope"] = np.linspace(1.0, -1.0, len(bars))
    return bars


def _grid_events(bars, offsets=(40, 100, 160)):
    """Deterministic, ADAPTER-INDEPENDENT setups at fixed intra-day offsets on every day. Used by
    the build_matrix / walk-forward structural tests so they never silently skip when a random
    draw happens to leave an adapter quiet. Alternates side by offset so both directions appear."""
    day = bars["trading_day"].to_numpy()
    rows = []
    for d in pd.unique(day):
        idx = np.flatnonzero(day == d)
        for j, o in enumerate(offsets):
            if o < len(idx):
                rows.append({"day": d, "setup_i": int(idx[o]),
                             "side": 1.0 if j % 2 == 0 else -1.0, "strength": 1.0})
    return pd.DataFrame(rows, columns=["day", "setup_i", "side", "strength"])


# ---------------------------------------------------------------- Task 1: volpct
def test_volpct_bounded_and_warmed():
    bars = R.add_entry_volpct(_synth_bars())
    vp = bars["volpct"]
    assert vp.dropna().between(0.0, 1.0).all()
    assert vp.iloc[: R.VOLPCT_WINDOW - 1].isna().all()
    assert np.isfinite(vp.iloc[-1])


def test_volpct_trailing_only():
    base = R.add_entry_volpct(_synth_bars())
    mutated = _synth_bars()
    mutated.loc[mutated.index[-1], "close"] = mutated["close"].iloc[-1] + 5000.0
    mutated = R.add_entry_volpct(mutated)
    # a mid-series percentile must not change when only the final (future) bar is mutated
    assert base["volpct"].iloc[600] == mutated["volpct"].iloc[600]


# ------------------------------------------------------- Task 2: label_best_entry
def _plateau_bars(si, spike_at=5, spike_top=2620.0, fill=2600.0, risk_atr=5.0):
    """A frame whose day containing `si` has constant open / atr / vol over the legal entry window
    and a single plateau high, so MFE is identical for every candidate -> tie-break must pick the
    earliest legal bar (offset 1)."""
    bars = R.add_entry_volpct(_synth_bars(n_days=4, per_day=240, seed=2))
    de = int(R._day_end_index(bars)[si])
    bars.loc[bars.index[si + 1: de + 1], "open"] = fill
    bars.loc[bars.index[si + 1: de + 1], "high"] = spike_top
    bars.loc[bars.index[si + 1: de + 1], "low"] = fill - 1.0
    bars.loc[bars.index[si: de + 1], "atr300"] = risk_atr
    bars.loc[bars.index[si: de + 1], "volpct"] = 0.5
    return bars, de


def test_label_picks_spike():
    bars = R.add_entry_volpct(_synth_bars(n_days=4, per_day=240, seed=3))
    si = 480 + 20
    de = int(R._day_end_index(bars)[si])
    bars.loc[bars.index[si + 5: de + 1], "high"] = bars["close"].iloc[si] + 999.0
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                         "strength": 1.0}])
    lab = R.label_best_entry(bars, ev, lam=0.0)
    assert len(lab) == 1
    assert lab["best_offset"].iloc[0] >= 1
    assert lab["oracle_mfe_r"].iloc[0] > 1.0


def test_label_tiebreak_earliest():
    si = 480 + 10
    bars, _ = _plateau_bars(si)
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                         "strength": 1.0}])
    lab = R.label_best_entry(bars, ev, lam=0.0)
    # identical MFE across the window -> earliest legal entry, offset 1
    assert int(lab["best_offset"].iloc[0]) == 1
    exp_r = (2620.0 - 2600.0) / (R.RISK_ATR_MULT * 5.0)
    assert lab["oracle_mfe_r"].iloc[0] == round(exp_r, 6) or abs(
        lab["oracle_mfe_r"].iloc[0] - exp_r) < 1e-9


def test_label_vol_penalty_shifts_entry():
    bars = R.add_entry_volpct(_synth_bars(n_days=4, per_day=240, seed=6))
    si = 480 + 10
    de = int(R._day_end_index(bars)[si])
    win = slice(si + 1, de + 1)
    bars.loc[bars.index[win], "open"] = 2600.0
    bars.loc[bars.index[si: de + 1], "atr300"] = 5.0
    # early bar: bigger upside but high vol; late bar: slightly smaller upside, low vol
    bars.loc[bars.index[si + 1: si + 30], "high"] = 2620.0
    bars.loc[bars.index[si + 1: si + 30], "volpct"] = 0.95
    bars.loc[bars.index[si + 30: de + 1], "high"] = 2615.0
    bars.loc[bars.index[si + 30: de + 1], "volpct"] = 0.05
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                         "strength": 1.0}])
    lo = R.label_best_entry(bars, ev, lam=0.0)
    hi = R.label_best_entry(bars, ev, lam=3.0)
    assert lo["best_offset"].iloc[0] < hi["best_offset"].iloc[0]   # penalty pushes to the late low-vol bar
    assert hi["oracle_volpct"].iloc[0] < lo["oracle_volpct"].iloc[0]


def test_label_empty_window_drop():
    bars = R.add_entry_volpct(_synth_bars(n_days=4, per_day=240, seed=4))
    si = 480 + 233        # bar_from_end 6 at si; all candidates fall inside the flat buffer
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                         "strength": 1.0}])
    lab = R.label_best_entry(bars, ev, lam=0.5)
    assert len(lab) == 0


# ------------------------------------------------------- Task 3: setup adapters
def test_adapters_shape_and_dedup():
    bars = _rich_bars()
    for name in ("gbt", "h11", "ema250", "h10", "h12"):
        ev = R.ADAPTERS[name](bars)
        assert list(ev.columns[:4]) == ["day", "setup_i", "side", "strength"], name
        # the fixture is built to fire every adapter -> an empty result is a real regression
        assert len(ev) > 0, f"{name} emitted no events on a fixture built to fire every adapter"
        assert ev["setup_i"].apply(lambda i: 0 <= int(i) < len(bars)).all(), name
        assert set(ev["side"].unique()) <= {-1.0, 1.0}, name
        # one event per (day, side): never a duplicate run head within a day/side
        assert not ev.duplicated(["day", "side"]).any(), name


def test_adapter_h12_one_event_per_day():
    bars = _rich_bars()
    ev = R.ADAPTERS["h12"](bars)
    assert len(ev) > 0
    assert not ev.duplicated("day").any()


def test_adapter_h12_fades_asia_session():
    """H12 must fade the WHOLE Asia-session move. Asia is not adjacent to NY (London sits
    between), so the side is anchored on the day's own Asia extremes, not the bar before NY.
    Independently recompute -sign(Asia last-close - Asia first-close) and pin the adapter to it
    (guards the Critical regression: fading the wrong bar)."""
    bars = _rich_bars()
    ev = R.ADAPTERS["h12"](bars)
    assert len(ev) > 0
    day = bars["trading_day"].to_numpy()
    sess = bars["session"].astype(str).to_numpy()
    c = bars["close"].to_numpy(float)
    first_asia, last_asia = {}, {}
    for i in range(len(c)):
        if sess[i] == "asia":
            first_asia.setdefault(day[i], c[i])
            last_asia[day[i]] = c[i]
    for r in ev.itertuples():
        exp = -np.sign(last_asia[r.day] - first_asia[r.day])
        assert exp != 0
        assert float(r.side) == float(exp), f"day {r.day}: H12 side {r.side} != -sign(Asia move) {exp}"


def test_adapter_ema250_run_heads():
    """The EMA250 adapter keys on the dual-mode position turning non-zero after a flat bar. The
    fixture makes the position flat at each day open, so every emitted setup_i must be a genuine
    run head (pos[si] != 0 while pos[si-1] == 0)."""
    bars = _rich_bars()
    ev = R.ADAPTERS["ema250"](bars)
    assert len(ev) > 0
    assert set(ev["side"].unique()) <= {-1.0, 1.0}
    assert not ev.duplicated(["day", "side"]).any()
    pos = R.dual_mode_position(bars["dist_ema_250_atr"], bars["ema250_slope"], K=2.0).to_numpy(float)
    for i in ev["setup_i"]:
        assert pos[int(i)] != 0 and pos[int(i) - 1] == 0


def test_adapter_events_are_labelable():
    # every adapter's events must survive label_best_entry (produce non-empty labelled rows)
    bars = _rich_bars()
    for name in R.STUDIES:
        ev = R.ADAPTERS[name](bars)
        assert len(ev) > 0, name
        lab = R.label_best_entry(bars, ev, lam=0.5)
        assert set(["best_offset", "oracle_mfe_r", "oracle_volpct"]) <= set(lab.columns), name
        assert len(lab) > 0, f"{name}: no event survived label_best_entry"


# ------------------------------------------------- Task 4: leak-safe build_matrix
def _labeled_events(bars):
    """Deterministic, adapter-independent labeled events (via _grid_events) for the structural
    matrix / walk-forward tests, asserted non-empty so those tests can never silently skip."""
    ev = R.label_best_entry(bars, _grid_events(bars), lam=0.5)
    assert len(ev) > 0
    return ev


def _causal_feats(bars):
    """A strictly backward-looking stand-in for the feature frame, using a real registry column
    name so build_matrix keeps it; lets the test isolate build_matrix's row-si indexing."""
    return pd.DataFrame({"dist_ema_250_atr": bars["close"].rolling(5).sum()}, index=bars.index)


def test_matrix_shapes():
    bars = _rich_bars()
    ev = _labeled_events(bars)
    X, y, pos = R.build_matrix(bars, _causal_feats(bars), ev)
    assert len(X) == len(y) == len(pos) == len(ev)
    assert "setup_i" in X.columns
    assert y.name == "best_offset"


def test_matrix_no_lookahead():
    bars = _rich_bars()
    ev = _labeled_events(bars)
    X1, y1, p1 = R.build_matrix(bars, _causal_feats(bars), ev)
    last_setup = int(ev["setup_i"].max())
    b2 = bars.copy()
    b2.loc[b2.index[last_setup + 1]:, ["high", "low", "close"]] = 1e6
    X2, y2, p2 = R.build_matrix(b2, _causal_feats(b2), ev)
    pd.testing.assert_frame_equal(X1, X2)   # features at rows <= setup unaffected by future bars


# ------------------------------------------- Task 5: purged walk-forward models
def test_walk_forward_disjoint_and_preds():
    bars = _rich_bars(n_days=10)
    ev = _labeled_events(bars)
    assert len(ev) >= 8
    X, y, pos = R.build_matrix(bars, _causal_feats(bars), ev)
    ev_day = bars["trading_day"].to_numpy()[pos]
    preds, folds = R.walk_forward_models(ev_day, X, y, n_folds=2, min_train_days=2,
                                         purge=0, embargo=0, seed=0)
    assert len(preds) == len(ev)
    assert preds.notna().any()
    assert len(folds) >= 1
    for fd in folds:
        assert not (set(fd["train_days"]) & set(fd["test_days"]))   # day-disjoint


def test_event_folds_no_test_in_train():
    ev_day = np.repeat(np.arange(12), 5)      # 12 'days', 5 events each
    folds = list(R._event_folds(ev_day, n_folds=3, min_train_days=3, purge=0, embargo=0))
    assert folds
    for f in folds:
        tr_days = set(ev_day[f["train_pos"]])
        te_days = set(ev_day[f["test_pos"]])
        assert not (tr_days & te_days)


# ------------------------------------------- Task 6: reward-only (no-stop) walker
def test_reward_only_ignores_adverse_dip():
    """The whole point of reward-only: a dip that would stop out a 1R bracket is IRRELEVANT — the
    walker keeps holding to day-end and books the k*1R target when price later runs. Setup sits in
    a warmed-up day so atr300 is finite and there is a full day of bars after it for the walk."""
    bars = R.add_entry_volpct(_synth_bars(n_days=6, per_day=240, seed=7))
    si = 740                                     # day 3: past ATR(300) warm-up, ~200 bars to day end
    de = int(R._day_end_index(bars)[si])
    fill = float(bars["open"].iloc[si + 1])
    risk = R.RISK_ATR_MULT * float(bars["atr300"].iloc[si + 1])
    assert np.isfinite(risk) and risk > 0
    bars.loc[bars.index[si + 1], "low"] = fill - 5 * risk        # deep adverse dip (would stop a bracket)
    bars.loc[bars.index[si + 2:de + 1], "high"] = fill + 3 * risk  # then a run beyond the 2R target
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                        "best_offset": 1.0}])
    tr = R.reward_only_trades(bars, ev, np.array([1.0]), k=2.0)
    assert len(tr) == 1
    assert tr["exit_reason"].iloc[0] == "target"       # reached despite the dip (no stop consulted)
    assert tr["mfe_r"].iloc[0] >= 2.0
    assert tr["entry_i"].iloc[0] == si + 1
    assert tr["ret_net"].iloc[0] > 0                   # gross ~2R still positive after round-turn cost


def test_reward_only_flat_close():
    """No target touch across the day -> exit flat at the day-end close (reward-only never stops
    out); mfe_r reflects only realised upside (here none)."""
    bars = R.add_entry_volpct(_synth_bars(n_days=6, per_day=240, seed=9))
    si = 740
    de = int(R._day_end_index(bars)[si])
    fill = float(bars["open"].iloc[si + 1])
    bars.loc[bars.index[si + 1:de + 1], "high"] = fill      # never any upside beyond entry
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                        "best_offset": 1.0}])
    tr = R.reward_only_trades(bars, ev, np.array([1.0]), k=2.0)
    assert tr["exit_reason"].iloc[0] == "flat_close"
    assert tr["exit_i"].iloc[0] == de
    assert tr["mfe_r"].iloc[0] <= 1e-9


def test_reward_only_drops_nan_offset():
    """Burn-in events (no out-of-sample prediction) carry a NaN offset; they must be dropped
    gracefully, not crash int(round(NaN)). This is exactly what comparators feed the walker."""
    bars = R.add_entry_volpct(_synth_bars(n_days=6, per_day=240, seed=11))
    si = 740
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                        "best_offset": 1.0}])
    tr = R.reward_only_trades(bars, ev, np.array([np.nan]), k=2.0)
    assert len(tr) == 0
    assert list(tr.columns) == ["setup_i", "entry_i", "side", "entry_px", "exit_i", "exit_px",
                                "exit_reason", "hold_bars", "mfe_r", "entry_volpct", "ret_net",
                                "r_multiple"]


def test_reward_only_short_symmetry():
    """Mirror of the long test on the SHORT side: an adverse up-spike (would stop a short bracket)
    is ignored, and a later run below the -2R target still books exit_reason='target'."""
    bars = R.add_entry_volpct(_synth_bars(n_days=6, per_day=240, seed=13))
    si = 740
    de = int(R._day_end_index(bars)[si])
    fill = float(bars["open"].iloc[si + 1])
    risk = R.RISK_ATR_MULT * float(bars["atr300"].iloc[si + 1])
    assert np.isfinite(risk) and risk > 0
    bars.loc[bars.index[si + 1], "high"] = fill + 5 * risk          # adverse spike for a short
    bars.loc[bars.index[si + 2:de + 1], "low"] = fill - 3 * risk    # then a run below -2R
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": -1.0,
                        "best_offset": 1.0}])
    tr = R.reward_only_trades(bars, ev, np.array([1.0]), k=2.0)
    assert len(tr) == 1
    assert tr["exit_reason"].iloc[0] == "target"
    assert tr["exit_px"].iloc[0] < fill                              # short target is below entry
    assert tr["mfe_r"].iloc[0] >= 2.0


# ------------------------------------------------- Task 7: comparators table
def test_comparators_four_rows():
    bars = _rich_bars(n_days=10, seed=8)
    ev = _labeled_events(bars)                    # deterministic, labeled (has best_offset)
    assert len(ev) >= 5
    pred = pd.Series(ev["best_offset"].to_numpy(float), index=ev.index)   # cheat: pred == oracle
    comp = R.comparators(bars, ev, pred, k=2.0, seed=0)
    assert set(comp["comparator"]) == {"predicted", "fixed_naive", "oracle", "random"}
    for col in ("n", "mean_MFE_R", "reach_2R", "reach_3R", "ev_net_bps", "mean_entry_volpct"):
        assert col in comp.columns
    # predicted fed the exact oracle offsets -> the two summary rows must be identical
    p = comp[comp["comparator"] == "predicted"].iloc[0]
    o = comp[comp["comparator"] == "oracle"].iloc[0]
    assert p["n"] == o["n"] and p["ev_net_bps"] == o["ev_net_bps"]
    assert p["reach_2R"] == o["reach_2R"]
    assert p["n"] > 0 and o["n"] > 0


# ------------------------------------------------- Task 8: run() + verdict + TRIALS
def test_run_sections_and_trials(monkeypatch):
    """run() returns every section, advances the shared config.TRIALS counter, and derives a
    boolean `supported` from the gates (never hardcoded). Null-framed: on a random-walk fixture the
    expected verdict is supported=False, but the CONTRACT (keys/trials/bool) must hold either way."""
    bars = _rich_bars(n_days=25, per_day=240, seed=9)
    monkeypatch.setattr(R.config, "MIN_TRAIN_DAYS", 3)
    before = R.config.TRIALS
    out = R.run("gbt", lam=0.5, bars=bars,
                fold_kw=dict(n_folds=3, min_train_days=3, purge=0, embargo=0))
    assert set(out) >= {"label_diag", "model_metrics", "comparators", "verdict", "trades"}
    assert R.config.TRIALS > before                    # label arm + both models counted
    assert "supported" in out["verdict"]
    assert isinstance(out["verdict"]["supported"], bool)


def test_run_insufficient_events_is_a_clean_null(monkeypatch):
    """A tiny fixture that yields <20 labeled events must short-circuit to supported=False with a
    reason, still counting the label arm as a trial, and expose all top-level keys."""
    bars = _rich_bars(n_days=3, per_day=240, seed=10)
    before = R.config.TRIALS
    out = R.run("h10", lam=0.5, bars=bars)
    assert out["verdict"]["supported"] is False
    assert out["verdict"].get("reason") == "insufficient events (<20)"
    assert set(out) >= {"label_diag", "model_metrics", "comparators", "verdict", "trades"}
    assert R.config.TRIALS == before + 1               # only the label arm counted on the short path


def _comp(pred_ev=12.0, fixed_ev=10.0, rand_ev=6.0, pred_vol=0.50, rand_vol=0.60, n=25):
    """Minimal four-row comparator frame for the pure `_verdict` gate tests (no bars needed)."""
    return pd.DataFrame([
        {"comparator": "predicted", "n": n, "ev_net_bps": pred_ev, "mean_entry_volpct": pred_vol},
        {"comparator": "fixed_naive", "n": n, "ev_net_bps": fixed_ev, "mean_entry_volpct": 0.63},
        {"comparator": "oracle", "n": n, "ev_net_bps": 50.0, "mean_entry_volpct": 0.60},
        {"comparator": "random", "n": n, "ev_net_bps": rand_ev, "mean_entry_volpct": rand_vol},
    ])


def test_verdict_all_gates_green_is_supported():
    """The derived verdict is not hardcoded-false: when every pre-registered gate (spec §5) is
    satisfied -- beats fixed, beats random, EV>0, fold-sign>=0.60, DSR>0.5, enters-lower-vol, and
    n>=20 -- _verdict MUST return supported=True. Locks the positive path so a regression that
    forces supported=False unconditionally cannot silently pass CI."""
    v = R._verdict(_comp(), {"dsr": 0.80}, 0.833, 6, 0.5, 4)
    assert v["supported"] is True
    assert v["fold_sign_consistency"] == 0.833 and v["n_trials"] == 4


def test_verdict_single_gate_fail_is_null():
    """supported is a strict AND: breaking any one gate flips it to False. Exercises the
    enters-lower-vol gate (predicted vol > random vol) and the DSR gate independently."""
    high_vol = R._verdict(_comp(pred_vol=0.70, rand_vol=0.60), {"dsr": 0.80}, 0.833, 6, 0.5, 4)
    assert high_vol["supported"] is False
    weak_dsr = R._verdict(_comp(), {"dsr": 0.40}, 0.833, 6, 0.5, 4)
    assert weak_dsr["supported"] is False
    # NaN-safe: a missing DSR (empty dict) never raises and never yields True
    assert R._verdict(_comp(), {}, 0.833, 6, 0.5, 4)["supported"] is False


# ------------------------------------------------- Task 9: CLI + _report
def test_cli_parser_and_report(capsys):
    ap = R._build_parser()
    a = ap.parse_args(["--study", "gbt", "--lam", "0.0"])
    assert a.study == "gbt" and a.lam == 0.0 and a.cost_mult == 1.0 and a.all is False
    b = ap.parse_args(["--all", "--cost-mult", "2.0"])
    assert b.all is True and b.study is None and b.cost_mult == 2.0
    # bad study name must be rejected by choices=STUDIES
    import pytest as _pt
    with _pt.raises(SystemExit):
        ap.parse_args(["--study", "nope"])
    # _report prints each section + the derived verdict, no disk access
    fake = {"study": "gbt", "lam": 0.5,
            "label_diag": pd.DataFrame([{"n_events": 5}]),
            "model_metrics": pd.DataFrame([{"n_scored": 5, "mae": 1.0, "spearman": 0.1}]),
            "comparators": pd.DataFrame([{"comparator": "predicted", "ev_net_bps": 1.0}]),
            "trades": pd.DataFrame(), "verdict": {"supported": False}}
    R._report([fake])
    printed = capsys.readouterr().out
    assert "ENTRY-TIME REGRESSION: gbt" in printed
    assert "supported = False" in printed
    # the reward-only / no-stop / not-P&L caveat is a safety property: pin it so a future
    # header refactor cannot silently drop it and let a reader mistake the table for an edge
    assert "reward-only" in printed and "NO stop" in printed and "not P&L" in printed


# ------------------------------------------------- Task 10: _load_bars feature wiring
def test_attach_setup_features_wiring(monkeypatch):
    """bars.parquet omits the trend/displacement columns the h10/ema250 adapters read, so
    _attach_setup_features must materialise them from the feature registry (the real cache is smoke-
    tested separately). Verified against a STUB build_features so the wiring is exercised without
    the heavy full-registry run: columns are attached once, idempotently, and the ema250 adapter no
    longer KeyErrors."""
    base = _synth_bars(n_days=4, per_day=240, seed=3)
    assert not set(R.SETUP_FEATURE_COLS) <= set(base.columns)   # not present on raw bars
    stub = pd.DataFrame({
        "efficiency_ratio_288": np.linspace(0.3, 0.7, len(base)),
        "dist_ema_250_atr": np.linspace(-3.5, 3.5, len(base)),
        "ema250_slope": np.linspace(1.0, -1.0, len(base)),
    }, index=base.index)
    calls = {"n": 0}

    def counting(bars):
        calls["n"] += 1
        return stub
    monkeypatch.setattr(R.F, "build_features", counting)
    out = R._attach_setup_features(base)
    assert set(R.SETUP_FEATURE_COLS) <= set(out.columns)
    assert calls["n"] == 1
    ev = R.ADAPTERS["ema250"](out)          # reads dist/slope -> must not raise KeyError
    assert list(ev.columns[:4]) == ["day", "setup_i", "side", "strength"]
    # idempotent: already-present columns are never rebuilt
    R._attach_setup_features(out)
    assert calls["n"] == 1
