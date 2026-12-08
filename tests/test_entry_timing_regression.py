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


def _synth_bars(n_days=6, per_day=240, seed=0, start="2025-01-06 06:00"):
    """Deterministic synthetic M5 bars: `n_days` trading days of `per_day` bars each. bar_from_end
    counts down inside each day so the day-end / flat-buffer rules are exercised realistically."""
    rng = np.random.default_rng(seed)
    blocks = []
    d0 = pd.Timestamp(start)
    for k in range(n_days):
        day_start = d0 + pd.Timedelta(days=k)
        times = day_start + pd.to_timedelta(np.arange(per_day) * 5, unit="m")
        c = 2600 + rng.normal(0, 2.0, per_day).cumsum()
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
    """Bars decorated so every adapter has the columns it reads (prev levels, ema, atr, volpct,
    efficiency-ratio and EMA250 displacement features)."""
    bars = _synth_bars(n_days, per_day, seed)
    bars = R.add_prev_day_levels(bars)
    bars = R.add_ema100(bars)
    bars = R.add_entry_volpct(bars)
    bars["efficiency_ratio_288"] = np.linspace(0.2, 0.9, len(bars))
    bars["dist_ema_250_atr"] = np.linspace(-3.5, 3.5, len(bars))
    bars["ema250_slope"] = np.linspace(1.0, -1.0, len(bars))
    return bars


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
        if len(ev):
            assert ev["setup_i"].apply(lambda i: 0 <= int(i) < len(bars)).all(), name
            assert set(ev["side"].unique()) <= {-1.0, 1.0}, name
            # one event per (day, side): never a duplicate run head within a day/side
            assert not ev.duplicated(["day", "side"]).any(), name


def test_adapter_h12_one_event_per_day():
    bars = _rich_bars()
    ev = R.ADAPTERS["h12"](bars)
    if len(ev):
        assert not ev.duplicated("day").any()


def test_adapter_events_are_labelable():
    # every adapter's events must survive label_best_entry (produce the label columns)
    bars = _rich_bars()
    for name in R.STUDIES:
        ev = R.ADAPTERS[name](bars)
        lab = R.label_best_entry(bars, ev, lam=0.5)
        assert set(["best_offset", "oracle_mfe_r", "oracle_volpct"]) <= set(lab.columns), name


# ------------------------------------------------- Task 4: leak-safe build_matrix
def _labeled_events(bars, study="gbt"):
    ev = R.label_best_entry(bars, R.ADAPTERS[study](bars), lam=0.5)
    if not len(ev):
        ev = R.label_best_entry(bars, R.ADAPTERS["ema250"](bars), lam=0.5)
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
    if not len(ev):
        return
    X1, y1, p1 = R.build_matrix(bars, _causal_feats(bars), ev)
    last_setup = int(ev["setup_i"].max())
    b2 = bars.copy()
    b2.loc[b2.index[last_setup + 1]:, ["high", "low", "close"]] = 1e6
    X2, y2, p2 = R.build_matrix(b2, _causal_feats(b2), ev)
    pd.testing.assert_frame_equal(X1, X2)   # features at rows <= setup unaffected by future bars


# ------------------------------------------- Task 5: purged walk-forward models
def test_walk_forward_disjoint_and_preds():
    bars = _rich_bars(n_days=10)
    ev = _labeled_events(bars, "ema250")
    if len(ev) < 8:
        ev = _labeled_events(bars, "gbt")
    if len(ev) < 8:
        return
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
