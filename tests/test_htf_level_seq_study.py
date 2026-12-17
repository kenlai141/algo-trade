"""Tests for scripts/htf_level_seq_study.py (loaded by path; mirrors the per-study convention).

Covers THIS study's own logic: the causal higher-timeframe level map (a forming candle's extreme
is never used), one-touch-per-HTF-candle detection, and the reverse/sweep first-passage ORDERING
classifier (the whole point of the study). The control rows come from counter_color_study, already
tested elsewhere; here they are only exercised for shape via run().
"""
import importlib.util as ilu
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location(
    "htf_level_seq_study", ROOT / "scripts" / "htf_level_seq_study.py")
SEQ = ilu.module_from_spec(_spec)
_spec.loader.exec_module(SEQ)

RULE = "15min"
CANDLE = 15


def _frame(rows, day="2026-01-05"):
    """rows: list of (open, high, low, close) -> 1-min bars with a datetime index."""
    idx = pd.date_range(day + " 06:00", periods=len(rows), freq="1min")
    o, h, l, c = (np.array([r[i] for r in rows], dtype=float) for i in range(4))
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 0.0}, index=idx)


def _flat(n, px=100.0):
    return _frame([(px, px + 0.5, px - 0.5, px)] * n)


def _bump_high(b, i, hi):
    b.loc[b.index[i], "high"] = hi


def _bump_low(b, i, lo):
    b.loc[b.index[i], "low"] = lo


# --------------------------------------------------------------- level mapping
def test_prev_level_is_the_completed_candle_not_the_forming_one():
    # candle A (bars 0..14) peaks 110, candle B (bars 15..29) peaks 120.
    b = _flat(30)
    _bump_high(b, 5, 110.0)
    _bump_high(b, 20, 120.0)
    prev_high = SEQ.build_htf_levels(b, RULE)["prev_high"]
    assert np.all(np.isnan(prev_high[:CANDLE]))                 # candle A has no prior
    assert np.allclose(prev_high[CANDLE:], 110.0)               # candle B sees A's high, never its own 120


def test_support_prev_level_is_the_completed_candle_low():
    b = _flat(30)
    _bump_low(b, 5, 90.0)
    _bump_low(b, 20, 80.0)
    prev_low = SEQ.build_htf_levels(b, RULE)["prev_low"]
    assert np.all(np.isnan(prev_low[:CANDLE]))
    assert np.allclose(prev_low[CANDLE:], 90.0)


def test_levels_are_constant_within_an_htf_candle():
    b = _flat(60)
    for i, hi in ((3, 110.0), (18, 120.0), (33, 105.0), (48, 118.0)):
        _bump_high(b, i, hi)
    lv = SEQ.build_htf_levels(b, RULE)
    for name in ("prev_high", "prev_low", "sw_hi", "sw_lo"):
        arr = lv[name]
        for c0 in range(0, len(b), CANDLE):
            seg = arr[c0:c0 + CANDLE]
            finite = seg[~np.isnan(seg)]
            if finite.size:
                assert np.allclose(finite, finite[0]), f"{name} varies inside one HTF candle"


# ---------------------------------------------------------- touch detection
def test_first_touch_is_once_per_candle():
    b = _flat(30)
    _bump_high(b, 2, 110.0)     # two touches inside candle A -> keep only the first
    _bump_high(b, 4, 110.0)
    _bump_high(b, 16, 110.0)    # one touch in candle B
    level = np.full(len(b), 105.0)
    mask = SEQ.first_touch_per_htf(b, level, +1, RULE)
    assert list(np.nonzero(mask)[0]) == [2, 16]


def test_first_touch_resistance_needs_a_high_through_the_level():
    b = _flat(30)               # highs 100.5 never reach a 105 resistance
    level = np.full(len(b), 105.0)
    assert not SEQ.first_touch_per_htf(b, level, +1, RULE).any()


def test_first_touch_support_needs_a_low_through_the_level():
    b = _flat(30)
    _bump_low(b, 3, 90.0)
    level = np.full(len(b), 95.0)
    mask = SEQ.first_touch_per_htf(b, level, -1, RULE)
    assert list(np.nonzero(mask)[0]) == [3]


def test_first_touch_skips_nan_levels():
    b = _flat(30)
    _bump_high(b, 2, 110.0)
    level = np.full(len(b), np.nan)
    assert not SEQ.first_touch_per_htf(b, level, +1, RULE).any()


# ------------------------------------------------------- ordering classifier
def _resist_event(H, L, C):
    """Single resistance touch at t=0, level 100, ATR 1, rev_atr 0.5 (rv_line 99.5),
    sweep buffer 0.1 (sw_line 100.1), window covering all bars."""
    n = len(H)
    return dict(mask=np.array([True] + [False] * (n - 1)),
                level=np.full(n, 100.0), side=1,
                H=np.array(H, float), L=np.array(L, float), C=np.array(C, float),
                atr=np.ones(n), look=n, rev_atr=0.5, sweep_buf=0.1)


def test_seq_rev_then_sweep():
    row = SEQ._seq_line("x", **_resist_event(
        H=[100, 100.0, 100.2, 100.2], L=[100, 99.4, 99.9, 99.9], C=[100] * 4))
    assert row["n"] == 1 and row["rev->swp"] == 100.0 and row["rev-first%"] == 100.0


def test_seq_sweep_then_rev():
    row = SEQ._seq_line("x", **_resist_event(
        H=[100, 100.2, 100.2, 100.2], L=[100, 99.6, 99.4, 99.4], C=[100] * 4))
    assert row["swp->rev"] == 100.0 and row["rev-first%"] == 0.0


def test_seq_rev_only():
    row = SEQ._seq_line("x", **_resist_event(
        H=[100, 100.0, 100.0, 100.0], L=[100, 99.4, 99.9, 99.9], C=[100] * 4))
    assert row["rev only"] == 100.0 and row["rev-first%"] == 100.0


def test_seq_sweep_only():
    row = SEQ._seq_line("x", **_resist_event(
        H=[100, 100.2, 100.2, 100.2], L=[100, 99.6, 99.6, 99.6], C=[100] * 4))
    assert row["swp only"] == 100.0 and row["rev-first%"] == 0.0


def test_seq_neither():
    row = SEQ._seq_line("x", **_resist_event(
        H=[100, 100.0, 100.0, 100.0], L=[100, 99.6, 99.6, 99.6], C=[100] * 4))
    assert row["neither"] == 100.0


def test_seq_skips_events_with_no_forward_room():
    # touch on the last bar -> t+1 >= len -> dropped, so nd=0 and every bucket is "-"
    ev = _resist_event(H=[100, 100.2], L=[100, 99.0], C=[100, 100])
    ev["mask"] = np.array([False, True])
    row = SEQ._seq_line("x", **ev)
    assert row["n"] == 0 and row["rev->swp"] == "-"


def test_seq_labels_side_in_path():
    ev = _resist_event(H=[100, 100.2, 100.2], L=[100, 99.6, 99.4], C=[100] * 3)
    assert SEQ._seq_line("htf-bar level", **ev)["path"] == "R  htf-bar level"
    ev["side"] = -1
    assert SEQ._seq_line("htf-bar level", **ev)["path"] == "S  htf-bar level"


# -------------------------------------------------------------------- run()
def test_run_returns_two_controls_and_two_level_rows():
    rng = np.random.default_rng(0)
    px = 100 + np.cumsum(rng.normal(0, 1, 240))
    rows = [(p, p + 1.0, p - 1.0, p + 0.3) for p in px]
    df = SEQ.run(_frame(rows), RULE, "htf-bar", look=12, rev_atr=0.5, sweep_buf=0.1, swing_k=3)
    assert list(df["path"]) == [
        "control (exec new 20-bar high)", "control (exec new 20-bar low)",
        "R  htf-bar level", "S  htf-bar level"]
    assert {"n", "rev->swp", "swp->rev", "rev only", "swp only", "neither", "rev-first%"} <= set(df.columns)


# --------------------------------------------------------------- ratio note
def test_ratio_note_reports_the_multiplier(tmp_path):
    idx = pd.date_range("2026-01-05 06:00", periods=40, freq="1min")
    pd.DataFrame({"datetime": idx, "open": 1.0, "high": 1.0, "low": 1.0,
                  "close": 1.0, "volume": 0.0}).to_csv(tmp_path / "bars.csv", index=False)
    assert SEQ._ratio_note(str(tmp_path / "bars.csv"), "5min") == "execution 1m -> key level 5min (5x)"
