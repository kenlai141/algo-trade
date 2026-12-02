"""Tests for scripts/asia_breakout_fade_study.py, loaded by path (same mechanism
notebook 02 / test_sr_spotcheck.py use, so the study module needs no packaging)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "asia_breakout_fade_study", ROOT / "scripts" / "asia_breakout_fade_study.py")
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)


# ------------------------------------------------------------------ enrichment
def test_prev_day_levels_are_causal_and_prior_only(small):
    out = ab.add_prev_day_levels(small)
    d = out["trading_day"].to_numpy()
    H, L = out["high"].to_numpy(), out["low"].to_numpy()
    ph, pl = out["prev_high"].to_numpy(), out["prev_low"].to_numpy()
    first = pd.Series(~pd.Series(d).duplicated()).to_numpy()   # each day's first bar
    for i in np.where(first)[0]:
        if i == 0:
            assert np.isnan(ph[i]) and np.isnan(pl[i])          # no day before the first
            continue
        assert np.isclose(ph[i], H[:i][d[:i] == d[i - 1]].max())  # previous day's high
        assert np.isclose(pl[i], L[:i][d[:i] == d[i - 1]].min())


def test_prev_day_levels_ignore_future_days(small):
    cut = 3000
    a = ab.add_prev_day_levels(small)
    b = small.copy()
    b.iloc[cut:, b.columns.get_loc("high")] *= 5.0
    b.iloc[cut:, b.columns.get_loc("low")] *= 0.2
    b = ab.add_prev_day_levels(b)
    assert np.allclose(a["prev_high"].to_numpy()[:cut], b["prev_high"].to_numpy()[:cut],
                       equal_nan=True)


def test_ema100_matches_manual(small):
    out = ab.add_ema100(small, span=100)
    man = small["close"].ewm(span=100, adjust=False).mean()
    assert np.allclose(out["ema100"].to_numpy(), man.to_numpy())


# ------------------------------------------------------------------ breakouts
def _synthetic_bars():
    """Two trading days, deterministic. Day 1 range [100,110]; day 2 pushes an Asia bar
    to close at 112 (above prior high 110) -> up-break; never breaks the prior low."""
    idx = pd.date_range("2026-01-05 08:00", periods=200, freq="5min")
    close = np.full(200, 105.0); high = np.full(200, 106.0); low = np.full(200, 104.0)
    close[10] = 110.0; high[10] = 110.0          # day-1 high
    close[50] = 100.0; low[50] = 100.0           # day-1 low
    close[120] = 112.0; high[120] = 112.5        # day-2 up-break close > 110
    df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close}, index=idx)
    df["trading_day"] = [idx[0].date()] * 100 + [idx[-1].date()] * 100   # 100 bars/day
    df["session"] = (["asia"] * 40 + ["london_am"] * 60) * 2
    df["bar_of_day"] = list(range(100)) * 2
    df["bars_in_day"] = 100
    df["bar_from_end"] = 99 - df["bar_of_day"]
    return df


def test_find_breakouts_first_per_side_and_strict():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars, session="asia")
    up = bk[bk["side"] == -1]      # fade short of the up-break
    assert len(up) == 1
    brk_i = int(up.iloc[0]["brk_i"])
    assert brk_i == 120                                   # absolute positional index
    assert bars["close"].iloc[brk_i] > bars["prev_high"].iloc[brk_i]
    assert len(bk[bk["side"] == +1]) == 0                 # no down-break in this sample


def test_find_breakouts_ignores_non_asia_and_second_break():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    # add a second same-day up-break during Asia (later bar)
    bars.iloc[130, bars.columns.get_loc("close")] = 113.0
    bars.iloc[130, bars.columns.get_loc("high")] = 113.0
    bk = ab.find_breakouts(bars, session="asia")
    assert len(bk) == 1                              # only the FIRST per side per day
    bk_all = ab.find_breakouts(bars, session="all")
    assert len(bk_all) >= 1                          # "all" relaxes the session filter


# ------------------------------------------------------------------ walker
def test_walk_entry_uses_next_bar_open():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    tr = ab.walk_fade_trades(bars, bk)
    brk = int(bk.iloc[0]["brk_i"])
    assert np.isclose(tr.iloc[0]["entry_px"], bars["open"].iloc[brk + 1])   # open[t+1]


def test_walk_stop_before_target_on_spanning_bar():
    """A bar whose low pierces the stop AND whose high reaches EMA100 books the STOP."""
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    j = int(bk.iloc[0]["brk_i"]) + 1
    bars.iloc[j, bars.columns.get_loc("high")] = 10_000.0   # up through any target/stop
    bars.iloc[j, bars.columns.get_loc("low")] = 1.0         # down through the stop
    tr = ab.walk_fade_trades(bars, bk)
    assert tr.iloc[0]["exit_reason"] == "stop"


def test_walk_short_target_is_ema100_touch():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars["ema100"] = 108.0                                     # flat anchor below the ~112 break
    bk = ab.find_breakouts(bars)
    tr = ab.walk_fade_trades(bars, bk)
    tgt = tr[tr["exit_reason"] == "target"]
    assert len(tgt) >= 1
    assert np.isclose(tgt.iloc[0]["exit_px"], 108.0)


def test_walk_no_trade_when_next_bar_crosses_day_or_flat():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    bk2 = bk.copy()
    bk2["brk_i"] = 99     # last bar of day 1 -> t+1 crosses into day 2
    bk2["stop_px"] = bars["high"].iloc[99]
    tr = ab.walk_fade_trades(bars, bk2)
    assert len(tr) == 0


def test_walk_join_is_sign_flip_of_fade():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    f = ab.walk_fade_trades(bars, bk, direction="fade")
    assert set(f["side"]).issubset({-1.0, 1.0})
    j = ab.walk_fade_trades(bars, bk, direction="join")
    assert np.allclose(f["side"].to_numpy(), -j["side"].to_numpy())   # opposite direction


def test_join_uses_opposite_extreme_not_fade_stop():
    """The join must be non-degenerate: its stop sits on the OPPOSITE breakout extreme
    (a bare side-flip on the fade's stop would instant-stop every join trade)."""
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    bi = int(bk.iloc[0]["brk_i"])
    up_break = int(bk.iloc[0]["side"]) == -1        # fade short -> join long
    j = ab.walk_fade_trades(bars, bk, direction="join")
    f = ab.walk_fade_trades(bars, bk, direction="fade")
    # join-long stop = the bar's LOW; fade-short stop = the bar's HIGH (they must differ)
    expected = bars["low"].iloc[bi] if up_break else bars["high"].iloc[bi]
    assert np.isclose(j.iloc[0]["stop_px"], expected)
    assert not np.isclose(j.iloc[0]["stop_px"], f.iloc[0]["stop_px"])


# ------------------------------------------------------------------ summary
def test_summarize_columns_and_math():
    tr = pd.DataFrame({"ret_net": [0.001, -0.0005, 0.0002],
                       "r_multiple": [1.2, -1.0, 0.4],
                       "exit_reason": ["target", "stop", "target"],
                       "dist_ema_entry": [2.0, 1.5, 3.0], "side": [-1, -1, 1]})
    s = ab.summarize(tr, tag="asia/fade")
    assert s["tag"] == "asia/fade"
    assert s["n_trades"] == 3
    assert np.isclose(s["ev_net_bps"], round(float(tr["ret_net"].mean()) * 1e4, 2))
    assert s["hit_rate"] == round(2 / 3, 3)                 # 2 targets / 3 trades
    assert s["ema100_reach_rate"] == round(2 / 3, 3)
    assert np.isclose(s["mean_dist_to_ema100_at_entry"],
                      round(float(tr["dist_ema_entry"].abs().mean()), 3))


def test_summarize_empty_is_nan_not_crash():
    empty = pd.DataFrame(columns=["ret_net", "r_multiple", "exit_reason",
                                  "dist_ema_entry", "side"])
    s = ab.summarize(empty, tag="x")
    assert s["n_trades"] == 0 and np.isnan(s["ev_net_bps"])


# ------------------------------------------------------------------ controls / run
def test_fold_sign_consistency_handles_too_few_days():
    bars = ab.add_ema100(ab.add_prev_day_levels(_synthetic_bars()))
    tr = pd.DataFrame({"ret_net": [0.001, 0.002], "entry_i": [10, 60]})
    frac, folds = ab.fold_sign_consistency(bars, tr)   # 2 days -> no folds, no crash
    assert folds == 0 and np.isnan(frac)


def test_fold_sign_consistency_empty_trades():
    bars = ab.add_ema100(ab.add_prev_day_levels(_synthetic_bars()))
    frac, folds = ab.fold_sign_consistency(bars, pd.DataFrame(columns=["ret_net", "entry_i"]))
    assert folds == 0 and np.isnan(frac)


def test_run_increments_trials_and_returns_tables():
    from alpharesearch import config as C
    before = C.TRIALS
    out = ab.run(bars=ab.add_ema100(ab.add_prev_day_levels(_synthetic_bars())))
    assert set(out) >= {"headline", "c1_nonasia", "c2_join", "per_side", "trades", "verdict"}
    assert C.TRIALS == before + 3, "run() must increment config.TRIALS once per scored variant"
    assert set(out["headline"].columns) >= {"tag", "n_trades", "ev_net_bps", "ema100_reach_rate"}
    assert set(out["verdict"]) >= {"supported", "fold_sign_consistency", "dsr", "n_trials"}


# ------------------------------------------------------------------ integration
def test_study_runs_on_real_bars(bars):
    """End-to-end on the cached frame: produces a verdict without crashing, and both the
    Asia and non-Asia cuts actually trade (guards a silent zero-sample in find_breakouts)."""
    out = ab.run(bars=bars)
    assert out["headline"]["n_trades"].iloc[0] > 0, "no Asia trades on the full sample"
    assert out["headline"]["n_trades"].iloc[1] > 0, "no non-Asia trades (C1 sample is empty)"
    assert set(out["verdict"]) >= {"supported", "fold_sign_consistency", "dsr"}


def test_report_is_printable(bars, capsys):
    out = ab.run(bars=bars)
    ab._report(out)
    assert "ASIA PRIOR-DAY BREAKOUT FADE" in capsys.readouterr().out
