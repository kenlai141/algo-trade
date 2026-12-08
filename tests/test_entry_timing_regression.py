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
