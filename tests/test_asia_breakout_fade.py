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
