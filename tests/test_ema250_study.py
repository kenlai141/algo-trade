import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def es():
    spec = importlib.util.spec_from_file_location(
        "ema250_regime_study", str(ROOT / "scripts" / "ema250_regime_study.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mk():
    """dist spans far-below .. far-above; slope chosen so the near and far legs disagree."""
    idx = pd.date_range("2026-01-01", periods=6, freq="5min")
    dist = pd.Series([-5.0, -2.5, -0.5, 0.5, 2.5, 5.0], index=idx)
    slope = pd.Series([-1.0, -1.0, 1.0, 1.0, 1.0, 1.0], index=idx)
    return dist, slope


# ------------------------------------------------------------ dual-mode position
def test_position_states(es):
    dist, slope = _mk()
    pos = es.dual_mode_position(dist, slope, K=2.0)
    assert set(np.unique(pos)) <= {-1.0, 0.0, 1.0}


def test_far_leg_fades_displacement(es):
    dist, slope = _mk()
    pos = es.dual_mode_position(dist, slope, K=2.0)
    assert pos.loc[dist == 5.0].item() == -1.0    # far above -> fade short
    assert pos.loc[dist == -5.0].item() == 1.0    # far below -> fade long


def test_far_leg_ignores_slope(es):
    # both far bars carry a slope that would argue the opposite way; the fade must still win
    dist, slope = _mk()
    pos = es.dual_mode_position(dist, slope, K=2.0)
    assert pos.loc[dist == 5.0].item() == -1.0    # slope here is +1, yet we fade short
    assert pos.loc[dist == -5.0].item() == 1.0    # slope here is -1, yet we fade long


def test_near_leg_follows_slope(es):
    dist, slope = _mk()
    pos = es.dual_mode_position(dist, slope, K=2.0)
    assert pos.loc[dist == 0.5].item() == 1.0     # near, slope +1 -> long
    assert pos.loc[dist == -0.5].item() == 1.0    # near, slope +1 -> long (slope, not dist, decides)


def test_boundary_counted_as_far(es):
    idx = pd.date_range("2026-01-01", periods=2, freq="5min")
    dist = pd.Series([2.0, -2.0], index=idx)
    slope = pd.Series([1.0, 1.0], index=idx)
    pos = es.dual_mode_position(dist, slope, K=2.0)
    assert pos.iloc[0] == -1.0             # |dist| == K classifies far -> fade
    assert pos.iloc[1] == 1.0


def test_nan_inputs_are_flat(es):
    idx = pd.date_range("2026-01-01", periods=3, freq="5min")
    dist = pd.Series([np.nan, 5.0, 0.1], index=idx)
    slope = pd.Series([1.0, 1.0, np.nan], index=idx)
    pos = es.dual_mode_position(dist, slope, K=2.0)
    assert pos.iloc[0] == 0.0              # NaN dist -> flat
    assert pos.iloc[1] == -1.0             # far fade does not need slope
    assert pos.iloc[2] == 0.0              # near but NaN slope -> flat


def test_position_is_elementwise_causal(es):
    """pos(t) uses only (dist[t], slope[t]); a prefix must reproduce the head exactly."""
    dist, slope = _mk()
    full = es.dual_mode_position(dist, slope, K=2.0)
    head = es.dual_mode_position(dist.iloc[:3], slope.iloc[:3], K=2.0)
    assert np.allclose(full.iloc[:3].to_numpy(), head.to_numpy())


# -------------------------------------------------------------- inversion control
def test_inversion_trends_when_far(es):
    idx = pd.date_range("2026-01-01", periods=2, freq="5min")
    dist = pd.Series([5.0, -5.0], index=idx)
    slope = pd.Series([1.0, -1.0], index=idx)
    inv = es.inversion_position(dist, slope, K=2.0)
    assert inv.iloc[0] == 1.0              # far above, slope up -> trend long (opposite of fade)
    assert inv.iloc[1] == -1.0             # far below, slope down -> trend short


def test_inversion_fades_when_near(es):
    idx = pd.date_range("2026-01-01", periods=2, freq="5min")
    dist = pd.Series([0.5, -0.5], index=idx)
    slope = pd.Series([1.0, 1.0], index=idx)
    inv = es.inversion_position(dist, slope, K=2.0)
    assert inv.iloc[0] == -1.0             # near, fade: -sign(+0.5)
    assert inv.iloc[1] == 1.0              # near, fade: -sign(-0.5)


# ---------------------------------------------------------------- trial counting
def test_grid_increments_trials_per_scored_cell(es):
    from alpharesearch import config
    idx = pd.date_range("2026-01-01 08:00", periods=400, freq="5min")
    close = np.linspace(2000, 2100, len(idx))
    # high/low feed data.label_scale -> market_structure.atr: the grid's cost hurdle must be
    # computable on the frame, or every cost_bps is a NaN-skipping accident
    bars = pd.DataFrame({"close": close, "high": close + 2.0, "low": close - 2.0,
                         "hour": np.full(len(idx), 8)}, index=idx)
    feats = pd.DataFrame({"dist_ema_250_atr": np.random.default_rng(0).normal(size=len(idx)),
                          "ema250_slope": np.random.default_rng(1).normal(size=len(idx))},
                         index=idx)
    labels = pd.DataFrame({"label_5m": np.random.default_rng(2).normal(size=len(idx))},
                          index=idx)
    before = config.TRIALS
    grid = es.position_ev_grid(bars, feats, labels, Ks=(1.0, 2.0),
                               hours=[8], horizons=["5m"], min_trades=1)
    assert len(grid) == 2
    assert config.TRIALS - before == len(grid)


def test_grid_skips_underfilled_cells(es):
    from alpharesearch import config
    idx = pd.date_range("2026-01-01 08:00", periods=10, freq="5min")
    close = np.linspace(2000, 2100, len(idx))
    bars = pd.DataFrame({"close": close, "high": close + 2.0, "low": close - 2.0,
                         "hour": np.full(len(idx), 8)}, index=idx)
    feats = pd.DataFrame({"dist_ema_250_atr": np.zeros(len(idx)),
                          "ema250_slope": np.zeros(len(idx))}, index=idx)
    labels = pd.DataFrame({"label_5m": np.zeros(len(idx))}, index=idx)
    before = config.TRIALS
    grid = es.position_ev_grid(bars, feats, labels, Ks=(2.0,), hours=[8],
                               horizons=["5m"], min_trades=1000)
    assert grid.empty
    assert config.TRIALS == before         # an unscored cell must not inflate the trial count
