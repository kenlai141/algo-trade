"""RL agent tests: env correctness, state builder, training smoke, walk-forward, economic sanity."""
import numpy as np
import pandas as pd
import pytest


# ============================================================ Task 2: State Builder

class TestStateBuilder:
    """Group B from spec §10: state builder shape and content."""

    def test_obs_shape(self):
        """build_state returns (n_features + 3,) for the 3 extra scalars."""
        from alpharesearch.rl.features import build_state
        feat_row = pd.Series(np.random.randn(90), name="t")
        obs = build_state(feat_row, position=1, bars_held=10, bars_left=200)
        assert obs.shape == (93,)
        assert obs.dtype == np.float64

    def test_position_included(self):
        """The last 3 dims encode position, bars_held, bars_left (normalized)."""
        from alpharesearch.rl.features import build_state, BARS_PER_DAY
        feat_row = pd.Series(np.zeros(90), name="t")
        obs = build_state(feat_row, position=-1, bars_held=12, bars_left=100)
        assert obs[-3] == -1.0
        assert np.isclose(obs[-2], 12.0 / BARS_PER_DAY)
        assert np.isclose(obs[-1], 100.0 / BARS_PER_DAY)

    def test_extra_scalars_disabled(self):
        """When ADD_POSITION/HELD/LEFT=False, extra dims are omitted."""
        from alpharesearch.rl import config as rl_cfg
        from alpharesearch.rl.features import build_state

        orig = rl_cfg.ADD_POSITION, rl_cfg.ADD_BARS_HELD, rl_cfg.ADD_BARS_LEFT
        rl_cfg.ADD_POSITION = False
        rl_cfg.ADD_BARS_HELD = False
        rl_cfg.ADD_BARS_LEFT = False
        try:
            feat_row = pd.Series(np.zeros(90), name="t")
            obs = build_state(feat_row, position=1, bars_held=5, bars_left=10)
            assert obs.shape == (90,)
        finally:
            rl_cfg.ADD_POSITION, rl_cfg.ADD_BARS_HELD, rl_cfg.ADD_BARS_LEFT = orig
