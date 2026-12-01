"""RL agent tests: env correctness, state builder, training smoke, walk-forward, economic sanity."""
import numpy as np
import pandas as pd
import pytest


# ============================================================ Task 3: Environment

def _make_day_frame(n_bars=20, start_price=2700.0, n_feat=10):
    """Synthetic single-day bars + features for env testing."""
    idx = pd.date_range("2025-06-10 06:00", periods=n_bars, freq="5min")
    rng = np.random.default_rng(42)
    prices = start_price + np.cumsum(rng.standard_normal(n_bars) * 0.5)
    bars = pd.DataFrame({
        "open": prices - 0.1,
        "high": prices + 0.3,
        "low": prices - 0.3,
        "close": prices,
        "volume": 0.0,
        "trading_day": pd.Timestamp("2025-06-10"),
        "bar_from_end": np.arange(n_bars - 1, -1, -1),
    }, index=idx)
    feats = pd.DataFrame(
        rng.standard_normal((n_bars, n_feat)),
        index=idx,
        columns=[f"f{i}" for i in range(n_feat)],
    )
    return bars, feats


class TestEnvironment:
    """Group A: env correctness — action mapping, min-hold, cost, termination."""

    def test_action_maps_to_position(self):
        """Discrete(3): 0->short(-1), 1->flat(0), 2->long(+1)."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats = _make_day_frame()
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=0)
        env.reset()
        _, _, _, _, info = env.step(2)   # action 2 = long
        assert env.n == 1
        _, _, _, _, info = env.step(0)   # action 0 = short (delta=2)
        assert env.n == -1

    def test_min_hold_blocks_early_exit(self):
        """Position cannot change before MIN_HOLD_BARS."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats = _make_day_frame(n_bars=30)
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=6, flat_buffer=0)
        env.reset()
        env.step(2)   # enter long at bar 0, bars_held resets to 0
        for _ in range(3):
            env.step(1)   # try flat; should be rejected (bars_held < 6)
        assert env.n == 1

    def test_min_hold_allows_after_n_bars(self):
        """After MIN_HOLD_BARS, position change is permitted."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats = _make_day_frame(n_bars=30)
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=6, flat_buffer=0)
        env.reset()
        env.step(2)   # enter long, bars_held=0
        for _ in range(6):
            env.step(2)   # hold long 6 bars -> bars_held becomes 6
        # Next step should allow exit
        env.step(1)   # flat
        assert env.n == 0

    def test_flat_buffer_forces_exit(self):
        """Position forced to 0 in the last FLAT_BUFFER bars."""
        from alpharesearch.rl.env import FuturesTradingEnv
        n_bars = 20
        bars, feats = _make_day_frame(n_bars=n_bars)
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=6)
        env.reset()
        env.step(2)   # enter long
        # Step until within flat_buffer of day end
        for _ in range(n_bars - 6 - 1):
            env.step(2)
        assert env.n == 1
        # Remaining bars should force flat
        for _ in range(6):
            env.step(2)   # agent says long, env forces 0
            if env.n == 0:
                break
        assert env.n == 0

    def test_reward_gross_matches_formula(self):
        """n * d_price * CONTRACT_SIZE - cost matches env reward."""
        from alpharesearch.rl.env import FuturesTradingEnv
        from alpharesearch.rl.config import CONTRACT_SIZE, COST_PER_SIDE
        idx = pd.date_range("2025-06-10 06:00", periods=3, freq="5min")
        bars = pd.DataFrame({
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.0, 101.0, 102.0],
            "volume": [0.0, 0.0, 0.0],
            "trading_day": pd.Timestamp("2025-06-10"),
            "bar_from_end": [2, 1, 0],
        }, index=idx)
        feats = pd.DataFrame(np.zeros((3, 5)), index=idx, columns=list("abcde"))
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=0)
        env.reset()
        # Step 0: enter long (n was 0, so gross=0, cost=1 side charged)
        _, r0, _, _, _ = env.step(2)
        assert np.isclose(r0, -COST_PER_SIDE)  # 0 * d_price - 1 * COST_PER_SIDE
        # Step 1: hold long (n=1, d_price = 102-101 = 1.0, no cost)
        _, r1, _, _, _ = env.step(2)
        expected_r1 = 1 * (102.0 - 101.0) * CONTRACT_SIZE  # +100 USD
        assert np.isclose(r1, expected_r1)

    def test_cost_charged_on_change_only(self):
        """Same action -> no cost."""
        from alpharesearch.rl.env import FuturesTradingEnv
        from alpharesearch.rl.config import CONTRACT_SIZE
        idx = pd.date_range("2025-06-10 06:00", periods=3, freq="5min")
        bars = pd.DataFrame({
            "open": [100.0] * 3,
            "high": [101.0] * 3,
            "low": [99.0] * 3,
            "close": [100.0, 101.0, 102.0],
            "volume": [0.0] * 3,
            "trading_day": pd.Timestamp("2025-06-10"),
            "bar_from_end": [2, 1, 0],
        }, index=idx)
        feats = pd.DataFrame(np.zeros((3, 5)), index=idx, columns=list("abcde"))
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=0)
        env.reset()
        env.step(2)   # enter long (cost charged)
        _, r_hold, _, _, _ = env.step(2)  # hold long (no cost)
        expected = 1 * (102.0 - 101.0) * CONTRACT_SIZE  # pure P&L, no cost
        assert np.isclose(r_hold, expected)

    def test_sign_flip_costs_two_sides(self):
        """+1 -> -1 costs 2 * COST_PER_SIDE."""
        from alpharesearch.rl.env import FuturesTradingEnv
        from alpharesearch.rl.config import COST_PER_SIDE
        idx = pd.date_range("2025-06-10 06:00", periods=4, freq="5min")
        prices = [100.0, 101.0, 101.0, 101.0]
        bars = pd.DataFrame({
            "open": prices,
            "high": [p + 1 for p in prices],
            "low": [p - 1 for p in prices],
            "close": prices,
            "volume": [0.0] * 4,
            "trading_day": pd.Timestamp("2025-06-10"),
            "bar_from_end": [3, 2, 1, 0],
        }, index=idx)
        feats = pd.DataFrame(np.zeros((4, 5)), index=idx, columns=list("abcde"))
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=0)
        env.reset()
        env.step(2)   # enter long
        env.step(2)   # hold long (n=+1, d_price = 101-101 = 0)
        env.bars_held = 0  # bypass min_hold
        _, r_flip, _, _, info = env.step(0)  # flip to short
        # gross: +1 * (101-101) * 100 = 0; cost: 2 * COST_PER_SIDE
        assert np.isclose(r_flip, -2 * COST_PER_SIDE)

    def test_equity_starts_at_zero(self):
        """After reset, equity is 0."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats = _make_day_frame()
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")])
        _, info = env.reset()
        assert env.equity == 0.0

    def test_episode_terminates_at_day_end(self):
        """terminated=True on the last bar."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats = _make_day_frame(n_bars=5)
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=0)
        env.reset()
        dones = []
        for _ in range(5):
            _, _, term, trunc, _ = env.step(1)
            dones.append(term or trunc)
        assert any(dones)

    def test_no_future_in_obs(self):
        """Mutating bars after t does not change obs at t."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats = _make_day_frame(n_bars=10)
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=0)
        env.reset()
        obs1, _, _, _, _ = env.step(1)   # step to bar 1
        obs1_copy = obs1.copy()
        # Mutate features and bars from bar 2 onwards (skip non-numeric cols)
        for col in ("open", "high", "low", "close"):
            bars.loc[bars.index[2:], col] = 999.0
        feats.iloc[2:] = 999.0
        # Re-reset and step to same bar 1
        env.reset()
        obs2, _, _, _, _ = env.step(1)
        # obs at bar 1 should be the same (feature row from bar 1 is unchanged)
        # NOTE: after mutation bar 1 is still valid (we mutated from bar 2 onwards)
        assert np.allclose(obs1_copy, obs2)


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


# ============================================================ Task 4: Multi-day cycling

class TestEnvironmentMultiDay:
    """Task 4: multi-day episode cycling and explicit day selection."""

    def _two_day_bars(self):
        days = [pd.Timestamp("2025-06-10"), pd.Timestamp("2025-06-11")]
        idx = pd.date_range("2025-06-10 06:00", periods=10, freq="5min")
        bars = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.0, 101.0, 102.0, 103.0, 104.0,
                     200.0, 201.0, 202.0, 203.0, 204.0],
            "volume": [0.0] * 10,
            "trading_day": [days[0]] * 5 + [days[1]] * 5,
            "bar_from_end": [4, 3, 2, 1, 0, 4, 3, 2, 1, 0],
        }, index=idx)
        feats = pd.DataFrame(np.zeros((10, 5)), index=idx, columns=list("abcde"))
        return bars, feats, days

    def test_multi_day_cycling(self):
        """After terminal, next reset auto-advances to the next trading day."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats, days = self._two_day_bars()
        env = FuturesTradingEnv(bars=bars, features=feats, trading_days=days,
                                min_hold=0, flat_buffer=0)
        env.reset()
        assert env.day_idx == 0
        for _ in range(5):
            _, _, term, _, _ = env.step(1)
        assert term
        env.reset()
        assert env.day_idx == 1
        assert env.day_end == 5

    def test_day_idx_option(self):
        """options={'day_idx': N} selects a specific episode directly."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats, days = self._two_day_bars()
        env = FuturesTradingEnv(bars=bars, features=feats, trading_days=days,
                                min_hold=0, flat_buffer=0)
        _, info = env.reset(options={"day_idx": 1})
        assert env.day_idx == 1
        assert info["day"] == days[1]
        assert env._day_closes[0] == 200.0  # day 1 starts at 200

    def test_wraps_around(self):
        """After the last day, cycling wraps back to day 0."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats, days = self._two_day_bars()
        env = FuturesTradingEnv(bars=bars, features=feats, trading_days=days,
                                min_hold=0, flat_buffer=0)
        env.reset(options={"day_idx": 1})  # start on last day
        for _ in range(5):
            _, _, term, _, _ = env.step(1)
        env.reset()  # should wrap to day 0
        assert env.day_idx == 0
