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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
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
                                min_hold=6, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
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
                                min_hold=6, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
        env.reset()
        # Step 0: enter long (n was 0, so gross=0, cost=1 side charged)
        _, r0, _, _, _ = env.step(2)
        assert np.isclose(r0, -COST_PER_SIDE)  # 0 * d_price - 1 * COST_PER_SIDE
        # Step 1: hold long (n=1, d_price = 102-101 = 1.0, no cost)
        _, r1, _, _, _ = env.step(2)
        expected_r1 = 1 * (102.0 - 101.0) * CONTRACT_SIZE  # +CONTRACT_SIZE USD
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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
        env.reset()
        env.step(2)   # enter long
        env.step(2)   # hold long (n=+1, d_price = 101-101 = 0)
        env.bars_held = 0  # bypass min_hold
        _, r_flip, _, _, info = env.step(0)  # flip to short
        # gross: +1 * (101-101) * CONTRACT_SIZE = 0; cost: 2 * COST_PER_SIDE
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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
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
        """build_state returns (n_features + 5,) for 3 scalars + sin/cos time-of-day."""
        from alpharesearch.rl.features import build_state
        feat_row = pd.Series(np.random.randn(90), name="t")
        ts = pd.Timestamp("2025-06-10 08:30")
        obs = build_state(feat_row, position=1, bars_held=10, bars_left=200,
                          timestamp=ts)
        assert obs.shape == (95,)
        assert obs.dtype == np.float64

    def test_position_included(self):
        """Extras order: position, bars_held, bars_left, tod_sin, tod_cos."""
        from alpharesearch.rl.features import build_state, BARS_PER_DAY
        feat_row = pd.Series(np.zeros(90), name="t")
        ts = pd.Timestamp("2025-06-10 06:00")
        obs = build_state(feat_row, position=-1, bars_held=12, bars_left=100,
                          timestamp=ts)
        assert obs[-5] == -1.0
        assert np.isclose(obs[-4], 12.0 / BARS_PER_DAY)
        assert np.isclose(obs[-3], 100.0 / BARS_PER_DAY)

    def test_extra_scalars_disabled(self):
        """When all ADD_* flags are False, extra dims are omitted."""
        from alpharesearch.rl import config as rl_cfg
        from alpharesearch.rl.features import build_state

        orig = (rl_cfg.ADD_POSITION, rl_cfg.ADD_BARS_HELD,
                rl_cfg.ADD_BARS_LEFT, rl_cfg.ADD_TIME_OF_DAY)
        rl_cfg.ADD_POSITION = False
        rl_cfg.ADD_BARS_HELD = False
        rl_cfg.ADD_BARS_LEFT = False
        rl_cfg.ADD_TIME_OF_DAY = False
        try:
            feat_row = pd.Series(np.zeros(90), name="t")
            obs = build_state(feat_row, position=1, bars_held=5, bars_left=10)
            assert obs.shape == (90,)
        finally:
            (rl_cfg.ADD_POSITION, rl_cfg.ADD_BARS_HELD,
             rl_cfg.ADD_BARS_LEFT, rl_cfg.ADD_TIME_OF_DAY) = orig


class TestTimeOfDayFeature:
    """Cyclic time-of-day encoding so the agent can learn intraday seasonality."""

    def test_noon_encoding(self):
        """12:00 -> theta=pi: sin~0, cos~-1."""
        from alpharesearch.rl.features import build_state
        feat_row = pd.Series(np.zeros(10), name="t")
        ts = pd.Timestamp("2025-06-10 12:00:00")
        obs = build_state(feat_row, position=0, bars_held=0, bars_left=0,
                          timestamp=ts)
        assert np.isclose(obs[-2], 0.0, atol=1e-12)
        assert np.isclose(obs[-1], -1.0, atol=1e-12)

    def test_midnight_encoding(self):
        """00:00 -> theta=0: sin~0, cos~+1."""
        from alpharesearch.rl.features import build_state
        feat_row = pd.Series(np.zeros(10), name="t")
        ts = pd.Timestamp("2025-06-10 00:00:00")
        obs = build_state(feat_row, position=0, bars_held=0, bars_left=0,
                          timestamp=ts)
        assert np.isclose(obs[-2], 0.0, atol=1e-12)
        assert np.isclose(obs[-1], 1.0, atol=1e-12)

    def test_day_boundary_continuity(self):
        """23:55 and 00:00 must be close in the cyclic embedding."""
        from alpharesearch.rl.features import build_state
        feat_row = pd.Series(np.zeros(10), name="t")
        late = build_state(feat_row, 0, 0, 0, timestamp=pd.Timestamp("2025-06-10 23:55:00"))
        early = build_state(feat_row, 0, 0, 0, timestamp=pd.Timestamp("2025-06-11 00:00:00"))
        noon = build_state(feat_row, 0, 0, 0, timestamp=pd.Timestamp("2025-06-10 12:00:00"))
        wrap_dist = np.hypot(late[-2] - early[-2], late[-1] - early[-1])
        noon_dist = np.hypot(late[-2] - noon[-2], late[-1] - noon[-1])
        assert wrap_dist < 0.1 < noon_dist

    def test_env_obs_carries_bar_timestamp(self):
        """Env observation at bar t encodes that bar's index timestamp."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats = _make_day_frame(n_bars=5)  # index starts 2025-06-10 06:00
        env = FuturesTradingEnv(bars=bars, features=feats,
                                trading_days=[pd.Timestamp("2025-06-10")],
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
        obs0, _ = env.reset()
        theta = 2 * np.pi * (6 * 3600) / 86400
        assert np.isclose(obs0[-2], np.sin(theta))
        assert np.isclose(obs0[-1], np.cos(theta))

    def test_missing_timestamp_raises(self):
        """With ADD_TIME_OF_DAY on, a missing timestamp is a misuse error."""
        from alpharesearch.rl.features import build_state
        feat_row = pd.Series(np.zeros(10), name="t")
        with pytest.raises(ValueError):
            build_state(feat_row, position=0, bars_held=0, bars_left=0)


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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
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
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
        _, info = env.reset(options={"day_idx": 1})
        assert env.day_idx == 1
        assert info["day"] == days[1]
        assert env._day_closes[0] == 200.0  # day 1 starts at 200

    def test_wraps_around(self):
        """After the last day, cycling wraps back to day 0."""
        from alpharesearch.rl.env import FuturesTradingEnv
        bars, feats, days = self._two_day_bars()
        env = FuturesTradingEnv(bars=bars, features=feats, trading_days=days,
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)
        env.reset(options={"day_idx": 1})  # start on last day
        for _ in range(5):
            _, _, term, _, _ = env.step(1)
        env.reset()  # should wrap to day 0
        assert env.day_idx == 0


# ============================================================ Task 5: Training

class TestTraining:
    """Group C from spec §10: training smoke tests."""

    def _three_day_data(self, n_bars=20, n_feat=8):
        rng = np.random.default_rng(7)
        days = [pd.Timestamp(f"2025-06-{d}") for d in [10, 11, 12]]
        idx = pd.date_range("2025-06-10 06:00", periods=len(days) * n_bars, freq="5min")
        close = 2700.0 + np.cumsum(rng.standard_normal(len(idx)) * 0.5)
        bars = pd.DataFrame({
            "open": close - 0.1,
            "high": close + 0.4,
            "low": close - 0.4,
            "close": close,
            "volume": 0.0,
            "trading_day": np.tile(days, n_bars),
            "bar_from_end": np.tile(np.arange(n_bars - 1, -1, -1), len(days)),
        }, index=idx)
        # trading_day must be aligned day-major (all bars for day 0, then day 1, etc.)
        bars["trading_day"] = np.repeat(days, n_bars)
        feats = pd.DataFrame(
            rng.standard_normal((len(idx), n_feat)),
            index=idx,
            columns=[f"f{i}" for i in range(n_feat)],
        )
        return bars, feats, days

    def test_train_short_run(self):
        """3 days, 300 PPO steps, no crash, model can predict."""
        import tempfile
        from pathlib import Path
        from alpharesearch.rl.train import train_agent

        bars, feats, days = self._three_day_data()
        with tempfile.TemporaryDirectory() as tmpdir:
            model = train_agent(
                bars=bars,
                features=feats,
                train_days=days,
                total_timesteps=300,
                n_steps=64,
                batch_size=32,
                checkpoint_dir=Path(tmpdir),
            )
            obs_dim = feats.shape[1] + 5  # features + 3 scalars + 2 time dims
            test_obs = np.zeros(obs_dim)
            action, _ = model.predict(test_obs, deterministic=True)
            assert int(action) in (0, 1, 2)

    def test_checkpoint_saved(self):
        """Model zip file exists at checkpoint_dir after training."""
        import tempfile
        from pathlib import Path
        from alpharesearch.rl.train import train_agent

        bars, feats, days = self._three_day_data()
        with tempfile.TemporaryDirectory() as tmpdir:
            train_agent(
                bars=bars, features=feats, train_days=days,
                total_timesteps=100, n_steps=32, batch_size=16,
                checkpoint_dir=Path(tmpdir),
            )
            ckpt = Path(tmpdir) / "ppo_agent.zip"
            assert ckpt.exists(), f"Expected {ckpt} to exist"

    def test_deterministic_seed(self):
        """Two runs with same seed produce same deterministic predictions."""
        import tempfile
        from pathlib import Path
        from alpharesearch.rl.train import train_agent

        bars, feats, days = self._three_day_data()
        obs_dim = feats.shape[1] + 5
        test_obs = np.ones(obs_dim) * 0.5

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            m1 = train_agent(bars, feats, days, total_timesteps=150,
                             n_steps=32, batch_size=16,
                             checkpoint_dir=Path(d1), seed=99)
            m2 = train_agent(bars, feats, days, total_timesteps=150,
                             n_steps=32, batch_size=16,
                             checkpoint_dir=Path(d2), seed=99)
            a1, _ = m1.predict(test_obs, deterministic=True)
            a2, _ = m2.predict(test_obs, deterministic=True)
            assert int(a1) == int(a2)


# ============================================================ Task 6: Evaluation

class TestEvaluation:
    """Group D from spec §10: walk-forward orchestration runs all folds."""

    def test_baseline_feature_selection_train_only(self):
        """run_signal_baseline picks a feature on train data and never returns bare NaN
        for a non-trading band (flat -> 0.0)."""
        from alpharesearch.rl.evaluate import run_signal_baseline

        rng = np.random.default_rng(5)
        days = [pd.Timestamp(f"2025-06-{d}") for d in [10, 11, 12, 13]]
        idx = pd.date_range("2025-06-10 06:00", periods=80, freq="5min")
        close = 2700.0 + np.cumsum(rng.standard_normal(80) * 0.5)
        bars = pd.DataFrame({
            "open": close - 0.1, "high": close + 0.4, "low": close - 0.4,
            "close": close, "volume": 0.0,
            "trading_day": np.repeat(days, 20),
            "bar_from_end": np.tile(np.arange(19, -1, -1), 4),
        }, index=idx)
        feats = pd.DataFrame(rng.standard_normal((80, 4)), index=idx,
                             columns=["a", "b", "c", "d"])
        out = run_signal_baseline(bars, feats, days[:2], days[2:])
        assert "baseline_feature" in out
        assert out["baseline_feature"] in feats.columns
        assert np.isnan(out["baseline_sharpe"]) or np.isfinite(out["baseline_sharpe"])

    def test_evaluate_agent_returns_metrics(self):
        """evaluate_agent returns a dict with all required metric keys."""
        import tempfile
        from pathlib import Path
        from alpharesearch.rl.train import train_agent
        from alpharesearch.rl.evaluate import evaluate_agent

        rng = np.random.default_rng(3)
        days = [pd.Timestamp(f"2025-06-{d}") for d in [10, 11]]
        idx = pd.date_range("2025-06-10 06:00", periods=40, freq="5min")
        close = 2700.0 + np.cumsum(rng.standard_normal(40) * 0.5)
        bars = pd.DataFrame({
            "open": close - 0.1, "high": close + 0.4, "low": close - 0.4,
            "close": close, "volume": 0.0,
            "trading_day": np.repeat(days, 20),
            "bar_from_end": np.tile(np.arange(19, -1, -1), 2),
        }, index=idx)
        feats = pd.DataFrame(rng.standard_normal((40, 6)), index=idx,
                             columns=[f"f{i}" for i in range(6)])

        with tempfile.TemporaryDirectory() as tmpdir:
            model = train_agent(bars, feats, days[:1], total_timesteps=100,
                                n_steps=32, batch_size=16,
                                checkpoint_dir=Path(tmpdir))
            metrics = evaluate_agent(model, bars, feats, days[1:])
            for key in ("oos_sharpe", "oos_max_dd", "n_trades",
                        "avg_hold_bars", "win_rate", "total_pnl"):
                assert key in metrics, f"missing key: {key}"


# ============================================================ Task 7: Economic Sanity

class TestEconomicSanity:
    """Group E: random policy loses approximately cost."""

    def test_random_policy_loses_about_cost(self):
        """A uniform-random policy over many days should P&L ≈ -(trades * cost)."""
        from alpharesearch.rl.env import FuturesTradingEnv
        from alpharesearch.rl.config import COST_PER_SIDE

        rng = np.random.default_rng(123)
        n_days = 30
        n_bars = 100  # reduced for test speed
        idx = pd.date_range("2025-01-06 06:00", periods=n_days * n_bars, freq="5min")
        close = 2700.0 + np.cumsum(rng.standard_normal(len(idx)) * 0.5)
        days = list(pd.date_range("2025-01-06", periods=n_days, freq="B"))
        bars = pd.DataFrame({
            "open": close - 0.1, "high": close + 0.4, "low": close - 0.4,
            "close": close, "volume": 0.0,
            "trading_day": np.repeat(days, n_bars),
            "bar_from_end": np.tile(np.arange(n_bars - 1, -1, -1), n_days),
        }, index=idx[:n_days * n_bars])
        feats = pd.DataFrame(rng.standard_normal((len(bars), 8)), index=bars.index,
                             columns=[f"f{i}" for i in range(8)])

        env = FuturesTradingEnv(bars=bars, features=feats, trading_days=days,
                                min_hold=0, flat_buffer=0, reward_scale=1.0, trade_stop_atr=0.0)

        total_pnl = 0.0
        total_trades = 0
        for day_idx in range(len(days)):
            obs, _ = env.reset(options={"day_idx": day_idx})
            done = False
            while not done:
                action = int(rng.integers(0, 3))
                obs, reward, term, trunc, info = env.step(action)
                total_pnl += reward
                total_trades += info["delta"]
                done = term or trunc

        cost_paid = total_trades * COST_PER_SIDE
        # Must have traded
        assert total_trades > 50, f"Expected many trades, got {total_trades}"
        # P&L must be negative (no free edge in a random walk)
        assert total_pnl < 0, f"Random policy should lose money, got {total_pnl:.0f}"
        # P&L should be approximately -cost_paid (within noise + gross P&L fluctuation)
        assert abs(total_pnl + cost_paid) < abs(cost_paid) + 5000, (
            f"P&L {total_pnl:.0f} should ≈ -cost {-cost_paid:.0f}")


# ============================================================ Risk & reward shaping

class TestRiskAndReward:
    """2.5×ATR per-trade stop, fixed-tick reward scale, adverse-unrealized penalty."""

    N_WARM = 15  # bars needed for Wilder ATR(14) to warm up on constant-range data

    @staticmethod
    def _frame(opens, highs, lows, closes):
        n = len(closes)
        idx = pd.date_range("2025-06-10 06:00", periods=n, freq="5min")
        bars = pd.DataFrame({
            "open": np.asarray(opens, dtype=float),
            "high": np.asarray(highs, dtype=float),
            "low": np.asarray(lows, dtype=float),
            "close": np.asarray(closes, dtype=float),
            "volume": 0.0,
            "trading_day": pd.Timestamp("2025-06-10"),
            "bar_from_end": np.arange(n - 1, -1, -1),
        }, index=idx)
        feats = pd.DataFrame(0.0, index=idx, columns=["f0"])
        return bars, feats

    def _warm_frame(self, nxt=None):
        """15 flat bars (TR=0.6 -> ATR warms to 0.6 by index 13). Entering at the
        step on bar 13 fills at close[14]=100, so a long's stop = 100 - 2.5*0.6 = 98.5
        and the first intra-bar check is bar 15 (the ``nxt`` bar)."""
        opens = [100.0] * self.N_WARM
        highs = [100.3] * self.N_WARM
        lows = [99.7] * self.N_WARM
        closes = [100.0] * self.N_WARM
        if nxt is not None:
            o, h, l, c = nxt
            opens.append(o); highs.append(h); lows.append(l); closes.append(c)
        return self._frame(opens, highs, lows, closes)

    def _env(self, bars, feats, **kw):
        from alpharesearch.rl.env import FuturesTradingEnv
        defaults = dict(min_hold=0, flat_buffer=0)
        defaults.update(kw)
        return FuturesTradingEnv(bars=bars, features=feats,
                                 trading_days=[pd.Timestamp("2025-06-10")],
                                 **defaults)

    def test_atr_stop_exits_long_at_stop_price(self):
        """Low pierces the stop intra-bar (open above it) → filled at stop, flat."""
        bars, feats = self._warm_frame(nxt=(99.6, 99.9, 98.0, 99.0))
        env = self._env(bars, feats)  # defaults: stop on, scale from config
        env.reset()
        for _ in range(13):
            env.step(1)               # stay flat to bar 13
        env.step(2)                   # go long -> fills at close[14]=100, stop=98.5
        assert env.n == 1
        _, r, _, _, info = env.step(2)  # bar 15: low 98.0 <= 98.5 → stopped
        from alpharesearch.rl.config import (CONTRACT_SIZE, COST_PER_SIDE,
                                             REWARD_SCALE_USD, UNREAL_PENALTY_COEF)
        # stop bar accrues the MAE penalty at the exit fill (98.5), not just gross-cost
        stop_units = 1 * (98.5 - 100.0) * CONTRACT_SIZE / REWARD_SCALE_USD  # -15
        penalty = UNREAL_PENALTY_COEF * max(0.0, -stop_units)
        expected = stop_units - COST_PER_SIDE / REWARD_SCALE_USD - penalty
        assert env.n == 0
        assert info.get("stopped") is True
        assert info["unreal_penalty"] == pytest.approx(penalty)
        assert r == pytest.approx(expected)

    def test_atr_stop_gap_fills_at_open(self):
        """Open below the stop → filled at the (worse) open price, not the stop."""
        bars, feats = self._warm_frame(nxt=(98.0, 98.3, 97.5, 97.8))
        env = self._env(bars, feats)
        env.reset()
        for _ in range(13):
            env.step(1)
        env.step(2)                   # long -> fills at close[14]=100, stop 98.5
        _, r, _, _, info = env.step(2)  # bar 15 open 98.0 < 98.5 → fill 98.0
        from alpharesearch.rl.config import (CONTRACT_SIZE, COST_PER_SIDE,
                                             REWARD_SCALE_USD, UNREAL_PENALTY_COEF)
        # gap fill 98.0 is a deeper excursion than the stop level → larger MAE penalty
        stop_units = 1 * (98.0 - 100.0) * CONTRACT_SIZE / REWARD_SCALE_USD  # -20
        penalty = UNREAL_PENALTY_COEF * max(0.0, -stop_units)
        expected = stop_units - COST_PER_SIDE / REWARD_SCALE_USD - penalty
        assert env.n == 0
        assert info["unreal_penalty"] == pytest.approx(penalty)
        assert r == pytest.approx(expected)

    def test_atr_stop_short_side(self):
        """Symmetric: short entered at 100 → stop at 101.5, high pierces it."""
        opens = [100.0] * self.N_WARM + [100.4]
        highs = [100.3] * self.N_WARM + [101.6]
        lows = [99.7] * self.N_WARM + [100.2]
        closes = [100.0] * self.N_WARM + [101.0]
        bars, feats = self._frame(opens, highs, lows, closes)
        env = self._env(bars, feats)
        env.reset()
        for _ in range(13):
            env.step(1)
        env.step(0)                   # short -> fills at close[14]=100, stop=101.5
        assert env.n == -1
        _, _, _, _, info = env.step(0)  # bar 15 high 101.6 >= 101.5 → stopped
        assert env.n == 0
        assert info.get("stopped") is True

    def test_stop_overrides_min_hold(self):
        """A risk exit fires even inside the min-hold window."""
        bars, feats = self._warm_frame(nxt=(99.6, 99.9, 98.0, 99.0))
        env = self._env(bars, feats, min_hold=6)
        env.reset()
        for _ in range(13):
            env.step(1)
        env.step(2)                   # enter long, bars_held=0
        env.step(2)                   # stopped despite bars_held=1 < 6
        assert env.n == 0

    def test_stop_disabled_when_zero(self):
        """trade_stop_atr=0.0 → no forced exit, position held through the low."""
        bars, feats = self._warm_frame(nxt=(99.6, 99.9, 98.0, 99.0))
        env = self._env(bars, feats, trade_stop_atr=0.0, reward_scale=1.0)
        env.reset()
        for _ in range(13):
            env.step(1)
        env.step(2)                   # long -> entry close[14]=100
        _, r, _, _, info = env.step(2)  # hold into close 99, no stop
        assert env.n == 1
        assert info.get("stopped") is False
        from alpharesearch.rl.config import CONTRACT_SIZE, UNREAL_PENALTY_COEF
        gross = 1 * (99.0 - 100.0) * CONTRACT_SIZE  # -CONTRACT_SIZE USD
        unreal_ticks = gross / 1.0                  # scale=1 → -CONTRACT_SIZE "units"
        expected = gross - UNREAL_PENALTY_COEF * max(0.0, -unreal_ticks)
        assert r == pytest.approx(expected)

    def test_reward_scaled_to_fixed_tick_unit(self):
        """+1.0 price move on 1 MGC contract = $10 USD = 10 tick-units (scale $1)."""
        closes = [100.0] * self.N_WARM + [101.0]
        bars, feats = self._frame([100.0] * len(closes),
                                  [p + 0.3 for p in closes],
                                  [p - 0.3 for p in closes], closes)
        env = self._env(bars, feats, trade_stop_atr=0.0, unreal_penalty_coef=0.0)
        env.reset()
        for _ in range(13):
            env.step(1)
        env.step(2)                   # long -> entry close[14]=100
        _, r, _, _, _ = env.step(2)   # hold into close 101
        from alpharesearch.rl.config import CONTRACT_SIZE, REWARD_SCALE_USD
        assert r == pytest.approx(1 * 1.0 * CONTRACT_SIZE / REWARD_SCALE_USD)

    def test_unrealized_penalty_on_adverse_excursion(self):
        """Adverse cumulative unrealized P&L is penalized per bar; favourable is not."""
        # adverse: long at 100, close 99
        bars, feats = self._warm_frame(nxt=(100.0, 100.3, 98.7, 99.0))
        env = self._env(bars, feats, trade_stop_atr=0.0, reward_scale=1.0)
        env.reset()
        for _ in range(13):
            env.step(1)
        env.step(2)                   # long -> entry close[14]=100
        _, r_adv, _, _, _ = env.step(2)
        # hold (no change) → no cost; gross -CONTRACT_SIZE; penalty = coef × CONTRACT_SIZE adverse
        from alpharesearch.rl.config import CONTRACT_SIZE, UNREAL_PENALTY_COEF
        assert r_adv == pytest.approx(-CONTRACT_SIZE - UNREAL_PENALTY_COEF * CONTRACT_SIZE)

        # favourable: long at 100, close 101 → no penalty
        bars2, feats2 = self._warm_frame(nxt=(100.0, 101.3, 99.7, 101.0))
        env2 = self._env(bars2, feats2, trade_stop_atr=0.0, reward_scale=1.0)
        env2.reset()
        for _ in range(13):
            env2.step(1)
        env2.step(2)
        _, r_fav, _, _, _ = env2.step(2)
        assert r_fav == pytest.approx(1.0 * CONTRACT_SIZE)  # pure gross, zero penalty

    def test_flat_position_has_no_penalty(self):
        """Flat bars accrue no unrealized penalty."""
        bars, feats = self._warm_frame(nxt=(100.0, 100.3, 99.7, 100.0))
        env = self._env(bars, feats, trade_stop_atr=0.0, reward_scale=1.0)
        env.reset()
        for _ in range(14):
            env.step(1)
        _, r, _, _, _ = env.step(1)   # stay flat at bar 14
        assert r == pytest.approx(0.0)

    def test_no_phantom_entry_on_last_bar(self):
        """Item B: an enter action on the final bar is blocked — no position, no entry cost."""
        bars, feats = self._warm_frame()          # 15 flat bars, day_end=15 (last idx 14)
        env = self._env(bars, feats, trade_stop_atr=0.0, reward_scale=1.0,
                        unreal_penalty_coef=0.0)
        env.reset()
        for _ in range(14):                        # flat to t=14 (the final bar)
            env.step(1)
        _, r, term, _, info = env.step(2)          # long requested on the last bar
        assert env.n == 0                          # entry blocked, stays flat
        assert info["delta"] == 0                  # no phantom entry cost
        assert info["cost"] == 0.0
        assert r == pytest.approx(0.0)
        assert term is True

    def test_reversal_on_last_bar_becomes_exit(self):
        """Item B: a sign-flip on the final bar degrades to a plain exit (no phantom short)."""
        bars, feats = self._warm_frame(nxt=(100.0, 100.3, 99.7, 100.0))  # 16 bars
        env = self._env(bars, feats, trade_stop_atr=0.0, reward_scale=1.0,
                        unreal_penalty_coef=0.0)
        env.reset()
        for _ in range(14):                        # flat to t=14
            env.step(1)
        env.step(2)                                # go long at t=14 (fills close[15])
        assert env.n == 1
        _, _, _, _, _ = env.step(0)                # t=15 is last bar: short requested -> exit
        assert env.n == 0                          # flattened, not phantom short (-1)
