"""Futures-contract trading environment (gymnasium-compatible).

Episode = one trading day. State = (features, position, bars_held, bars_left, time-of-day).
Action = Discrete(3) → {short, flat, long}. Reward = linear USD P&L − cost.
Min-hold constraint: position changes rejected before MIN_HOLD_BARS.
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from . import config as rl_config
from .features import build_state

ACTION_MAP: dict[int, int] = {0: -1, 1: 0, 2: 1}  # discrete action → target position


class FuturesTradingEnv(gym.Env):
    """Gymnasium-compatible per-bar futures trading environment.

    Args:
        bars: prepared OHLC frame with 'trading_day' and 'bar_from_end' columns.
        features: feature frame aligned to bars index (stationarized, NaN-filled).
        trading_days: ordered list of trading_day values to cycle through.
        cost_per_side: USD charged per position change (defaults to rl config).
        min_hold: bars before a position change is permitted (defaults to rl config).
        flat_buffer: bars before day-end where position is forced to 0.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        trading_days: list,
        cost_per_side: float | None = None,
        min_hold: int | None = None,
        flat_buffer: int | None = None,
    ):
        super().__init__()
        self.bars = bars
        self.features = features
        self.trading_days = list(trading_days)
        self.cost_per_side = (
            cost_per_side if cost_per_side is not None else rl_config.COST_PER_SIDE
        )
        self.min_hold = min_hold if min_hold is not None else rl_config.MIN_HOLD_BARS
        self.flat_buffer = (
            flat_buffer if flat_buffer is not None else rl_config.FLAT_BUFFER
        )

        # Observation space: feature cols + optional extras
        n_feat = features.shape[1]
        n_extra = sum(
            [rl_config.ADD_POSITION, rl_config.ADD_BARS_HELD,
             rl_config.ADD_BARS_LEFT]
        ) + 2 * bool(rl_config.ADD_TIME_OF_DAY)
        self.obs_dim = n_feat + n_extra
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float64,
        )
        self.action_space = spaces.Discrete(3)

        # Internal state (initialised by reset)
        self.day_idx: int = 0
        self.t: int = 0
        self.day_end: int = 0
        self.n: int = 0
        self.bars_held: int = 0
        self.equity: float = 0.0
        self._day_closes: np.ndarray = np.array([])
        self._day_features: pd.DataFrame = pd.DataFrame()

    # ------------------------------------------------------------------ helpers

    def _get_obs(self) -> np.ndarray:
        bars_left = self.day_end - self.t
        return build_state(
            self._day_features.iloc[self.t],
            position=self.n,
            bars_held=self.bars_held,
            bars_left=bars_left,
            timestamp=self._day_features.index[self.t],
        )

    # ------------------------------------------------------------------ API

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Advance to the next trading day (or the one specified in options).

        Args:
            seed: optional RNG seed.
            options: pass {"day_idx": int} to select a specific episode.

        Returns:
            (obs, info) where info contains "day" and "n_bars".
        """
        super().reset(seed=seed)
        if options and "day_idx" in options:
            self.day_idx = options["day_idx"]
        elif self.t > 0 and self.t >= self.day_end:
            # Advance to next day, wrapping around
            self.day_idx = (self.day_idx + 1) % len(self.trading_days)

        day = self.trading_days[self.day_idx]
        mask = self.bars["trading_day"] == day
        day_bars = self.bars.loc[mask]
        self.day_end = len(day_bars)
        self._day_closes = day_bars["close"].to_numpy(dtype=np.float64)
        self._day_features = self.features.loc[day_bars.index].fillna(0.0)

        self.t = 0
        self.n = 0
        self.bars_held = 0
        self.equity = 0.0

        return self._get_obs(), {"day": day, "n_bars": self.day_end}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one bar transition.

        Args:
            action: 0=short, 1=flat, 2=long.

        Returns:
            (obs, reward, terminated, truncated, info)
        """
        target_n = ACTION_MAP[action]

        # --- Flat buffer gate (highest priority) ---
        bars_left_after = self.day_end - self.t - 1
        if bars_left_after < self.flat_buffer:
            target_n = 0

        # --- Min-hold gate (only applies when exiting/switching an existing position) ---
        if self.n != 0 and target_n != self.n and self.bars_held < self.min_hold:
            target_n = self.n  # rejected, stay in position

        # --- Compute gross P&L from current position (before this step's change) ---
        # Position n was held during the interval [close[t], close[t+1]].
        if self.t + 1 < self.day_end:
            d_price = self._day_closes[self.t + 1] - self._day_closes[self.t]
        else:
            d_price = 0.0

        gross = self.n * d_price * rl_config.CONTRACT_SIZE

        # --- Cost on position change ---
        delta = abs(target_n - self.n)
        trade_cost = delta * self.cost_per_side

        reward = gross - trade_cost
        self.equity += reward

        # --- State transition ---
        if target_n != self.n:
            self.n = target_n
            self.bars_held = 0
        else:
            self.bars_held += 1

        self.t += 1
        terminated = self.t >= self.day_end

        info: dict[str, Any] = {
            "n": self.n,
            "equity": self.equity,
            "bars_held": self.bars_held,
            "gross": gross,
            "cost": trade_cost,
            "delta": delta,
        }

        obs = self._get_obs() if not terminated else np.zeros(self.obs_dim)
        return obs, float(reward), terminated, False, info
