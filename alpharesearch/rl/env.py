"""Futures-contract trading environment (gymnasium-compatible).

Episode = one trading day. State = (features, position, bars_held, bars_left, time-of-day).
Action = Discrete(3) → {short, flat, long}.
Reward = (gross USD P&L − cost) / REWARD_SCALE_USD − unrealized penalty, i.e. tick-units.
Risk exits: 2.5×ATR adverse excursion from entry force-flats the trade (overrides
min-hold); the EOD flat buffer still applies.
Min-hold constraint: position changes rejected before MIN_HOLD_BARS.
Last-bar guard: a position cannot be (re)opened on the final bar (no phantom entry cost).
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from alpharesearch.market_structure import atr as _atr_wilder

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
        trade_stop_atr: adverse-excursion stop distance in ATR units (0 disables;
            defaults to rl config). A stop exit overrides min_hold.
        reward_scale: USD per reward unit — fixed contract scale, not rolling stats
            (defaults to rl config REWARD_SCALE_USD).
        unreal_penalty_coef: per-bar penalty coefficient on negative cumulative
            unrealized P&L in reward units (0 disables; defaults to rl config).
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
        trade_stop_atr: float | None = None,
        reward_scale: float | None = None,
        unreal_penalty_coef: float | None = None,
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
        self.trade_stop_atr = (
            trade_stop_atr if trade_stop_atr is not None else rl_config.TRADE_STOP_ATR
        )
        self.reward_scale = (
            reward_scale if reward_scale is not None else rl_config.REWARD_SCALE_USD
        )
        self.unreal_penalty_coef = (
            unreal_penalty_coef if unreal_penalty_coef is not None
            else rl_config.UNREAL_PENALTY_COEF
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
        self.entry_price: float | None = None   # fill reference for the live trade
        self.stop_price: float | None = None    # 2.5×ATR adverse level from entry
        self._day_closes: np.ndarray = np.array([])
        self._day_opens: np.ndarray = np.array([])
        self._day_highs: np.ndarray = np.array([])
        self._day_lows: np.ndarray = np.array([])
        self._day_atr: np.ndarray = np.array([])
        self._day_features: pd.DataFrame = pd.DataFrame()

        # Wilder ATR over the full frame (causal; recursion continues across day
        # gaps, so per-day slices need no warm-up of their own). Warm-up NaNs
        # are filled from both sides — with a global series, day slices are
        # already valid except for the very first bars of the dataset.
        atr_series = _atr_wilder(bars, n=rl_config.ATR_WINDOW).ffill().bfill()
        self._atr_all = atr_series.fillna(bars["high"].sub(bars["low"]).median())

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
        self._day_opens = day_bars["open"].to_numpy(dtype=np.float64)
        self._day_highs = day_bars["high"].to_numpy(dtype=np.float64)
        self._day_lows = day_bars["low"].to_numpy(dtype=np.float64)
        self._day_atr = self._atr_all.loc[day_bars.index].to_numpy(dtype=np.float64)
        self._day_features = self.features.loc[day_bars.index].fillna(0.0)

        self.t = 0
        self.n = 0
        self.bars_held = 0
        self.equity = 0.0
        self.entry_price = None
        self.stop_price = None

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

        # --- Flat buffer gate (highest priority for *actions*) ---
        bars_left_after = self.day_end - self.t - 1
        if bars_left_after < self.flat_buffer:
            target_n = 0

        # --- Min-hold gate (only applies when exiting/switching an existing position) ---
        if self.n != 0 and target_n != self.n and self.bars_held < self.min_hold:
            target_n = self.n  # rejected, stay in position

        # --- Last-bar phantom-entry guard ---
        # A position (re)opened at the final bar earns nothing (d_price = 0) and can never
        # be marked or exited before the episode ends, yet would still be charged an entry
        # cost — a phantom. Block any action that would *newly* hold a position on the last
        # bar (fresh entry or reversal). Plain exits and continued holds are left untouched.
        if self.t + 1 >= self.day_end and target_n != 0 and target_n != self.n:
            target_n = 0

        # --- Price path for this bar interval [close[t], close[t+1]] ---
        if self.t + 1 < self.day_end:
            d_price = self._day_closes[self.t + 1] - self._day_closes[self.t]
        else:
            d_price = 0.0

        # --- ATR stop check (risk exit: overrides min-hold and the agent's action) ---
        # The live position fills at close[t] (decision was last bar) and earns the
        # move to close[t+1]; the stop level is tested against bar t+1's intrabar
        # path. A gap through the level fills at the open (worse for the position).
        stopped = False
        if (self.n != 0 and self.stop_price is not None
                and self.trade_stop_atr > 0 and self.t + 1 < self.day_end):
            nxt = self.t + 1
            if self.n == 1 and self._day_lows[nxt] <= self.stop_price:
                fill = min(self._day_opens[nxt], self.stop_price)
                d_price = fill - self._day_closes[self.t]
                stopped = True
            elif self.n == -1 and self._day_highs[nxt] >= self.stop_price:
                fill = max(self._day_opens[nxt], self.stop_price)
                d_price = fill - self._day_closes[self.t]
                stopped = True

        gross = self.n * d_price * rl_config.CONTRACT_SIZE

        # --- Position change / cost ---
        if stopped:
            # the stop exit itself is one side; the (deferred) action cannot re-enter
            # on the same bar — next decision is the next bar
            delta = 1
            trade_cost = delta * self.cost_per_side
            new_n = 0
        else:
            delta = abs(target_n - self.n)
            trade_cost = delta * self.cost_per_side
            new_n = target_n

        # --- Reward in fixed tick-units, with asymmetric adverse-excursion penalty ---
        reward = (gross - trade_cost) / self.reward_scale
        unreal_penalty = 0.0
        if stopped:
            # A force-stop flattens the position, so the generic block below (gated on
            # self.n != 0) would skip the very bar with the deepest excursion. Penalise
            # the stop here at the exit fill — the true adverse low/high, not the
            # possibly-recovered close[t+1] — so the MAE penalty covers the stop bar too.
            # The realised stop loss is already in `gross`; this is only the risk-shaping
            # add-on, measured from entry to the fill.
            if self.unreal_penalty_coef > 0 and self.entry_price is not None:
                stop_unreal = (self.n * (fill - self.entry_price)
                               * rl_config.CONTRACT_SIZE / self.reward_scale)
                if stop_unreal < 0:
                    unreal_penalty = self.unreal_penalty_coef * -stop_unreal
                    reward -= unreal_penalty
            self.n = 0
            self.bars_held = 0
            self.entry_price = None
            self.stop_price = None
        elif new_n != self.n:
            if new_n != 0:
                # entry fills at next bar's close; stop anchored there, sized with
                # the decision bar's ATR (both known-or-fixed at decision time)
                if self.t + 1 < self.day_end:
                    self.entry_price = self._day_closes[self.t + 1]
                    self.stop_price = (self.entry_price
                                       - new_n * self.trade_stop_atr * self._day_atr[self.t]
                                       if self.trade_stop_atr > 0 else None)
                else:
                    self.entry_price = self.stop_price = None
            else:
                self.entry_price = None
                self.stop_price = None
            self.n = new_n
            self.bars_held = 0
        else:
            self.bars_held += 1

        # cumulative unrealized P&L of the live trade at close[t+1], in reward units:
        # adverse excursion is penalized per bar (0 when flat, stopped or favourable)
        if self.n != 0 and self.entry_price is not None and self.unreal_penalty_coef > 0:
            unreal = (self.n * (self._day_closes[self.t + 1] - self.entry_price)
                      * rl_config.CONTRACT_SIZE / self.reward_scale
                      if self.t + 1 < self.day_end else 0.0)
            if unreal < 0:
                unreal_penalty = self.unreal_penalty_coef * -unreal
                reward -= unreal_penalty

        self.equity += reward

        self.t += 1
        terminated = self.t >= self.day_end

        info: dict[str, Any] = {
            "n": self.n,
            "equity": self.equity,
            "bars_held": self.bars_held,
            "gross": gross,
            "cost": trade_cost,
            "delta": delta,
            "stopped": stopped,
            "unreal_penalty": unreal_penalty,
        }

        obs = self._get_obs() if not terminated else np.zeros(self.obs_dim)
        return obs, float(reward), terminated, False, info
