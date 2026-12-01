"""PPO training loop for the futures trading environment."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from . import config as rl_config
from .env import FuturesTradingEnv


# --------------------------------------------------------------------- callback

class EarlyStopOnNegativeSharpe(BaseCallback):
    """Stop training if validation Sharpe < 0 for `patience` consecutive evaluations.

    Args:
        eval_env: environment to run deterministic rollouts on.
        eval_freq: call the check every `eval_freq` environment steps.
        patience: number of consecutive negative evaluations before stopping.
    """

    def __init__(
        self,
        eval_env: FuturesTradingEnv,
        eval_freq: int,
        patience: int = 5,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.patience = patience
        self._neg_count = 0

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True
        s = _greedy_sharpe(self.model, self.eval_env)  # type: ignore[attr-defined]
        if self.verbose:
            self.logger.record("eval/sharpe", s)
            self.logger.dump(self.num_timesteps)
        self._neg_count = self._neg_count + 1 if s < 0 else 0
        return self._neg_count < self.patience


# --------------------------------------------------------------------- helpers

def _greedy_sharpe(model: PPO, env: FuturesTradingEnv) -> float:
    """Run one full episode deterministically, return per-bar Sharpe scaled to a day."""
    rewards: list[float] = []
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        rewards.append(reward)
        done = terminated or truncated
    r = np.asarray(rewards, dtype=np.float64)
    if r.std() == 0 or len(r) < 2:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(rl_config.BARS_PER_DAY))


# ---------------------------------------------------------------- public API

def train_agent(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    train_days: list,
    val_days: list | None = None,
    *,
    total_timesteps: int = rl_config.TOTAL_TIMESTEPS,
    n_steps: int | None = None,
    batch_size: int | None = None,
    seed: int = rl_config.SEED,
    checkpoint_dir: Path = rl_config.CHECKPOINT_DIR,
    verbose: int = 0,
) -> PPO:
    """Train a PPO agent on the given trading days.

    Args:
        bars: full prepared bar frame (OHLCV + trading_day + bar_from_end).
        features: feature frame (stationarized), aligned to bars index.
        train_days: list of trading_day values the agent trains on.
        val_days: optional list of trading_day values used for early stopping.
        total_timesteps: max PPO rollout steps.
        n_steps: rollout buffer length (defaults to rl_config.N_STEPS).
        batch_size: mini-batch size (defaults to rl_config.BATCH_SIZE).
        seed: random seed for reproducibility.
        checkpoint_dir: directory to save the model zip.
        verbose: SB3 verbosity level (0=silent, 1=progress, 2=detailed).

    Returns:
        Trained PPO model.
    """
    n_steps = n_steps or rl_config.N_STEPS
    batch_size = batch_size or rl_config.BATCH_SIZE

    env = Monitor(FuturesTradingEnv(
        bars=bars, features=features, trading_days=train_days,
    ))

    model = PPO(
        "MlpPolicy",
        env,
        gamma=rl_config.GAMMA,
        learning_rate=rl_config.LEARNING_RATE,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=rl_config.N_EPOCHS,
        clip_range=rl_config.CLIP_RANGE,
        ent_coef=rl_config.ENTROPY_BONUS,
        vf_coef=rl_config.VF_COEF,
        max_grad_norm=rl_config.MAX_GRAD_NORM,
        seed=seed,
        policy_kwargs={"net_arch": rl_config.POLICY_NET},
        verbose=verbose,
    )

    callbacks: list[BaseCallback] = []
    if val_days:
        eval_env = FuturesTradingEnv(
            bars=bars, features=features, trading_days=val_days,
        )
        callbacks.append(EarlyStopOnNegativeSharpe(
            eval_env=eval_env,
            eval_freq=n_steps * 5,
            patience=5,
            verbose=verbose,
        ))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.learn(total_timesteps=total_timesteps, callback=callbacks or None)
    model.save(checkpoint_dir / "ppo_agent")
    return model
