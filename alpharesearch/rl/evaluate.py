"""Walk-forward evaluation for the RL agent. Reuses purged_walk_forward fold logic."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from alpharesearch import config as parent_config
from alpharesearch import evaluation as E

from . import config as rl_config
from .env import FuturesTradingEnv
from .train import train_agent


# ------------------------------------------------------------------- metrics

def _extract_trade_pnls(positions: np.ndarray, rewards: np.ndarray) -> list[float]:
    """Group consecutive same-position bars into trades, return per-trade P&L list."""
    if len(positions) == 0:
        return []
    trades: list[float] = []
    current_pos = positions[0]
    cum = 0.0
    for i in range(len(positions)):
        if positions[i] != current_pos:
            if current_pos != 0:
                trades.append(cum)
            current_pos = positions[i]
            cum = float(rewards[i])
        else:
            cum += float(rewards[i])
    if current_pos != 0:
        trades.append(cum)
    return trades


# ------------------------------------------------------------- single-fold eval

def evaluate_agent(
    model: PPO,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    test_days: list,
) -> dict:
    """Run the trained agent deterministically over test_days, collect metrics.

    Args:
        model: trained PPO model.
        bars: full prepared bar frame.
        features: feature frame aligned to bars.
        test_days: list of trading_day Timestamps to evaluate on.

    Returns:
        dict with keys: oos_sharpe, oos_max_dd, n_trades, avg_hold_bars,
        win_rate, total_pnl.
    """
    env = FuturesTradingEnv(
        bars=bars, features=features, trading_days=test_days,
    )
    all_rewards: list[float] = []
    all_positions: list[int] = []

    for day_idx in range(len(test_days)):
        obs, _ = env.reset(options={"day_idx": day_idx})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            all_rewards.append(reward)
            all_positions.append(info["n"])
            done = terminated or truncated

    rewards = np.asarray(all_rewards, dtype=np.float64)
    positions = np.asarray(all_positions, dtype=np.float64)
    n_bars = len(rewards)

    if n_bars < 2:
        return {"oos_sharpe": np.nan, "oos_max_dd": np.nan,
                "n_trades": 0, "avg_hold_bars": 0.0,
                "win_rate": np.nan, "total_pnl": 0.0}

    # Annualised Sharpe on dollar-per-bar rewards (scale-invariant vs log-return Sharpe)
    r_mean, r_std = float(rewards.mean()), float(rewards.std())
    oos_sharpe = (
        r_mean / r_std * float(np.sqrt(parent_config.BARS_PER_YEAR))
        if r_std > 0 else np.nan
    )

    # Max drawdown of cumulative equity (starts at 0, can go negative)
    equity = np.cumsum(rewards)
    peak = np.maximum.accumulate(equity)
    max_dd = float((equity - peak).min())  # worst drawdown in reward units (ticks)

    # Trade counts: position changes (including entries and exits)
    changes = np.diff(positions, prepend=0.0)
    n_trades = int((np.abs(changes) > 0).sum())

    # Average hold bars per trade
    avg_hold = float(n_bars / n_trades) if n_trades > 0 else 0.0

    # Win rate: fraction of trades with positive cumulative P&L
    trade_pnls = _extract_trade_pnls(positions, rewards)
    win_rate = (
        float(np.mean([p > 0 for p in trade_pnls]))
        if trade_pnls else np.nan
    )

    return {
        "oos_sharpe": oos_sharpe,
        "oos_max_dd": max_dd,
        "n_trades": n_trades,
        "avg_hold_bars": avg_hold,
        "win_rate": win_rate,
        "total_pnl": float(rewards.sum()),
    }


# ------------------------------------------------------------------ baseline

def run_signal_baseline(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    train_days: list,
    test_days: list,
    feature_name: str | None = None,
) -> dict:
    """Run the existing threshold+band signal on the same fold for comparison.

    Uses the log-return backtest (parent config cost model). Sharpe is scale-invariant,
    so this number is directly comparable to the RL agent's dollar-based Sharpe.

    Feature selection is train-window-only (highest |IC| on the calibration data, same
    purged boundary as the RL fold) so the baseline gets a genuine shot at the OOS window
    instead of defaulting to an arbitrary column that may never trade.

    Args:
        feature_name: which feature to use. None = pick best train IC.
    """
    from alpharesearch import signals as S
    from alpharesearch.data import label_scale, make_labels

    train_mask = bars["trading_day"].isin(train_days)
    test_mask = bars["trading_day"].isin(test_days)

    if not train_mask.any() or not test_mask.any():
        return {"baseline_sharpe": np.nan, "baseline_feature": None}

    labels = make_labels(bars)
    lab_col = labels[f"label_{parent_config.PRIMARY_HORIZON}"]

    calib_end = bars.index[train_mask][-1]
    if feature_name is None:
        # features_stationary is already causally z-scored -> standardise=False
        scan = E.ic_by_column(features.loc[train_mask], lab_col.loc[train_mask],
                              standardise=False)
        feature_name = str(scan["feature"].iloc[0]) if len(scan) else features.columns[0]

    sig = S.make_signal(
        feats=features,
        label=lab_col,
        price=bars["close"],
        feature=feature_name,
        # labels are ATR-unit (data.make_labels): net the threshold search against the
        # hurdle in the same units, not the price-converted legacy one
        scale=label_scale(bars),
        calib_end=calib_end,
    )
    pos = sig["position"].loc[test_mask]
    if not (pos != 0).any():
        # band never triggered OOS: flat strategy, zero Sharpe — a finding, not a bug
        return {"baseline_sharpe": 0.0, "baseline_feature": feature_name}
    bt = E.backtest(
        position=pos,
        close=bars["close"].loc[test_mask],
        cost_per_side=parent_config.COST_PER_SIDE,
    )
    return {"baseline_sharpe": E.sharpe(bt["pnl_net"]),
            "baseline_feature": feature_name}


# --------------------------------------------------------------- walk-forward

def walk_forward_rl(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    n_folds: int | None = None,
    total_timesteps: int | None = None,
    *,
    feature_name: str | None = None,
    checkpoint_dir: Path | None = None,
    **train_kwargs,
) -> pd.DataFrame:
    """Train and evaluate one RL agent per purged walk-forward fold.

    Reuses `evaluation.purged_walk_forward` for fold boundaries, so the purge
    and embargo logic (protecting against label overlap and slow-feature leakage)
    is the same as the rule-based pipeline.

    Args:
        bars: full prepared frame with 'trading_day' column.
        features: feature frame aligned to bars index.
        n_folds: number of WF folds (defaults to rl_config.N_FOLDS).
        total_timesteps: PPO timesteps per fold.
        feature_name: which feature for the baseline (defaults to first).
        checkpoint_dir: override checkpoint directory.
        **train_kwargs: forwarded to train_agent.

    Returns:
        DataFrame with columns: fold, train_start, train_end, test_start, test_end,
        oos_sharpe, oos_max_dd, n_trades, avg_hold_bars, win_rate, total_pnl,
        baseline_sharpe.
    """
    n_folds = n_folds or rl_config.N_FOLDS
    total_timesteps = total_timesteps or rl_config.TOTAL_TIMESTEPS
    ckpt_dir = checkpoint_dir or rl_config.CHECKPOINT_DIR

    folds = list(E.purged_walk_forward(bars["trading_day"], n_folds=n_folds))
    results: list[dict] = []

    for fold in folds:
        # Extract day lists from (start_day, end_day) tuples
        all_days = bars["trading_day"].drop_duplicates().sort_values()
        tr_lo, tr_hi = fold["train_days"]
        te_lo, te_hi = fold["test_days"]

        train_day_list = list(all_days[(all_days >= tr_lo) & (all_days <= tr_hi)])
        test_day_list = list(all_days[(all_days >= te_lo) & (all_days <= te_hi)])

        if not train_day_list or not test_day_list:
            continue

        model = train_agent(
            bars=bars,
            features=features,
            train_days=train_day_list,
            total_timesteps=total_timesteps,
            checkpoint_dir=ckpt_dir / f"fold_{fold['fold']}",
            **train_kwargs,
        )

        rl_metrics = evaluate_agent(model, bars, features, test_day_list)
        baseline = run_signal_baseline(
            bars, features, train_day_list, test_day_list, feature_name
        )

        results.append({
            "fold": fold["fold"],
            "train_start": str(tr_lo),
            "train_end": str(tr_hi),
            "test_start": str(te_lo),
            "test_end": str(te_hi),
            "n_train_days": len(train_day_list),
            "n_test_days": len(test_day_list),
            **rl_metrics,
            **baseline,
        })

    return pd.DataFrame(results)
