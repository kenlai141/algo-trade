"""Full walk-forward RL run on the cached dataset, compared to the signal baseline.

Usage (from repo root):
    .venv/Scripts/python.exe scripts/run_walk_forward_rl.py [--timesteps N] [--folds N]

Writes data_cache/rl_walk_forward.parquet + .csv and prints a per-fold summary.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alpharesearch import config  # noqa: E402
from alpharesearch.rl import config as rl_config  # noqa: E402
from alpharesearch.rl.evaluate import walk_forward_rl  # noqa: E402

CACHE = Path(config.CACHE_DIR)


def load(name: str) -> pd.DataFrame:
    df = pd.read_parquet(CACHE / f"{name}.parquet")
    if "datetime" in df.columns:
        df = df.set_index("datetime").sort_index()
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=rl_config.TOTAL_TIMESTEPS,
                    help="PPO timesteps per fold (spec default: 2,000,000)")
    ap.add_argument("--folds", type=int, default=rl_config.N_FOLDS)
    ap.add_argument("--out-stem", default=str(CACHE / "rl_walk_forward"))
    args = ap.parse_args()

    bars = load("bars")
    feats = load("features_stationary").reindex(bars.index)
    print(f"bars {bars.shape} | features {feats.shape} | "
          f"trading days {bars['trading_day'].nunique()} | "
          f"timesteps/fold {args.timesteps:,} | folds {args.folds}", flush=True)

    t0 = time.time()
    res = walk_forward_rl(
        bars, feats,
        n_folds=args.folds,
        total_timesteps=args.timesteps,
        verbose=1,
    )
    elapsed = time.time() - t0

    out = Path(args.out_stem)
    res.to_parquet(out.with_suffix(".parquet"))
    res.to_csv(out.with_suffix(".csv"), index=False)
    (out.with_suffix(".json")).write_text(json.dumps({
        "elapsed_s": round(elapsed, 1),
        "timesteps_per_fold": args.timesteps,
        "n_folds": args.folds,
    }, indent=2))

    pd.set_option("display.width", 200)
    cols = ["fold", "n_train_days", "n_test_days", "oos_sharpe", "baseline_sharpe",
            "total_pnl", "n_trades", "avg_hold_bars", "win_rate", "oos_max_dd"]
    print(f"\n=== walk_forward_rl done in {elapsed / 60:.1f} min ===")
    print(res[[c for c in cols if c in res.columns]].to_string(index=False))
    if {"oos_sharpe", "baseline_sharpe"} <= set(res.columns):
        wins = (res["oos_sharpe"] > res["baseline_sharpe"]).sum()
        print(f"\nRL beats baseline in {wins}/{len(res)} folds | "
              f"mean RL oos_sharpe {res['oos_sharpe'].mean():.2f} vs "
              f"baseline {res['baseline_sharpe'].mean():.2f}")


if __name__ == "__main__":
    main()
