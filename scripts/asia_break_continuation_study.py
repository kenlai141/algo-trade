"""Asia prior-day break CONTINUATION — fixed 3xATR(300) risk bracket event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-03-asia-break-continuation-design.md
Plan: docs/superpowers/plans/2026-12-03-asia-break-continuation.md

Join the Asia close-beyond of the prior trading day's high (long) / low (short), risk a
frozen 1R = 3xATR(300), target k*R (k in {2,3}), two holding modes (run across day
boundaries; flat at session end). Gated behind a geometry-mirrored fade control (C1) and a
non-Asia placebo (C2), purged walk-forward sign consistency and Deflated Sharpe.
Reuses the fade study's causal trigger and evaluation helpers; returns DataFrames.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config                 # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402
from asia_breakout_fade_study import (           # noqa: E402
    load_frames, add_prev_day_levels, add_ema100, find_breakouts,
    fold_sign_consistency, deflated_strategy_sharpe,
)

ATR_N = 300
RISK_ATR_MULT = 3.0
K_GRID = (2.0, 3.0)


def add_atr300(bars: pd.DataFrame, n: int = ATR_N) -> pd.DataFrame:
    """Wilder ATR(n) on M5 (default 300). min_periods=n so the first n-1 bars are NaN."""
    out = bars.copy()
    out["atr300"] = M.atr(out, n)
    return out


def _session_end_index(bars: pd.DataFrame) -> np.ndarray:
    """For each bar, the positional index of the LAST bar of its own (trading_day,
    session) group. Used by the 'session' holding mode to flat at the session end."""
    sess = bars["session"].astype(str).to_numpy()
    day = bars["trading_day"].to_numpy()
    n = len(bars)
    last: dict = {}
    for i in range(n):
        last[(day[i], sess[i])] = i
    return np.array([last[(day[i], sess[i])] for i in range(n)], dtype=np.int64)


def walk_continuation_trades(bars: pd.DataFrame, breakouts: pd.DataFrame, *,
                             k: float, hold: str, direction: str = "join",
                             cost_mult: float = 1.0) -> pd.DataFrame:
    """Resolve each trigger to one fixed-bracket round trip.

    k        : target multiple of 1R (2.0 or 3.0).
    hold     : 'run' (hold across day boundaries, cap ~1 trading day) or
               'session' (flat at the entry bar's own session end).
    direction: 'join' trades WITH the break (continuation); 'fade' trades against it (C1).
               Because the bracket is symmetric (stop = fill - side*risk), flipping `side`
               mirrors the geometry automatically — no separate stop branch.
               `breakouts` is already session-filtered upstream by find_breakouts.

    Worst-case: stop checked before target on every bar. Entry at open[t+1].
    """
    if hold not in ("run", "session"):
        raise ValueError("hold must be 'run' or 'session'")
    if direction not in ("join", "fade"):
        raise ValueError("direction must be 'join' or 'fade'")
    b = bars
    n = len(b)
    o, h, l, c = (b[col].to_numpy(float) for col in ("open", "high", "low", "close"))
    atr = b["atr300"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    sess = b["session"].astype(str).to_numpy()
    cps = config.COST_PER_SIDE * cost_mult
    sess_end = _session_end_index(b)

    trades = []
    for r in breakouts.itertuples():
        bi = int(r.brk_i)
        fade_side = float(r.side)                       # find_breakouts stores the FADE side
        side = -fade_side if direction == "join" else fade_side
        ei = bi + 1
        if ei >= n or not np.isfinite(atr[ei]):         # warm-up / out of range
            continue
        # risk is frozen at the entry bar's ATR(300); ret_net is independent of `risk`
        # (only r_multiple uses it), so this cannot inflate the gated EV.
        if hold == "session":
            if sess[ei] != sess[bi] or bfe[ei] < config.FLAT_BUFFER_BARS:
                continue                                # cannot flat at a session end
            hi = int(sess_end[ei])
        else:                                           # run: cap at ~1 trading day
            hi = min(n - 1, ei + config.BARS_PER_DAY - 1)
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
        exit_i = exit_px = reason = None
        for j in range(ei, hi + 1):
            if side > 0:
                if l[j] <= stop:
                    exit_i, exit_px, reason = j, min(stop, o[j]), "stop"
                elif h[j] >= target:
                    exit_i, exit_px, reason = j, target, "target"
            else:
                if h[j] >= stop:
                    exit_i, exit_px, reason = j, max(stop, o[j]), "stop"
                elif l[j] <= target:
                    exit_i, exit_px, reason = j, target, "target"
            if exit_i is not None:
                break
        if exit_i is None:                              # bracket never resolved -> time exit
            exit_i, exit_px, reason = hi, c[hi], "flat_close"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk
        trades.append({"brk_i": bi, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "target_px": target, "exit_i": exit_i,
                       "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
    cols = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "target_px", "exit_i",
            "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]
    return pd.DataFrame(trades, columns=cols)


def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    """Headline row for one scored variant. Empty -> n_trades=0, NaNs elsewhere."""
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "median_hold_bars": np.nan,
                "eod_or_flat_share": np.nan}
    tgt = trades["exit_reason"] == "target"
    flat = trades["exit_reason"] == "flat_close"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "median_hold_bars": float(trades["hold_bars"].median()),
            "eod_or_flat_share": round(float(flat.mean()), 3)}


def run(bars: pd.DataFrame | None = None, cost_mult: float = 1.0) -> dict:
    """Pre-registered primary (Mode A / 2R join) + 3 sensitivity combos + C1 fade +
    C2 non-Asia placebo, a 2x cost stress, walk-forward sign consistency, Deflated
    Sharpe, and the §6 all-clauses verdict on the primary book."""
    if bars is None:
        bars = add_atr300(add_ema100(add_prev_day_levels(load_frames())))
    elif "atr300" not in bars.columns:
        bars = add_atr300(add_ema100(add_prev_day_levels(bars)))
    brk_asia = find_breakouts(bars, session="asia")
    brk_non = find_breakouts(bars, session="nonasia")

    def variant(k, hold, direction, sess, mult, count=True):
        bk = brk_asia if sess == "asia" else brk_non
        tr = walk_continuation_trades(bars, bk, k=k, hold=hold, direction=direction,
                                      cost_mult=mult)
        if count:
            config.TRIALS += 1
        return tr, summarize(tr, tag=f"{sess}/{direction}/k{k:g}/{hold}")

    tr_A2, s_A2 = variant(2.0, "run", "join", "asia", cost_mult)          # PRIMARY
    _, s_A3 = variant(3.0, "run", "join", "asia", cost_mult)
    _, s_S2 = variant(2.0, "session", "join", "asia", cost_mult)
    _, s_S3 = variant(3.0, "session", "join", "asia", cost_mult)
    _, s_c1 = variant(2.0, "run", "fade", "asia", cost_mult)              # C1
    _, s_c2 = variant(2.0, "run", "join", "nonasia", cost_mult)           # C2
    _, s_h2 = variant(2.0, "run", "join", "asia",
                      cost_mult * config.COST_STRESS_MULT, count=False)   # stress

    grid = pd.DataFrame([s_A2, s_A3, s_S2, s_S3])
    controls = pd.DataFrame([s_A2, s_c1, s_c2])
    per_side = (pd.DataFrame([summarize(tr_A2[tr_A2["side"] == sd],
                          tag=f"primary/{'long' if sd > 0 else 'short'}") for sd in (1, -1)])
                if len(tr_A2) else pd.DataFrame([s_A2]))

    wfrac, wfolds = fold_sign_consistency(bars, tr_A2)
    dsr = deflated_strategy_sharpe(tr_A2)

    def _gt(a, b):
        return (a == a) and (b == b) and (a > b)

    passed = bool(
        s_A2["n_trades"] > 0 and s_c1["n_trades"] > 0 and s_c2["n_trades"] > 0
        and (s_A2["ev_net_bps"] == s_A2["ev_net_bps"] and s_A2["ev_net_bps"] > 0)
        and (s_h2["ev_net_bps"] == s_h2["ev_net_bps"] and s_h2["ev_net_bps"] > 0)
        and _gt(s_A2["ev_net_bps"], s_c1["ev_net_bps"])
        and _gt(s_A2["ev_net_bps"], s_c2["ev_net_bps"])
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5))
    verdict = {"supported": passed, "fold_sign_consistency": wfrac, "n_folds": wfolds,
               "dsr": dsr, "ev_stressed_bps": s_h2["ev_net_bps"], "n_trials": config.TRIALS}
    return {"grid": grid, "controls": controls, "per_side": per_side,
            "trades": tr_A2, "verdict": verdict}


def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("ASIA PRIOR-DAY BREAK CONTINUATION  (3xATR(300) bracket, net of MGC cost)")
    print("=" * 96)
    print("variant grid (primary = asia/join/k2/run):")
    print(out["grid"].to_string(index=False))
    print("\nmatched controls (primary geometry A/2R):")
    print(out["controls"].to_string(index=False))
    print("\nper-side (transparency only, not a gate):")
    print(out["per_side"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds "
          f"(need >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")
    print(f"  cost-stressed ({config.COST_STRESS_MULT}x) primary EV = {v['ev_stressed_bps']} bps")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    _report(run(cost_mult=a.cost_mult))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
