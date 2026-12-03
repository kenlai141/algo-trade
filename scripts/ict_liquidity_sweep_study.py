"""ICT liquidity-sweep reversal — two-stage, control-gated event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-04-ict-liquidity-sweep-design.md
Plan: docs/superpowers/plans/2026-12-04-ict-liquidity-sweep.md

Fade a sweep-and-reclaim of an equal-high/low liquidity pool: a bar pierces a
swing-pivot pool then the next bar closes back inside (false break / stop hunt);
enter the fade at open[t+2] with a frozen 1R = 3xATR(300), target k*R (k in {2,3}),
stop checked before target, flat at the trading-day end. Stage 1 compares the
first-touch reversal rate to a deterministic matched-control base rate; Stage 2 gates
the net-EV grid behind inversion + placebo + walk-forward + Deflated Sharpe.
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

from alpharesearch import config                       # noqa: E402
from alpharesearch import market_structure as M        # noqa: E402
from asia_breakout_fade_study import (                 # noqa: E402
    load_frames, fold_sign_consistency, deflated_strategy_sharpe,
)
from asia_break_continuation_study import add_atr300   # noqa: E402

PIVOT_K = 3
TAU_ATR = 0.25
CLUSTER_LOOKBACK = 276
ATR_N_TOL = 14
ATR_N_RISK = 300
RISK_ATR_MULT = 3.0
K_GRID = (2.0, 3.0)


def prep(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach the risk ATR(300); tolerance ATR(14) is computed inside find_pools."""
    return add_atr300(bars, n=ATR_N_RISK)


def _day_last_index(bars: pd.DataFrame) -> np.ndarray:
    """Positional index of the last bar of each bar's own trading_day."""
    day = bars["trading_day"].to_numpy()
    n = len(bars)
    last: dict = {}
    for i in range(n):
        last[day[i]] = i
    return np.array([last[day[i]] for i in range(n)], dtype=np.int64)


def find_pools(bars, *, k=PIVOT_K, tau_atr=TAU_ATR, atr_n=ATR_N_TOL,
               lookback=CLUSTER_LOOKBACK):
    """Per-bar standing equal-high / equal-low liquidity pools from confirmed swings.
    A pool is the last two same-side pivots (by pivot index) that are (a) confirmed by
    bar t (pivot_index + k <= t), (b) within `lookback` bars of t, and (c) within
    `tau_atr * ATR(atr_n)` of each other. Level = max (highs, resistance) / min (lows,
    support). Strictly causal: only pivots whose confirmation bar is <= t are visible.
    Returns (pool_high, pool_low) float arrays, NaN where no pool stands."""
    import bisect
    n = len(bars)
    sw = M.swings(bars, k)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    a = M.atr(bars, atr_n).to_numpy(float)
    mh = sw["swing_high_mark"].to_numpy(float)
    ml = sw["swing_low_mark"].to_numpy(float)

    def arrays(mark, prices):
        idx = np.nonzero(mark == 1.0)[0]                 # pivot bars (marks are NaN in trailing k)
        return idx.astype(np.int64), prices[idx]

    idx_h, px_h = arrays(mh, h)
    idx_l, px_l = arrays(ml, l)
    pool_high = np.full(n, np.nan)
    pool_low = np.full(n, np.nan)

    def scan(idx, px, pool, extreme):
        for t in range(n):
            at = a[t]
            if not np.isfinite(at) or at <= 0:
                continue
            hi = bisect.bisect_right(idx, t - k)         # pivots confirmed by t
            lo = bisect.bisect_left(idx, t - lookback)   # pivots still in the window
            if hi - lo < 2:
                continue
            w = px[lo:hi]                                # oldest -> newest confirmed, fresh
            if abs(w[-1] - w[-2]) <= tau_atr * at:
                pool[t] = extreme(w[-1], w[-2])

    scan(idx_h, px_h, pool_high, max)
    scan(idx_l, px_l, pool_low, min)
    return pool_high, pool_low


def find_sweeps(bars, pool_high, pool_low):
    """Sweep-and-reclaim events. High pool: high[t] > pool_high[t] AND close[t+1] <
    pool_high[t] -> fade SHORT (side=-1). Low pool mirrors -> fade LONG (side=+1).
    Entry at open[t+2]; require t+2 in the same trading day and outside FLAT_BUFFER_BARS.
    One event per side per (rounded pool level, day): the first only. Strict pierce.
    Columns: day, sweep_i, confirm_i, entry_i, side, pool_level."""
    n = len(bars)
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    day = bars["trading_day"].to_numpy()
    bfe = bars["bar_from_end"].to_numpy()
    rows, seen = [], set()
    for t in range(1, n - 2):
        ok_entry = (day[t + 2] == day[t]) and (bfe[t + 2] >= config.FLAT_BUFFER_BARS)
        if not ok_entry:
            continue
        ph = pool_high[t]
        if np.isfinite(ph) and h[t] > ph and c[t + 1] < ph:
            key = (day[t], "h", round(float(ph), 1))
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[t], "sweep_i": t, "confirm_i": t + 1,
                             "entry_i": t + 2, "side": -1.0, "pool_level": float(ph)})
        pl = pool_low[t]
        if np.isfinite(pl) and l[t] < pl and c[t + 1] > pl:
            key = (day[t], "l", round(float(pl), 1))
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[t], "sweep_i": t, "confirm_i": t + 1,
                             "entry_i": t + 2, "side": 1.0, "pool_level": float(pl)})
    cols = ["day", "sweep_i", "confirm_i", "entry_i", "side", "pool_level"]
    return pd.DataFrame(rows, columns=cols)
def walk_sweep_trades(bars, events, *, k, direction="fade", cost_mult=1.0):
    """Resolve each event to one fixed-bracket round trip. Entry at open[entry_i];
    1R = RISK_ATR_MULT * ATR(300) frozen at the entry bar; stop = fill - side*R;
    target = fill + side*k*R; stop checked before target each bar (worst case); flat at
    the entry bar's trading-day end. direction 'join' mirrors side (C1 inversion); the
    bracket is symmetric so no separate stop branch is needed. Returns one row per trade."""
    if direction not in ("fade", "join"):
        raise ValueError("direction must be 'fade' or 'join'")
    n = len(bars)
    o, h, l, c = (bars[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    atr = bars["atr300"].to_numpy(float)
    bfe = bars["bar_from_end"].to_numpy()
    cps = config.COST_PER_SIDE * cost_mult
    day_last = _day_last_index(bars)

    trades = []
    for r in events.itertuples():
        ei = int(r.entry_i)
        orig_side = float(r.side)
        side = orig_side if direction == "fade" else -orig_side
        if ei >= n or not np.isfinite(atr[ei]) or bfe[ei] < config.FLAT_BUFFER_BARS:
            continue
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or fill <= 0 or not np.isfinite(risk) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
        hi = min(int(day_last[ei]), n - 1)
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
        if exit_i is None:
            exit_i, exit_px, reason = hi, c[hi], "flat_close"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk
        trades.append({"entry_i": ei, "side": orig_side, "trade_side": side,
                       "entry_px": fill, "stop_px": stop, "target_px": target,
                       "exit_i": exit_i, "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
    cols = ["entry_i", "side", "trade_side", "entry_px", "stop_px", "target_px",
            "exit_i", "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]
    return pd.DataFrame(trades, columns=cols)
def contest_hit(bars, i, side, *, mult=1.0, day_last=None):
    """+1 (reversal) if the fade direction moves `mult*R` first, 0.0 if adverse first,
    NaN if unresolved by the trading-day end. On a bar spanning both, adverse books first.
    `day_last` may be a precomputed _day_last_index(bars) array to avoid the O(n) rebuild
    on every call (the caller loops this over thousands of events/controls)."""
    n = len(bars)
    o, h, l = (bars[x].to_numpy(float) for x in ("open", "high", "low"))
    atr = bars["atr300"].to_numpy(float)
    if i >= n or not np.isfinite(atr[i]) or atr[i] <= 0:
        return np.nan
    fill = o[i]
    R = mult * RISK_ATR_MULT * atr[i]
    up, dn = fill + R, fill - R
    if day_last is None:
        day_last = _day_last_index(bars)
    hi = min(int(day_last[i]), n - 1)
    for j in range(i, hi + 1):
        if side > 0:
            if l[j] <= dn:
                return 0.0
            if h[j] >= up:
                return 1.0
        else:
            if h[j] >= up:
                return 0.0
            if l[j] <= dn:
                return 1.0
    return np.nan


def control_entries(bars, sweeps, pool_high, pool_low, *, stride=12):
    """Deterministic matched-control entries: same trading days as events; bars where no
    pool stands at t (pool_high/pool_low both NaN) AND not within one day of an event's
    sweep/confirm/entry; emit BOTH sides so the base rate is direction-symmetric. `stride`
    thins ~every 30 min for a comparable event count."""
    if sweeps.empty:
        return pd.DataFrame(columns=["entry_i", "side", "day"])
    n = len(bars)
    day = bars["trading_day"].to_numpy()
    bfe = bars["bar_from_end"].to_numpy()
    event_days = set(sweeps["day"])
    blocked = set()
    for r in sweeps.itertuples():
        blocked.update(range(max(0, r.sweep_i), min(n, r.entry_i + 1)))
    rows = []
    for t in range(1, n - 1):
        if day[t] not in event_days or t in blocked:
            continue
        if np.isfinite(pool_high[t]) or np.isfinite(pool_low[t]):
            continue
        if bfe[t] < config.FLAT_BUFFER_BARS:
            continue
        if t % stride != 0:
            continue
        for s in (1.0, -1.0):
            rows.append({"entry_i": t, "side": s, "day": day[t]})
    return pd.DataFrame(rows, columns=["entry_i", "side", "day"])


def two_proportion_z(p1, n1, p2, n2):
    """Signed z for (p1 - p2); NaN on any empty/no-variance group."""
    if not (n1 > 0 and n2 > 0) or not (p1 == p1 and p2 == p2):
        return np.nan
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    if p in (0.0, 1.0):
        return np.nan
    se = float(np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)))
    return (p1 - p2) / se if se > 0 else np.nan


def stage1(bars, sweeps, control):
    """Reversal rate on sweep events (their own fade side) vs the matched-control base rate
    (both sides pooled). Pre-registered gate: p_event > p_base and one-sided z >= 2.0."""
    day_last = _day_last_index(bars)          # hoisted: contest_hit is called per event/control
    ev = [contest_hit(bars, int(r.entry_i), float(r.side), day_last=day_last) for r in sweeps.itertuples()]
    ev = [x for x in ev if x == x]
    cb = [contest_hit(bars, int(r.entry_i), float(r.side), day_last=day_last) for r in control.itertuples()]
    cb = [x for x in cb if x == x]
    p_event = float(np.mean(ev)) if ev else np.nan
    p_base = float(np.mean(cb)) if cb else np.nan
    z = two_proportion_z(p_event, len(ev), p_base, len(cb))
    passed = bool(p_event == p_event and p_base == p_base and p_event > p_base and z == z and z >= 2.0)
    return {"p_event": p_event, "n_event": len(ev), "p_base": p_base,
            "n_base": len(cb), "z": z, "passed": passed}
def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "median_hold_bars": np.nan}
    tgt = trades["exit_reason"] == "target"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "median_hold_bars": float(trades["hold_bars"].median())}


def run(bars: pd.DataFrame | None = None, cost_mult: float = 1.0) -> dict:
    """Prep -> pools -> sweeps + control -> Stage 1 -> Stage-2 grid (k in K_GRID), C1 join,
    C2 control book, 2x cost stress, walk-forward sign consistency, Deflated Sharpe, and the
    derived all-clauses verdict (Stage-1 gate is required)."""
    if bars is None:
        bars = load_frames()
    if "atr300" not in bars.columns:
        bars = prep(bars)
    pool_high, pool_low = find_pools(bars)
    sweeps = find_sweeps(bars, pool_high, pool_low)
    control = control_entries(bars, sweeps, pool_high, pool_low)
    s1 = stage1(bars, sweeps, control)

    def variant(ev, k, direction, mult, count=True):
        tr = walk_sweep_trades(bars, ev, k=k, direction=direction, cost_mult=mult)
        if count:
            config.TRIALS += 1
        return tr, summarize(tr, tag=f"{'fade' if direction=='fade' else 'join'}/k{k:g}")

    primary = sweeps[sweeps["side"].notna()] if not sweeps.empty else sweeps
    trP, sP = variant(primary, 2.0, "fade", cost_mult)                 # PRIMARY
    _, s3 = variant(primary, 3.0, "fade", cost_mult)
    _, s_join = variant(primary, 2.0, "join", cost_mult)               # C1 inversion
    ctrl_tr, s_ctrl = variant(control, 2.0, "fade", cost_mult)         # C2 base-rate book
    _, s_stress = variant(primary, 2.0, "fade", cost_mult * config.COST_STRESS_MULT, count=False)

    wfrac, wfolds = fold_sign_consistency(bars, trP) if len(trP) else (np.nan, 0)
    dsr = deflated_strategy_sharpe(trP) if len(trP) else {"dsr": np.nan}

    def _gt(a, b):
        return (a == a) and (b == b) and (a > b)

    reasons = []
    if not s1["passed"]:
        reasons.append(f"stage1 reversal rate {s1['p_event']} vs base {s1['p_base']} z={s1['z']}")
    if not (sP["ev_net_bps"] == sP["ev_net_bps"] and sP["ev_net_bps"] > 0):
        reasons.append(f"primary EV not positive: {sP['ev_net_bps']} bps")
    if not (s_stress["ev_net_bps"] == s_stress["ev_net_bps"] and s_stress["ev_net_bps"] > 0):
        reasons.append(f"EV not positive at {config.COST_STRESS_MULT}x cost: {s_stress['ev_net_bps']} bps")
    if not _gt(sP["ev_net_bps"], s_join["ev_net_bps"]):
        reasons.append("fade does not beat continuation (C1)")
    if not _gt(sP["ev_net_bps"], s_ctrl["ev_net_bps"]):
        reasons.append("fade does not beat base-rate control book (C2)")
    if not (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY):
        reasons.append(f"fold sign consistency {wfrac} < {config.STABILITY_MIN_SIGN_CONSISTENCY}")
    if not (dsr.get("dsr") == dsr.get("dsr") and dsr["dsr"] > 0.5):
        reasons.append(f"deflated Sharpe {dsr.get('dsr')} <= 0.5")
    supported = (not reasons) and sP["n_trades"] > 0
    verdict = {"supported": bool(supported), "reasons": reasons, "stage1": s1,
               "fold_sign_consistency": wfrac, "n_folds": wfolds, "dsr": dsr,
               "n_trials": config.TRIALS}

    grid = pd.DataFrame([sP, s3])
    controls = pd.DataFrame([sP, s_join, s_ctrl])
    per_side = (pd.DataFrame([summarize(trP[trP["side"] == sd],
                          tag=f"primary/{'long' if sd > 0 else 'short'}") for sd in (1.0, -1.0)])
                if len(trP) else pd.DataFrame([sP]))
    return {"grid": grid, "controls": controls, "per_side": per_side, "stage1": s1,
            "trades": trP, "sweeps": sweeps, "verdict": verdict}


def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("ICT LIQUIDITY-SWEEP REVERSAL  (fade equal-high/low sweep-reclaim, 3xATR(300) bracket, net of MGC cost)")
    print("=" * 96)
    s1 = out["stage1"]
    print(f"STAGE 1  reversal P(+1R before -1R): event={s1['p_event']} (n={s1['n_event']}) "
          f"vs base={s1['p_base']} (n={s1['n_base']})  z={s1['z']}  passed={s1['passed']}")
    print("\nstage-2 variant grid (primary = fade/k2):")
    print(out["grid"].to_string(index=False))
    print("\nmatched controls (primary geometry k2):")
    print(out["controls"].to_string(index=False))
    print("\nper-side (transparency only, not a gate):")
    print(out["per_side"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}")
    for r in v["reasons"]:
        print(f"  - failed: {r}")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    _report(run(cost_mult=a.cost_mult))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
