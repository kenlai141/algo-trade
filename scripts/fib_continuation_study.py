"""Fibonacci intraday-Asia retracement continuation event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-07-fib-continuation-design.md
Plan: docs/superpowers/plans/2026-12-07-fib-continuation.md

Join a trend-confirmed resumption out of the 50-61.8% golden pocket of a confirmed intraday
Asia impulse. Risk = 3 x prior-day ATR(300) (frozen, day-constant), target k*R, stop-before-target
worst case, flat at the trading-day end. Gated behind C1 mode-inversion and C2 base-rate placebo,
purged walk-forward sign consistency and Deflated Sharpe. Single owner of all scoring; returns
DataFrames so a notebook renders the exact objects this checker used.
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
from alpharesearch import data as D              # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402
from asia_breakout_fade_study import (           # noqa: E402
    load_frames, fold_sign_consistency, deflated_strategy_sharpe)

# Pre-registered, never searched (spec §1). ADX is a GATE only, not a risk input.
ADX_GRID = (20.0, 25.0, 30.0)
PRIMARY_ADX = 25.0
K_GRID = (2.0, 3.0)
PRIMARY_K = 2.0
RISK_ATR_MULT = 3.0
POCKET_LO, POCKET_HI = 0.50, 0.618
POCKET_TOL_ATR = 0.10        # deep-boundary slack, in atr300_ref units (spec §3 tol)
SWING_K = 3                  # market_structure confirmation lag
BRACKET_COLS = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "target_px", "exit_i",
                "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]


# --------------------------------------------------------------------- references
def add_refs(bars: pd.DataFrame, *, ema_span: int = 250, atr_n: int = 300,
             adx_n: int = 14) -> pd.DataFrame:
    """Attach strictly prior-day, day-constant references + causal hourly ADX (spec §2).

    A day may only ever see the day before it: the EMA250 / ATR(300) values are the
    *previous* trading day's last printed value, mapped back onto every bar of the day.
    This makes both non-null from the Asia open (except the first day -> NaN, correct
    warm-up) and constant across the session, so neither the trend gate nor 1R drifts
    with the bars being traded. ADX reuses the features causal-hourly pattern (shift(1)
    so an unfinished hour is never exposed)."""
    out = bars.copy()
    day = out["trading_day"]
    c = out["close"]
    ema = c.ewm(span=ema_span, adjust=False).mean()
    atr = M.atr(out, atr_n)
    dlast_ema = ema.groupby(day).last()
    dlast_atr = atr.groupby(day).last()
    out["ema250_ref"] = day.map(dlast_ema.shift(1))
    out["atr300_ref"] = day.map(dlast_atr.shift(1))
    slope = (dlast_ema - dlast_ema.shift(1)) / dlast_atr.shift(1)
    # shift(1) AGAIN: the raw slope is stamped at day d using day d's own closing EMA, so day d
    # must read slope[d-1] (= (ema[d-1]-ema[d-2])/atr[d-1]) to never see its own bars.
    out["ema250_slope_ref"] = day.map(slope.shift(1))
    h1 = D.aggregate(out, "60min")
    adx_h1 = M.adx(h1, adx_n).shift(1)
    stamp = (out.index - pd.Timedelta(hours=1)).floor("60min")
    out["adx_14_h1"] = stamp.map(adx_h1["adx"]).to_numpy()
    return out


# ----------------------------------------------------------------------- impulses
def asia_impulses(bars: pd.DataFrame, *, k: int = SWING_K) -> pd.DataFrame:
    """Confirmed in-Asia pivot pairs -> candidate impulse legs (spec §3 step 1).

    Uses market_structure.swings, whose marks are 1 only at a *confirmed* pivot (the
    trailing k bars stay NaN, so a pivot is never usable before k later bars prove it).
    An impulse is a consecutive opposite-kind pair inside one trading day's Asia session:
    low->high = up (direction +1), high->low = down (direction -1). end_i is the extreme
    (second) pivot bar; the retracement is searched strictly after it (once confirmed)."""
    sw = M.swings(bars, k)
    day = bars["trading_day"].to_numpy()
    sess = bars["session"].astype(str).to_numpy()
    hi = bars["high"].to_numpy(float)
    lo = bars["low"].to_numpy(float)
    hmark = sw["swing_high_mark"].to_numpy(float)
    lmark = sw["swing_low_mark"].to_numpy(float)

    piv = []
    for i in range(len(bars)):
        if sess[i] != "asia":
            continue
        if hmark[i] == 1.0:
            piv.append((i, day[i], "H", hi[i]))
        elif lmark[i] == 1.0:
            piv.append((i, day[i], "L", lo[i]))

    rows = []
    for (i0, d0, k0, p0), (i1, d1, k1, p1) in zip(piv, piv[1:]):
        if d0 != d1 or k0 == k1:
            continue
        if k0 == "L":
            direction, lo_i, hi_i, lo_px, hi_px = 1, i0, i1, p0, p1
        else:
            direction, hi_i, lo_i, hi_px, lo_px = -1, i0, i1, p0, p1
        R = hi_px - lo_px
        if R <= 0:
            continue
        rows.append({"day": d0, "direction": direction, "start_i": i0, "end_i": i1,
                     "lo_i": lo_i, "hi_i": hi_i, "lo_px": lo_px, "hi_px": hi_px, "R": R})
    return pd.DataFrame(rows, columns=["day", "direction", "start_i", "end_i",
                                       "lo_i", "hi_i", "lo_px", "hi_px", "R"])


def find_fib_events(bars: pd.DataFrame, impulses: pd.DataFrame, *,
                    adx_gate: float) -> pd.DataFrame:
    """Per impulse: retrace into the golden pocket, then a resumption bar, then the trend gate.

    Causal (spec §3): the pocket bounds use only the impulse's confirmed pivots; the retracement
    scan starts at end_i + SWING_K, i.e. once the extreme pivot has finished confirming (a pivot
    marked at bar e is only knowable at e + k), so the reference high/low and R are never seen
    before they exist. The confirm bar must come strictly after the deepest retrace bar; the gate
    is read as-of the confirm bar. Blow-through past the 61.8% bound (plus tol) before resuming
    kills the setup (price kept going, no reversal). One event max per impulse per side."""
    b = bars
    n = len(b)
    day = b["trading_day"].to_numpy()
    sess = b["session"].astype(str).to_numpy()
    h, l, c = b["high"].to_numpy(float), b["low"].to_numpy(float), b["close"].to_numpy(float)
    adx = b["adx_14_h1"].to_numpy(float)
    ema = b["ema250_ref"].to_numpy(float)
    slope = b["ema250_slope_ref"].to_numpy(float)
    atr = b["atr300_ref"].to_numpy(float)

    rows = []
    for r in impulses.itertuples():
        d, direction, R = r.day, int(r.direction), float(r.R)
        run_ext = int(r.end_i)          # bar holding the deepest retrace low (long) / high (short)
        touched = False
        ci = None
        # scan starts once the extreme pivot is confirmed (end_i + SWING_K), never before
        for j in range(int(r.end_i) + SWING_K, n):
            if day[j] != d or sess[j] != "asia":
                break
            if direction > 0:
                shallow = r.hi_px - POCKET_LO * R
                deep = r.hi_px - POCKET_HI * R - POCKET_TOL_ATR * atr[j]
                if l[j] < l[run_ext]:
                    run_ext = j
                if not touched and l[j] <= shallow:
                    touched = True
                if touched:
                    if l[j] < deep:                     # breached the pocket -> no reversal
                        ci = None
                        break
                    if j > run_ext and c[j] > h[run_ext]:   # resumption beyond the retrace bar
                        ci = j
                        break
            else:
                shallow = r.lo_px + POCKET_LO * R
                deep = r.lo_px + POCKET_HI * R + POCKET_TOL_ATR * atr[j]
                if h[j] > h[run_ext]:
                    run_ext = j
                if not touched and h[j] >= shallow:
                    touched = True
                if touched:
                    if h[j] > deep:
                        ci = None
                        break
                    if j > run_ext and c[j] < l[run_ext]:
                        ci = j
                        break
        if ci is None or not np.isfinite(atr[ci]):
            continue
        if direction > 0:
            ok = adx[ci] >= adx_gate and c[ci] > ema[ci] and slope[ci] > 0
        else:
            ok = adx[ci] >= adx_gate and c[ci] < ema[ci] and slope[ci] < 0
        if not ok:
            continue
        rows.append({"day": d, "impulse_dir": direction, "confirm_i": ci, "side": float(direction),
                     "R": R, "start_i": int(r.start_i), "end_i": int(r.end_i)})
    return pd.DataFrame(rows, columns=["day", "impulse_dir", "confirm_i", "side", "R",
                                       "start_i", "end_i"])


# --------------------------------------------------------------------- bracket walk
def _day_end_index(bars: pd.DataFrame) -> np.ndarray:
    """Positional index of the last bar of each bar's own trading day (forced-flat anchor)."""
    day = bars["trading_day"].to_numpy()
    last: dict = {}
    for i, d in enumerate(day):
        last[d] = i
    return np.array([last[d] for d in day], dtype=np.int64)


def walk_fib_trades(bars: pd.DataFrame, events: pd.DataFrame, *, k: float,
                    cost_mult: float = 1.0, invert: bool = False) -> pd.DataFrame:
    """Resolve each event to one round trip under the universal bracket, risk = 3*atr300_ref.

    Differs from the continuation/ICT walkers only in that the risk unit is the PRIOR-DAY,
    DAY-CONSTANT ATR(300) (spec §7(c)); geometry, stop-before-target worst case, entry
    open[t+1], day-end flat and the no-overlap busy walker are identical, so EV/R stay
    internally comparable across ADX arms and controls."""
    b = bars
    n = len(b)
    o, h, l, c = (b[col].to_numpy(float) for col in ("open", "high", "low", "close"))
    day = b["trading_day"].to_numpy()
    bfe = b["bar_from_end"].to_numpy()
    atr = b["atr300_ref"].to_numpy(float)
    cps = config.COST_PER_SIDE * cost_mult
    dend = _day_end_index(b)

    trades = []
    busy = -1
    # walk in temporal order so the no-overlap reduction is "first in time wins" and reproducible
    for r in events.sort_values("confirm_i").itertuples():
        di = int(r.confirm_i)
        side = float(r.side) * (-1.0 if invert else 1.0)
        ei = di + 1
        if ei <= busy or ei >= n or day[ei] != day[di]:
            continue
        if bfe[ei] < config.FLAT_BUFFER_BARS or not np.isfinite(atr[ei]):
            continue
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
        hi = int(dend[ei])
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
        trades.append({"brk_i": di, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "target_px": target, "exit_i": exit_i,
                       "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
        busy = exit_i
    return pd.DataFrame(trades, columns=BRACKET_COLS)


# ------------------------------------------------------------------- summary / controls
def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    """Headline row for one scored variant. Empty -> n_trades=0, NaNs elsewhere. flat_share is
    the §7(a) diagnostic: how much of the book closed on the day-end cap, not the bracket."""
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "median_hold_bars": np.nan, "flat_share": np.nan}
    tgt = trades["exit_reason"] == "target"
    flat = trades["exit_reason"] == "flat_close"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "median_hold_bars": float(trades["hold_bars"].median()),
            "flat_share": round(float(flat.mean()), 3)}


def placebo_events(bars: pd.DataFrame, events: pd.DataFrame, *, adx_gate: float,
                   seed: int = 0, cap: int | None = None) -> pd.DataFrame:
    """C2 base-rate: trend-gated Asia bars that are NOT event confirms, matched in count.

    Deterministic (fixed seed -> same bars every run). Deliberately NOT a permutation of the
    events — a fresh sample of qualifying non-event bars, so the placebo tests the same-session
    base rate rather than the events relabelled (the repo's known placebo pitfall)."""
    b = bars
    n = len(b)
    sess = b["session"].astype(str).to_numpy()
    bfe = b["bar_from_end"].to_numpy()
    c = b["close"].to_numpy(float)
    adx = b["adx_14_h1"].to_numpy(float)
    ema = b["ema250_ref"].to_numpy(float)
    slope = b["ema250_slope_ref"].to_numpy(float)
    atr = b["atr300_ref"].to_numpy(float)
    used = set(int(x) for x in events["confirm_i"]) if len(events) else set()
    cand = []
    for i in range(n):
        if sess[i] != "asia" or bfe[i] < config.FLAT_BUFFER_BARS or not np.isfinite(atr[i]):
            continue
        if not np.isfinite(adx[i]) or adx[i] < adx_gate or i in used:
            continue
        if c[i] > ema[i] and slope[i] > 0:
            cand.append((i, 1.0))
        elif c[i] < ema[i] and slope[i] < 0:
            cand.append((i, -1.0))
    m = cap if cap is not None else int(len(events))
    if m == 0 or not cand:
        return pd.DataFrame([], columns=["confirm_i", "side"])
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cand), size=min(m, len(cand)), replace=False)
    rows = [{"confirm_i": cand[t][0], "side": cand[t][1]} for t in sorted(pick)]
    return pd.DataFrame(rows, columns=["confirm_i", "side"])


def stage1_counts(impulses: pd.DataFrame, events_by_adx: dict) -> pd.DataFrame:
    """Testability gate (spec §5): per ADX arm, impulse count and surviving setup count, and a
    flag for whether the primary arm clears the >=20-trade Deflated-Sharpe floor."""
    rows = []
    for adx in ADX_GRID:
        ev = events_by_adx[adx]
        rows.append({"adx_gate": adx, "n_impulses": int(len(impulses)),
                     "n_events": int(len(ev)),
                     "testable": bool(len(ev) >= 20)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ battery
def _scored_events(bars, impulses, adx):
    return find_fib_events(bars, impulses, adx_gate=adx)


def run(bars: pd.DataFrame | None = None, *, cost_mult: float = 1.0,
        seed: int = 0) -> dict:
    """The §5/§6 battery as a verdict dict. Primary cell = (adx=25, k=2, both). Nothing is
    tuned out-of-sample; the 20/30 ADX arms are logged sensitivity, not alternate shots at a
    pass; a clean null or an insufficient-event sample is a valid, derived verdict."""
    if bars is None:
        bars = load_frames()
    if "atr300_ref" not in bars.columns or "adx_14_h1" not in bars.columns:
        bars = add_refs(bars)

    impulses = asia_impulses(bars, k=SWING_K)
    events_by_adx = {adx: _scored_events(bars, impulses, adx) for adx in ADX_GRID}
    stage1 = stage1_counts(impulses, events_by_adx)

    grid = []
    for adx in ADX_GRID:
        ev = events_by_adx[adx]
        for k in K_GRID:
            tr = walk_fib_trades(bars, ev, k=k, cost_mult=cost_mult)
            config.TRIALS += 1
            grid.append(summarize(tr, tag=f"adx{adx:g}/k{k:g}"))
    grid = pd.DataFrame(grid)

    pev = events_by_adx[PRIMARY_ADX]
    ptr = walk_fib_trades(bars, pev, k=PRIMARY_K, cost_mult=cost_mult)      # primary book
    inv = summarize(walk_fib_trades(bars, pev, k=PRIMARY_K, cost_mult=cost_mult,
                                    invert=True), tag="inversion")
    config.TRIALS += 1
    plc = summarize(walk_fib_trades(bars, placebo_events(bars, pev, adx_gate=PRIMARY_ADX,
                                   seed=seed), k=PRIMARY_K, cost_mult=cost_mult), tag="placebo")
    config.TRIALS += 1
    stress = summarize(walk_fib_trades(bars, pev, k=PRIMARY_K,
                                       cost_mult=cost_mult * config.COST_STRESS_MULT),
                       tag="stress2x")
    controls = pd.DataFrame([{"cut": "primary", **summarize(ptr, tag="primary")},
                             {"cut": "inversion", **inv}, {"cut": "placebo", **plc}])

    wfrac, wfolds = fold_sign_consistency(bars, ptr)
    dsr = deflated_strategy_sharpe(ptr)
    testable = bool(len(ptr) >= 20)

    def _gt(a, bb):
        return (a == a) and (bb == bb) and (a > bb)

    ev1 = float(grid.loc[grid["tag"] == f"adx{PRIMARY_ADX:g}/k{PRIMARY_K:g}",
                         "ev_net_bps"].iloc[0])
    passed = bool(
        testable
        and int(len(ptr)) > 0 and ev1 == ev1 and ev1 > 0
        and (stress["ev_net_bps"] == stress["ev_net_bps"] and stress["ev_net_bps"] > 0)
        and _gt(ev1, inv["ev_net_bps"]) and _gt(ev1, plc["ev_net_bps"])
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5))
    verdict = {"supported": passed, "testable": testable, "n_events_primary": int(len(pev)),
               "fold_sign_consistency": wfrac, "n_folds": wfolds, "dsr": dsr,
               "ev_stressed_bps": stress["ev_net_bps"], "n_trials": config.TRIALS,
               "mode_inversion_bps": inv["ev_net_bps"], "placebo_bps": plc["ev_net_bps"]}
    return {"grid": grid, "controls": controls, "stage1": stage1, "trades": ptr, "verdict": verdict}


def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("FIBONACCI INTRADAY-ASIA RETRACEMENT CONTINUATION  (3xATR(300) bracket, net of MGC cost)")
    print("=" * 96)
    print("stage-1 frequency / testability:")
    print(out["stage1"].to_string(index=False))
    print("\nvariant grid (adx x k):")
    print(out["grid"].to_string(index=False))
    print("\nmatched controls (primary geometry adx=25/k=2):")
    print(out["controls"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}  (testable = {v['testable']}, "
          f"primary events = {v['n_events_primary']})")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds "
          f"(need >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")
    print(f"  cost-stressed ({config.COST_STRESS_MULT}x) primary EV = {v['ev_stressed_bps']} bps")
    print(f"  C1 inversion = {v['mode_inversion_bps']} bps | C2 placebo = {v['placebo_bps']} bps")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    _report(run(cost_mult=a.cost_mult))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
