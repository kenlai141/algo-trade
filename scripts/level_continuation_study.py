"""Level-cross CONTINUATION trade study (XAUUSD intraday; default M1 window).

Follow-up to scripts/counter_color_study.py, which found every key-level family LEANS
CONTINUATION on M1: after a touch the next bar breaks the touch bar's far extreme more
often than a matched fresh-local-extreme control does (breakout-bar extreme 1:1 race is
the repo's chosen barrier grammar). A probability lean is not a trade - this study asks
whether it survives execution lag, bracket geometry, and cost, judged against the
repo-wide hypothesis-study standard (same gates as asia_breakout_fade / fib_continuation:
2x-cost stress, day-shifted placebo, mirrored-geometry opposite leg, purged walk-forward
sign consistency >= config.STABILITY_MIN_SIGN_CONSISTENCY, Deflated Sharpe > 0.5 at the
honest config.TRIALS).

Pre-registered, never searched:

  trigger     the SAME level-touch events as the counter-colour study (round-50,
              prior-day, session, opening-range, swing-pivot); resistance cross -> LONG,
              support cross -> SHORT; one event per touch episode (matching the study's
              per-group first-touch); touch bar not already inside the flat buffer
  entry       open of the bar AFTER the touch bar (one-bar execution lag; a cross is only
              known once the bar closes, and entering at t+1 close would peek intrabar)
  stop        the touch bar's OPPOSITE extreme (long: touch bar low; short: touch bar high)
              - the break bar's own failure line; R = |fill - stop|
  kill filter R > 3 x ATR(14) as-of the touch bar -> skip (M1 bars are tiny; a runaway
              touch bar whose range dwarfs the tape is not a tradable breakout)
  target      fill +/- K x R, K_GRID=(2,3), PRIMARY_K=2; stop checked BEFORE target on
              every bar (a bar spanning both books the loss); same-day flat: never cross
              the trading-day boundary, exit inside config.FLAT_BUFFER_BARS of the close
  cost        config.COST_PER_SIDE ($/oz) at both fill and exit, in log-return units,
              exactly the sibling studies' convention; stressed at COST_STRESS_MULT x

Controls (both must be beaten by the headline EV):
  P   placebo: the same event type, touch bars shifted by whole trading days (preserves
      each day's serial structure; a raw bar shuffle would fabricate an easy null)
  F   mirrored fade leg: same touches traded the OTHER way with their own mirrored
      geometry (long touch-bar-high stop vs short touch-bar-low stop) - a bare side flip
      on continuation geometry leaves the stop on the profit side and tests nothing

Frame note: ATR(14) here is the continuous cross-day series (never reset per
trading_day) and is read as-of the touch bar; warm-up NaNs simply veto events. On the M1
window (55 days) the purged walk-forward cannot build folds (MIN_TRAIN_DAYS=90) - that
reports as a failed gate, not a pass.

Usage:
    .venv/Scripts/python.exe scripts/level_continuation_study.py
    .venv/Scripts/python.exe scripts/level_continuation_study.py --path XAUUSD_M5_HKT.csv
"""
from __future__ import annotations

import importlib.util as _ilu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config                # noqa: E402
from alpharesearch import data as D             # noqa: E402
from alpharesearch import evaluation as E       # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402

# sibling study module (scripts/ is not a package): load counter_color_study.py so the
# event families are LITERALLY the same functions that produced the continuation lean
_spec = _ilu.spec_from_file_location(
    "counter_color_study", ROOT / "scripts" / "counter_color_study.py")
CCS = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(CCS)

M1_PATH = str(ROOT / "data" / "XAUUSD_M1_HKT.csv")
FAMILIES = ("round-50", "prior-day", "session", "opening-range", "swing-pivot")
K_GRID = (2.0, 3.0)
PRIMARY_K = 2.0
RISK_KILL_ATR = 3.0               # skip events whose touch-bar R exceeds this x ATR(14)
ATR_N = 14
TRIGGER_COLS = ["day", "brk_i", "side", "stop_px", "family"]
TRADE_COLS = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "target_px", "exit_i",
              "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple", "family"]


def load_frame(path: str = M1_PATH) -> pd.DataFrame:
    """load -> trading_day -> sessions -> bar ordinals (the D.prepare grammar on any frame)."""
    bars = D.prepare(path)
    return bars


def _family_masks(bars: pd.DataFrame, fam: str):
    """(resistance, support) touch masks, identical construction to the counter-colour study."""
    H = bars["high"].to_numpy(float)
    L = bars["low"].to_numpy(float)
    O = bars["open"].to_numpy(float)
    C = bars["close"].to_numpy(float)
    prev_H = np.concatenate([[np.nan], H[:-1]])
    prev_L = np.concatenate([[np.nan], L[:-1]])
    atr = M.atr(bars, ATR_N).to_numpy(float)
    if fam == "round-50":
        return CCS.fam_round(H, L, prev_H, prev_L, 50)
    if fam == "round-100":
        return CCS.fam_round(H, L, prev_H, prev_L, 100)
    if fam == "prior-day":
        return CCS.fam_prior_day(bars, H, L)
    if fam == "weekly":
        return CCS.fam_weekly(bars, H, L)
    if fam == "session":
        return CCS.fam_session(bars, H, L)
    if fam == "opening-range":
        return CCS.fam_opening_range(bars, H, L)
    if fam == "swing-pivot":
        return CCS.fam_swing_pivot(bars, H, L, C, atr)
    if fam == "drawn":
        return CCS.fam_drawn(bars, H, L)
    raise ValueError(f"unknown level family {fam!r}")


def find_triggers(bars: pd.DataFrame, families: tuple[str, ...] = FAMILIES) -> pd.DataFrame:
    """One row per tradeable level-cross event: (day, brk_i, side, stop_px, family).

    side is the CONTINUATION direction: +1 long a resistance cross, -1 short a support
    cross. The touch bar must have room outside the flat buffer (its close is the signal).
    """
    b = bars
    n = len(b)
    day = b["trading_day"].to_numpy()
    h, l = b["high"].to_numpy(float), b["low"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    atr = M.atr(b, ATR_N).to_numpy(float)
    rows = []
    for fam in families:
        res, sup = _family_masks(bars, fam)
        for mask, side, stop_pick in ((res, 1.0, l), (sup, -1.0, h)):
            for i in np.nonzero(np.asarray(mask, dtype=bool))[0]:
                if i + 1 >= n or day[i + 1] != day[i] or bfe[i] < config.FLAT_BUFFER_BARS:
                    continue                      # signal bar must have an entry bar and room
                rows.append({"day": day[i], "brk_i": int(i), "side": side,
                             "stop_px": float(stop_pick[i]), "family": fam})
    return pd.DataFrame(rows, columns=TRIGGER_COLS)


def shift_triggers(bars: pd.DataFrame, triggers: pd.DataFrame) -> pd.DataFrame:
    """P control: move every event to the same bar index of the NEXT trading day (the
    day-shifted placebo used by E.placebo_ic - keeps within-day structure, destroys the
    level-timing). Days without that bar index drop out."""
    if triggers.empty:
        return triggers.copy()
    day = bars["trading_day"].to_numpy()
    days = np.unique(day)
    start = dict(zip(days, np.searchsorted(day, days, side="left")))
    nxt = dict(zip(days, list(days[1:]) + [None]))
    bod = bars["bar_of_day"].to_numpy()
    rows = []
    for r in triggers.itertuples():
        d = nxt.get(r.day)
        if d is None:
            continue
        j = start[d] + int(bod[r.brk_i])
        if j >= len(bars) or day[j] != d:
            continue                              # shorter day: no matching ordinal
        rows.append({"day": d, "brk_i": j, "side": r.side,
                     "stop_px": float(bars["low" if r.side > 0 else "high"].iloc[j]),
                     "family": r.family})
    return pd.DataFrame(rows, columns=TRIGGER_COLS)


def walk_continuation(bars: pd.DataFrame, triggers: pd.DataFrame, *, k: float = PRIMARY_K,
                      cost_mult: float = 1.0, direction: str = "join") -> pd.DataFrame:
    """Resolve each trigger to one path-aware round trip (entry open[t+1], touch-bar-extreme
    stop, k*R target, stop-before-target, same-day flat, cost in return units).

    direction='join' trades WITH the cross (the hypothesis); 'fade' is the mirrored control:
    opposite side, stop at the OTHER touch-bar extreme, so its geometry is a real trade and
    not a side-flip on the join's stop.
    """
    if direction not in ("join", "fade"):
        raise ValueError("direction must be 'join' or 'fade'")
    b = bars
    n = len(b)
    o = b["open"].to_numpy(float)
    h = b["high"].to_numpy(float)
    l = b["low"].to_numpy(float)
    c = b["close"].to_numpy(float)
    day = b["trading_day"].to_numpy()
    bfe = b["bar_from_end"].to_numpy()
    atr = M.atr(b, ATR_N).to_numpy(float)
    cps = config.COST_PER_SIDE * cost_mult

    trades = []
    busy_until = -1
    for r in triggers.itertuples():
        bi = int(r.brk_i)
        side = float(r.side) * (1.0 if direction == "join" else -1.0)
        ei = bi + 1
        if ei >= n or day[ei] != day[bi] or bfe[ei] < config.FLAT_BUFFER_BARS:
            continue
        if ei <= busy_until:                       # one live position at a time (per leg)
            continue
        fill, stop = o[ei], float(r.stop_px)
        if not np.isfinite(fill) or not np.isfinite(stop) or fill == stop:
            continue
        risk = abs(fill - stop)
        a = atr[bi]
        if not np.isfinite(a) or a <= 0 or risk > RISK_KILL_ATR * a:
            continue                               # runaway touch bar: not a tradable R
        # fade leg needs its OWN stop at the opposite extreme of the same touch bar
        if direction == "fade":
            stop = h[bi] if side < 0 else l[bi]
            risk = abs(fill - stop)
            if risk <= 0:
                continue
        target = fill + side * k * risk
        exit_i = exit_px = reason = None
        for j in range(ei, n):
            if day[j] != day[ei]:
                exit_i, exit_px, reason = j - 1, c[j - 1], "eod"
                break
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
            if bfe[j] < config.FLAT_BUFFER_BARS or bfe[j] == 0:
                exit_i, exit_px, reason = j, c[j], "flat_close"
                break
        if exit_i is None:
            exit_i, exit_px, reason = n - 1, c[n - 1], "eod"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        busy_until = exit_i
        trades.append({"brk_i": bi, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "target_px": target, "exit_i": exit_i,
                       "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei + 1, "ret_net": gross - cost,
                       "r_multiple": (side * (exit_px - fill) - 2 * cps) / risk,
                       "family": r.family})
    return pd.DataFrame(trades, columns=TRADE_COLS)


def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "avg_hold_bars": np.nan}
    tgt = trades["exit_reason"] == "target"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "avg_hold_bars": round(float(trades["hold_bars"].mean()), 1)}


def run(bars: pd.DataFrame | None = None, *, families: tuple[str, ...] = FAMILIES,
        path: str = M1_PATH, cost_mult: float = 1.0) -> dict:
    """Headline (join, PRIMARY_K) + K-grid sensitivity + per-family transparency + the two
    controls + 2x cost stress + walk-forward sign consistency + DSR verdict."""
    if bars is None:
        bars = load_frame(path)
    config.TRIALS = 0                              # fresh in-process trial count for this study
    trig = find_triggers(bars, families)

    tr_join = walk_continuation(bars, trig, k=PRIMARY_K, cost_mult=cost_mult, direction="join")
    config.TRIALS += 1
    tr_fade = walk_continuation(bars, trig, k=PRIMARY_K, cost_mult=cost_mult, direction="fade")
    config.TRIALS += 1
    tr_placebo = walk_continuation(bars, shift_triggers(bars, trig), k=PRIMARY_K,
                                   cost_mult=cost_mult, direction="join")
    config.TRIALS += 1
    tr_k3 = walk_continuation(bars, trig, k=3.0, cost_mult=cost_mult, direction="join")
    config.TRIALS += 1
    _, s_stress = None, summarize(
        walk_continuation(bars, trig, k=PRIMARY_K,
                          cost_mult=cost_mult * config.COST_STRESS_MULT, direction="join"),
        tag="join/stress2x")

    headline = pd.DataFrame([
        summarize(tr_join, tag="join/primary(k=2)"),
        summarize(tr_k3, tag="join/k=3"),
        summarize(tr_placebo, tag="P/placebo-day-shift"),
        summarize(tr_fade, tag="F/mirrored-fade"),
        s_stress])
    per_family = pd.DataFrame([summarize(tr_join[tr_join["family"] == f], tag=f"join/{f}")
                               for f in families])

    wfrac, wfolds = fold_sign_consistency(bars, tr_join)
    dsr = deflated_trade_sharpe(tr_join)

    def _gt(a, b):        # headline must beat a REAL control; NaN control fails the clause
        return (a == a) and (b == b) and (a > b)

    s_head = headline.iloc[0]
    s_p = headline.iloc[2]
    s_f = headline.iloc[3]
    s_h2 = headline.iloc[4]
    passed = bool(
        s_head["n_trades"] > 0 and s_p["n_trades"] > 0 and s_f["n_trades"] > 0
        and (s_head["ev_net_bps"] == s_head["ev_net_bps"] and s_head["ev_net_bps"] > 0)
        and (s_h2["ev_net_bps"] == s_h2["ev_net_bps"] and s_h2["ev_net_bps"] > 0)
        and _gt(s_head["ev_net_bps"], s_p["ev_net_bps"])
        and _gt(s_head["ev_net_bps"], s_f["ev_net_bps"])
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5))
    verdict = {"supported": passed, "fold_sign_consistency": wfrac, "n_folds": wfolds,
               "dsr": dsr, "ev_stressed_bps": s_h2["ev_net_bps"],
               "n_trials": config.TRIALS, "n_events": int(len(trig))}
    return {"headline": headline, "per_family": per_family, "triggers": trig,
            "trades": tr_join, "verdict": verdict}


def fold_sign_consistency(bars: pd.DataFrame, trades: pd.DataFrame) -> tuple[float, int]:
    """Share of purged walk-forward folds whose trade-stream EV keeps the full-sample sign
    (identical rule to asia_breakout_fade_study.fold_sign_consistency, incl. the >=5-trade
    fold floor and the not-enough-days -> (nan, 0) escape)."""
    if trades.empty:
        return np.nan, 0
    day = bars["trading_day"].to_numpy()
    tday = pd.Series([day[int(i)] for i in trades["entry_i"]])
    overall = np.sign(float(trades["ret_net"].mean()))
    agree = folds = 0
    try:
        for f in E.purged_walk_forward(bars["trading_day"]):
            fold_days = set(pd.Series(day)[f["test_pos"]])
            seg = trades[tday.isin(fold_days).to_numpy()]["ret_net"]
            if len(seg) < 5:
                continue
            folds += 1
            if overall != 0 and np.sign(float(seg.mean())) == overall:
                agree += 1
    except ValueError:
        return np.nan, 0
    return (round(agree / folds, 3) if folds else np.nan), folds


def deflated_trade_sharpe(trades: pd.DataFrame) -> dict:
    """DSR of the per-trade net-return stream at the honest config.TRIALS (sparse-event book
    -> trade-level SR is the deflation unit, per the fade study's convention)."""
    if trades.empty or len(trades) < 20:
        return {"sharpe_trade": np.nan, "dsr": np.nan, "n_trials": config.TRIALS}
    r = trades["ret_net"].to_numpy(float)
    sd = float(r.std())
    if sd == 0:
        return {"sharpe_trade": np.nan, "dsr": np.nan, "n_trials": config.TRIALS}
    sr = float(r.mean()) / sd
    return {"sharpe_trade": round(sr, 4),
            "dsr": round(E.deflated_sharpe(sr, len(r), max(config.TRIALS, 1)), 4),
            "n_trials": config.TRIALS}


def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("LEVEL-CROSS CONTINUATION (enter open[t+1], touch-bar-extreme stop, k*R target, "
          "net of cost)")
    print("=" * 96)
    print(out["headline"].to_string(index=False))
    print("\nper-family (transparency only, not a gate):")
    print(out["per_family"].to_string(index=False))
    v = out["verdict"]
    print(f"\n{v['n_events']} trigger events -> {len(out['trades'])} trades")
    print(f"\nVERDICT: supported = {v['supported']}")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds "
          f"(need >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")
    print(f"  cost-stressed ({config.COST_STRESS_MULT}x) EV = {v['ev_stressed_bps']} bps "
          f"(must stay > 0)")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", default=M1_PATH, help="bar CSV (naive-HKT datetime column)")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    _report(run(families=tuple(a.families), path=a.path, cost_mult=a.cost_mult))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
