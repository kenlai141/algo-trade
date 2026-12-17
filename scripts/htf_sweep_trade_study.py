"""Trade the HTF sweep in the direction it ACTUALLY sequences (join-sweep / fade-reclaim).

Follows htf_level_seq_study.py, which found that at a higher-timeframe key level (a 3-5x
multiple of the execution frame) the modal path is SWEEP-FIRST (price pushes through the HTF
pool ~64-79% of the time) and the bounce comes AFTER. This study turns that into two tradeable
strategies and judges each against the repo-wide hypothesis-study gates:

    JOIN     enter OPEN[t+1] in the BREAK direction the moment a bar pushes through the HTF
             level by sweep_buf x ATR. Stop = the sweep bar's opposite extreme (its own failure
             line). This rides the dominant swp->swp / swp->rev ordering.
    RECLAIM  wait for the first bar to CLOSE back inside the level after the sweep, then enter
             OPEN[t+1] AGAINST the sweep (fade the failed breakout). Stop = the sweep extreme
             (the liquidity that was just taken). This is the ICT sequence the ordering says is
             the minority that DOES exist (swp->rev).

Both use the same bracket grammar and gates as level_continuation_study.py:
    entry open[t+1]; R = |fill - stop|; target fill +/- k*R (k=2 primary, 3 sensitivity);
    stop checked BEFORE target; kill if R > 3 x ATR(14); same-day flat inside config.FLAT_BUFFER_BARS;
    cost config.COST_PER_SIDE both sides (stressed at config.COST_STRESS_MULT x);
    gates: EV>0, 2x-cost EV>0, beats day-shifted placebo, beats mirrored-opposite leg,
    purged walk-forward fold EV sign-consistency >= config.STABILITY_MIN_SIGN_CONSISTENCY,
    Deflated Sharpe > 0.5 at the honest in-process config.TRIALS.

Level kind: htf-bar = previous completed HTF candle high/low; htf-pivot = confirmed HTF swing.
Frame: default M5 exec with M15 levels (x3); M1 exec with M5 levels (x5) also supported.

Usage:
    .venv/Scripts/python.exe scripts/htf_sweep_trade_study.py --path XAUUSD_M5_HKT.csv --level-rule 15min
    .venv/Scripts/python.exe scripts/htf_sweep_trade_study.py --path data/XAUUSD_M1_HKT.csv --level-rule 5min
"""
from __future__ import annotations

import argparse
import importlib.util as _ilu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import config                 # noqa: E402
from alpharesearch import data as D              # noqa: E402
from alpharesearch import evaluation as E         # noqa: E402
from alpharesearch import market_structure as M   # noqa: E402


def _load(mod, fname):
    spec = _ilu.spec_from_file_location(mod, ROOT / "scripts" / fname)
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CCS = _load("counter_color_study", "counter_color_study.py")
HLS = _load("htf_level_seq_study", "htf_level_seq_study.py")

ATR_N = 14
K_PRIMARY = 2.0
K_ALT = 3.0
RISK_KILL_ATR = 3.0
SWEEP_BUF = 0.15          # push beyond the HTF pool that counts as a genuine sweep (x ATR)
RECLAIM_WIN = 12          # exec bars after the sweep to wait for a close back inside
TRIGGER_COLS = ["day", "brk_i", "side", "stop_px", "family"]
TRADE_COLS = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "target_px", "exit_i",
              "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple", "family"]


def build_triggers(bars: pd.DataFrame, rule: str, kind: str,
                   sweep_buf: float = SWEEP_BUF, reclaim_win: int = RECLAIM_WIN):
    """Return (join_triggers, reclaim_triggers). One sweep per (HTF candle, side)."""
    lv = HLS.build_htf_levels(bars, rule)
    res_lvl = lv["prev_high"] if kind == "htf-bar" else lv["sw_hi"]
    sup_lvl = lv["prev_low"] if kind == "htf-bar" else lv["sw_lo"]
    H = bars["high"].to_numpy(float)
    L = bars["low"].to_numpy(float)
    C = bars["close"].to_numpy(float)
    atr = M.atr(bars, ATR_N).to_numpy(float)
    day = bars["trading_day"].to_numpy()
    bfe = bars["bar_from_end"].to_numpy()
    n = len(bars)
    stamp = bars.index.floor(rule).astype("int64").to_numpy()

    joins, reclaims = [], []
    for lvl, side, tag in ((res_lvl, 1.0, "R"), (sup_lvl, -1.0, "S")):
        ok = np.isfinite(lvl) & np.isfinite(atr) & (atr > 0)
        if side > 0:
            hit = (H >= lvl + sweep_buf * atr) & ok
        else:
            hit = (L <= lvl - sweep_buf * atr) & ok
        sweep_idx = CCS.first_per_group(hit, stamp)     # first push-through per HTF candle
        for i in np.nonzero(sweep_idx)[0]:
            if i + 1 < n and day[i + 1] == day[i] and bfe[i + 1] >= config.FLAT_BUFFER_BARS:
                joins.append({"day": day[i], "brk_i": int(i), "side": side,
                              "stop_px": float(L[i] if side > 0 else H[i]),
                              "family": f"{kind}/{tag}"})
            # reclaim: first CLOSE back inside the level within the window (same trading day)
            for j in range(i + 1, min(i + 1 + reclaim_win, n)):
                if day[j] != day[i]:
                    break
                back = (C[j] < lvl[j]) if side > 0 else (C[j] > lvl[j])
                if back and j + 1 < n and day[j + 1] == day[j] and bfe[j + 1] >= config.FLAT_BUFFER_BARS:
                    reclaims.append({"day": day[j], "brk_i": int(j), "side": -side,
                                     "stop_px": float(H[i] if side > 0 else L[i]),
                                     "family": f"{kind}/{tag}-reclaim"})
                    break
    return (pd.DataFrame(joins, columns=TRIGGER_COLS),
            pd.DataFrame(reclaims, columns=TRIGGER_COLS))


def shift_triggers(bars: pd.DataFrame, trig: pd.DataFrame) -> pd.DataFrame:
    """P placebo: move every signal to the same bar-of-day of the NEXT trading day, recomputing
    the stop as that bar's opposite extreme (keeps within-day structure, destroys the level timing)."""
    if trig.empty:
        return trig.copy()
    day = bars["trading_day"].to_numpy()
    days = np.unique(day)
    start = dict(zip(days, np.searchsorted(day, days, side="left")))
    nxt = dict(zip(days, list(days[1:]) + [None]))
    bod = bars["bar_of_day"].to_numpy()
    H = bars["high"].to_numpy(float)
    L = bars["low"].to_numpy(float)
    rows = []
    for r in trig.itertuples():
        d = nxt.get(r.day)
        if d is None:
            continue
        j = start[d] + int(bod[r.brk_i])
        if j >= len(bars) or day[j] != d:
            continue
        rows.append({"day": d, "brk_i": int(j), "side": float(r.side),
                     "stop_px": float(L[j] if r.side > 0 else H[j]), "family": r.family})
    return pd.DataFrame(rows, columns=TRIGGER_COLS)


def walk_bracket(bars: pd.DataFrame, trig: pd.DataFrame, *, k: float = K_PRIMARY,
                 cost_mult: float = 1.0, flip: bool = False) -> pd.DataFrame:
    """Resolve triggers to path-aware round trips. flip=True trades the OPPOSITE side with its
    own mirrored stop (the geometry control), not a bare sign flip on the same stop."""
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
    trades, busy = [], -1
    for r in trig.itertuples():
        bi = int(r.brk_i)
        side = float(r.side) * (-1.0 if flip else 1.0)
        ei = bi + 1
        if ei >= n or day[ei] != day[bi] or bfe[ei] < config.FLAT_BUFFER_BARS or ei <= busy:
            continue
        fill = o[ei]
        stop = (h[bi] if side < 0 else l[bi]) if flip else float(r.stop_px)
        if not np.isfinite(fill) or not np.isfinite(stop) or fill == stop:
            continue
        risk = abs(fill - stop)
        a = atr[bi]
        if not np.isfinite(a) or a <= 0 or risk > RISK_KILL_ATR * a:
            continue
        target = fill + side * k * risk
        ex_i = ex_px = reason = None
        for j in range(ei, n):
            if day[j] != day[ei]:
                ex_i, ex_px, reason = j - 1, c[j - 1], "eod"
                break
            if side > 0:
                if l[j] <= stop:
                    ex_i, ex_px, reason = j, min(stop, o[j]), "stop"
                elif h[j] >= target:
                    ex_i, ex_px, reason = j, target, "target"
            else:
                if h[j] >= stop:
                    ex_i, ex_px, reason = j, max(stop, o[j]), "stop"
                elif l[j] <= target:
                    ex_i, ex_px, reason = j, target, "target"
            if ex_i is not None:
                break
            if bfe[j] < config.FLAT_BUFFER_BARS or bfe[j] == 0:
                ex_i, ex_px, reason = j, c[j], "flat_close"
                break
        if ex_i is None:
            ex_i, ex_px, reason = n - 1, c[n - 1], "eod"
        gross = side * float(np.log(ex_px / fill))
        cost = cps / fill + cps / ex_px
        busy = ex_i
        trades.append({"brk_i": bi, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "target_px": target, "exit_i": ex_i,
                       "exit_px": float(ex_px), "exit_reason": reason,
                       "hold_bars": ex_i - ei + 1, "ret_net": gross - cost,
                       "r_multiple": (side * (ex_px - fill) - 2 * cps) / risk,
                       "family": r.family})
    return pd.DataFrame(trades, columns=TRADE_COLS)


def fold_sign_consistency(bars: pd.DataFrame, trades: pd.DataFrame) -> tuple[float, int]:
    if trades.empty:
        return np.nan, 0
    day = bars["trading_day"].to_numpy()
    tday = pd.Series([day[int(i)] for i in trades["entry_i"]])
    overall = np.sign(float(trades["ret_net"].mean()))
    agree = folds = 0
    try:
        for f in E.purged_walk_forward(bars["trading_day"]):
            seg = trades[tday.isin(set(pd.Series(day)[f["test_pos"]])).to_numpy()]["ret_net"]
            if len(seg) < 5:
                continue
            folds += 1
            if overall != 0 and np.sign(float(seg.mean())) == overall:
                agree += 1
    except ValueError:
        return np.nan, 0
    return (round(agree / folds, 3) if folds else np.nan), folds


def deflated_trade_sharpe(trades: pd.DataFrame) -> float:
    if trades.empty or len(trades) < 20:
        return np.nan
    r = trades["ret_net"].to_numpy(float)
    sd = float(r.std())
    if sd == 0:
        return np.nan
    return round(E.deflated_sharpe(float(r.mean()) / sd, len(r), max(config.TRIALS, 1)), 4)


def _ev(tr):
    return round(float(tr["ret_net"].mean()) * 1e4, 2) if len(tr) else np.nan


def evaluate(bars, rule, kind, sweep_buf, reclaim_win):
    joins, reclaims = build_triggers(bars, rule, kind, sweep_buf, reclaim_win)
    out = []
    for strat, trig in (("join", joins), ("reclaim", reclaims)):
        head = walk_bracket(bars, trig, k=K_PRIMARY)
        config.TRIALS += 1
        mirror = walk_bracket(bars, trig, k=K_PRIMARY, flip=True)
        config.TRIALS += 1
        placebo = walk_bracket(bars, shift_triggers(bars, trig), k=K_PRIMARY)
        config.TRIALS += 1
        stress = walk_bracket(bars, trig, k=K_PRIMARY, cost_mult=config.COST_STRESS_MULT)
        config.TRIALS += 1
        walk3 = walk_bracket(bars, trig, k=K_ALT)
        config.TRIALS += 1
        wf, nf = fold_sign_consistency(bars, head)
        dsr = deflated_trade_sharpe(head)
        ev, pv, mv, sv = _ev(head), _ev(placebo), _ev(mirror), _ev(stress)
        passed = bool(
            len(head) > 0 and ev == ev and ev > 0 and sv == sv and sv > 0
            and pv == pv and ev > pv and mv == mv and ev > mv
            and wf == wf and wf >= config.STABILITY_MIN_SIGN_CONSISTENCY
            and dsr == dsr and dsr > 0.5)
        out.append({"strategy": strat, "kind": kind, "n_trig": int(len(trig)),
                    "n_trades": int(len(head)), "ev_bps": ev, "k3_bps": _ev(walk3),
                    "stress2x_bps": sv, "placebo_bps": pv, "mirror_bps": mv,
                    "hit%": round(float((head["exit_reason"] == "target").mean() * 100), 1) if len(head) else np.nan,
                    "folds": wf, "n_folds": nf, "dsr": dsr, "supported": passed})
    return pd.DataFrame(out), {"join": joins, "reclaim": reclaims}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", default=str(ROOT / "XAUUSD_M5_HKT.csv"))
    ap.add_argument("--level-rule", default="15min")
    ap.add_argument("--kinds", nargs="+", default=["htf-bar", "htf-pivot"])
    ap.add_argument("--sweep-atr", type=float, default=SWEEP_BUF)
    ap.add_argument("--reclaim-win", type=int, default=RECLAIM_WIN)
    a = ap.parse_args()

    bars = D.prepare(a.path)
    config.TRIALS = 0
    pd.set_option("display.width", 150)
    print(f"\n{a.path}: {len(bars):,} exec bars, HTF level = {a.level_rule}, "
          f"sweep buffer={a.sweep_atr}ATR, reclaim window={a.reclaim_win} bars")
    frames = []
    for kind in a.kinds:
        df, _ = evaluate(bars, a.level_rule, kind, a.sweep_atr, a.reclaim_win)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    print(res.to_string(index=False))
    print(f"\nTrials counted for DSR: {config.TRIALS}")
    print("Gates: EV>0 & 2x-cost EV>0 & beats placebo & beats mirror & folds>=0.60 & DSR>0.5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
