"""Multi-timeframe REVERSE-THEN-SWEEP at higher-timeframe key levels.

Follow-up to counter_color_study.py's single-frame follow-through. There the "sweep" was the
touch bar's OWN extreme -- a 1-minute tick, not liquidity. This script honours the actual
stop-hunt structure: the KEY LEVEL lives on a HIGHER timeframe that is a 3-5x multiple of the
execution frame (M1 -> M5, M5 -> M15), and the sweep is a push THROUGH that HTF level (the
stop cluster resting beyond a completed HTF candle / confirmed HTF swing), while the reverse
is a bounce measured on the execution frame.

For every higher-timeframe key level the execution frame first touches, the next `look`
execution bars are decomposed into an ordering:

    rev->swp   bounce away from the HTF level first, THEN push through it  (the hypothesis)
    swp->rev   push through the HTF level first, THEN the counter-move      (the modal path)
    rev only   a bounce that never sweeps within the window                 (clean fade)
    swp only   a break that never reverses                                  (pure breakout)
    neither    stayed inside both lines

`rev-first%` = rev->swp + rev only = how often the fade is paid before any liquidity run.
The reference control is a plain execution-frame local extreme (a fresh 20-bar high/low), the
same conditioning benchmark used everywhere else in the repo: a level only earns the narrative
if its rev-first% beats the control's, not merely if the path exists.

Two HTF level kinds:
    htf-bar     the previous COMPLETED higher-timeframe candle's high / low
    htf-pivot   the most recent CONFIRMED higher-timeframe swing high / low (market_structure)

Usage:
    .venv/Scripts/python.exe scripts/htf_level_seq_study.py --path data/XAUUSD_M1_HKT.csv --level-rule 5min
    .venv/Scripts/python.exe scripts/htf_level_seq_study.py --path XAUUSD_M5_HKT.csv --level-rule 15min
"""
from __future__ import annotations

import argparse
import importlib.util as _ilu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

from alpharesearch import data as D              # noqa: E402
from alpharesearch import market_structure as M   # noqa: E402

_spec = _ilu.spec_from_file_location(
    "counter_color_study", ROOT / "scripts" / "counter_color_study.py")
CCS = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(CCS)

EPS = CCS.EPS
LEVEL_KINDS = ("htf-bar", "htf-pivot")


def build_htf_levels(exec_df: pd.DataFrame, rule: str, swing_k: int = 3) -> dict[str, np.ndarray]:
    """Per execution bar, the standing higher-timeframe key levels (causal: only a COMPLETED
    HTF candle or a CONFIRMED HTF swing is visible; the forming candle's extremes are never used)."""
    htf = D.aggregate(exec_df, rule)
    htf["prev_high"] = htf["high"].shift(1)
    htf["prev_low"] = htf["low"].shift(1)
    sw = M.swings(htf, swing_k)
    htf["sw_hi"] = sw["last_swing_high"]
    htf["sw_lo"] = sw["last_swing_low"]
    stamp = exec_df.index.floor(rule)
    return {name: stamp.map(htf[name]).to_numpy(float)
            for name in ("prev_high", "prev_low", "sw_hi", "sw_lo")}


def first_touch_per_htf(exec_df, level, side, rule):
    """First execution bar inside each HTF candle to reach that HTF level from the correct
    side (resistance: wick up through; support: wick down through). One event per HTF bar/side."""
    if level is None:
        return np.zeros(len(exec_df), dtype=bool)
    H = exec_df["high"].to_numpy(float)
    L = exec_df["low"].to_numpy(float)
    stamp = pd.Series(exec_df.index.floor(rule).astype("int64").to_numpy())
    if side > 0:
        hit = (H >= level) & np.isfinite(level)
    else:
        hit = (L <= level) & np.isfinite(level)
    return CCS.first_per_group(hit, stamp.to_numpy())


def _seq_line(name, mask, level, side, H, L, C, atr, look, rev_atr, sweep_buf):
    """Same first-passage ordering as counter_color_study._seq_row, but the SWEEP line is the
    explicit higher-timeframe level (+ a small buffer), not the touch bar's own extreme."""
    idx = np.nonzero(np.asarray(mask, dtype=bool))[0]
    cats = {"rev->swp": 0, "swp->rev": 0, "rev only": 0, "swp only": 0, "neither": 0}
    nd = 0
    for t in idx:
        a = atr[t]
        lv = level[t]
        if t + 1 >= len(H) or not np.isfinite(a) or a <= 0 or not np.isfinite(lv):
            continue
        if side > 0:
            sw_line, rv_line = lv + sweep_buf * a, C[t] - rev_atr * a
        else:
            sw_line, rv_line = lv - sweep_buf * a, C[t] + rev_atr * a
        fr = fs = None
        for i in range(t + 1, min(len(H), t + 1 + look)):
            if side > 0:
                if fr is None and L[i] <= rv_line:
                    fr = i
                if fs is None and H[i] >= sw_line:
                    fs = i
            else:
                if fr is None and H[i] >= rv_line:
                    fr = i
                if fs is None and L[i] <= sw_line:
                    fs = i
            if fr is not None and fs is not None:
                break
        if fr is not None and fs is not None:
            cats["rev->swp" if fr < fs else "swp->rev"] += 1
        elif fr is not None:
            cats["rev only"] += 1
        elif fs is not None:
            cats["swp only"] += 1
        else:
            cats["neither"] += 1
        nd += 1
    pct = lambda k: round(cats[k] / nd * 100, 1) if nd else "-"
    row = {"path": f"{'R' if side > 0 else 'S'}  {name}", "n": nd}
    row.update({k: pct(k) for k in cats})
    row["rev-first%"] = (round((cats["rev->swp"] + cats["rev only"]) / nd * 100, 1)
                         if nd else "-")
    return row


def run(exec_df, rule, kind, look, rev_atr, sweep_buf, swing_k):
    H = exec_df["high"].to_numpy(float)
    L = exec_df["low"].to_numpy(float)
    C = exec_df["close"].to_numpy(float)
    atr = M.atr(exec_df, 14).to_numpy(float)
    lv = build_htf_levels(exec_df, rule, swing_k)
    res_lvl = lv["prev_high"] if kind == "htf-bar" else lv["sw_hi"]
    sup_lvl = lv["prev_low"] if kind == "htf-bar" else lv["sw_lo"]
    res = first_touch_per_htf(exec_df, res_lvl, +1, rule)
    sup = first_touch_per_htf(exec_df, sup_lvl, -1, rule)

    ctrl_up, ctrl_dn = CCS.fresh_local_extreme(H, L)
    rows = [
        CCS._seq_row("control (exec new 20-bar high)", ctrl_up, H, L, C, atr, +1, look, rev_atr),
        CCS._seq_row("control (exec new 20-bar low)", ctrl_dn, H, L, C, atr, -1, look, rev_atr),
        _seq_line(f"{kind} level", res, res_lvl, +1, H, L, C, atr, look, rev_atr, sweep_buf),
        _seq_line(f"{kind} level", sup, sup_lvl, -1, H, L, C, atr, look, rev_atr, sweep_buf),
    ]
    return pd.DataFrame(rows)


def _ratio_note(path: str, rule: str) -> str:
    exec_df_head = pd.read_csv(path, parse_dates=["datetime"], nrows=40)["datetime"]
    step = int(np.median(np.diff(exec_df_head.to_numpy()) // np.timedelta64(1, "m")))
    rmin = int(pd.Timedelta(rule).total_seconds() // 60)
    return f"execution {step}m -> key level {rule} ({rmin // step}x)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", default=str(ROOT / "XAUUSD_M5_HKT.csv"))
    ap.add_argument("--level-rule", default="15min", help="higher-timeframe bar (e.g. 5min, 15min)")
    ap.add_argument("--seq-look", type=int, default=24, help="execution bars after touch to scan")
    ap.add_argument("--rev-atr", type=float, default=0.5, help="bounce size in exec-ATR units")
    ap.add_argument("--sweep-atr", type=float, default=0.1, help="push beyond the HTF level, in ATR")
    ap.add_argument("--swing-k", type=int, default=3, help="HTF swing confirmation lag")
    a = ap.parse_args()

    exec_df = D.prepare(a.path)
    print(f"\n{a.path}: {len(exec_df):,} exec bars   {_ratio_note(a.path, a.level_rule)}   "
          f"look={a.seq_look} bars, reverse>={a.rev_atr}ATR, sweep buffer={a.sweep_atr}ATR")
    for kind in LEVEL_KINDS:
        print(f"\n=== key level = {kind} ===")
        print(run(exec_df, a.level_rule, kind, a.seq_look, a.rev_atr, a.sweep_atr, a.swing_k)
              .to_string(index=False))
    print("\n  rev->swp = bounce then run the HTF pool (the hypothesis). If a level's rev-first% "
          "does not\n  beat the exec new-extreme control's, the stop-hunt ordering is plain "
          "momentum conditioning.")


if __name__ == "__main__":
    main()
