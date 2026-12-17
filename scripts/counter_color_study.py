"""Counter-colour & follow-through at key levels, on XAUUSD intraday data.

The observation to test: "when price hits a key level there is a counter-colour bar --
can I trade the reversal?"  This script answers it as a raw occurrence/probability
question only (no stops, no targets, no P&L), and does it for EVERY common level family
against a matched control, because the whole lesson of `sr_spotcheck.py` is that a level
touch is also, by construction, a bar sitting at a fresh local extreme -- so the all-bar
base rate is the WRONG benchmark. A level only earns a reversal edge if it beats the
same-direction behaviour of a plain new high/low.

Level families (each yields a resistance touch, price pushed UP to it, and a support
touch, price pushed DOWN to it):

    round-50 / round-100   wick pierces a $50 / $100 grid boundary
    prior-day              first touch of yesterday's high / low in the session
    swing-pivot            a CONFIRMED swing high/low (k=3), departed then re-tested
    session                first touch of the prior session(s) extreme this trading day
    opening-range          first post-OR return to the opening-range high / low
    weekly                 first touch of last week's high / low in this week
    drawn                  a hand-drawn level from annotations/drawn_levels.csv

Two metrics per touch, both compared to the local-extreme control (a fresh 20-bar
high/low that did NOT touch the level):

  * COLOUR      P(touch bar is counter-colour), P(next bar is counter-colour) -- vs the
                unconditional ~50/50 flip. A reversal-looking colour is mostly selection
                bias: defining the event by the push into the level makes the touch bar
                the SAME colour as the push.
  * PRICE       P(next bar breaks the touch bar's HIGH) vs P(... LOW), i.e. does price
                actually follow through. `rev lean pp` = reversal break% - continuation
                break%; >0 reversed, <0 continued. The verdict is the EXCESS lean of the
                real touch over its control: positive excess = the level genuinely fades.

Usage:
    .venv/Scripts/python.exe scripts/counter_color_study.py                    # M1 window
    .venv/Scripts/python.exe scripts/counter_color_study.py --path XAUUSD_M5_HKT.csv
    .venv/Scripts/python.exe scripts/counter_color_study.py --families round-50 swing-pivot drawn
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import annotation  # noqa: E402
from alpharesearch import config  # noqa: E402
from alpharesearch import data as D  # noqa: E402
from alpharesearch import market_structure as MS  # noqa: E402

M1_PATH = str(ROOT / "data" / "XAUUSD_M1_HKT.csv")
BARS_PER_MIN = 1.0             # resample unit for the OR window on an M1 frame
CONTROL_LOOKBACK = 20          # bars for the fresh-local-extreme control
PIVOT_LAG = 3                  # swings(k): a pivot at i is knowable only at i + k
PIVOT_DEP = 0.5                # x ATR move away that "arms" a pivot for a re-test
PIVOT_MAXSCAN = 240            # bars to wait for the re-test before giving up
OR_MINUTES = 30               # opening-range width in minutes
SWEEP_LOOK = 20                # bars after the touch to look for the reverse/sweep sequence
REV_ATR = 0.5                  # counter-move size (x ATR) that counts as the "reverse" leg
EPS = 1e-9                     # float-slop guard; a tick is $0.10


# ------------------------------------------------------------------ primitives
def bar_colour(close: np.ndarray, open_: np.ndarray) -> np.ndarray:
    """+1 green (close>open), -1 red (close<open), 0 doji (close==open)."""
    return np.sign(close - open_).astype(np.int8)


def _z_rate(rate: float, n: int, p0: float) -> float:
    """Signed z of an observed rate against a known baseline proportion p0."""
    if n == 0 or not np.isfinite(rate) or not (0.0 < p0 < 1.0):
        return float("nan")
    se = np.sqrt(p0 * (1.0 - p0) / n)
    return float((rate - p0) / se) if se > 0 else float("nan")


def first_per_group(hit: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Keep only the FIRST True of `hit` inside each `group` run (positional)."""
    s = pd.Series(np.asarray(hit, dtype=bool))
    return (s & (s.groupby(np.asarray(group)).cumsum() == 1)).to_numpy()


def fresh_local_extreme(high, low, lookback=CONTROL_LOOKBACK):
    """Bar whose wick prints a new `lookback`-bar extreme (the momentum control, no level)."""
    prior_hi = pd.Series(high).rolling(lookback, min_periods=lookback).max().shift(1).to_numpy()
    prior_lo = pd.Series(low).rolling(lookback, min_periods=lookback).min().shift(1).to_numpy()
    return high >= prior_hi - EPS, low <= prior_lo + EPS


# ---------------------------------------------------------------------- families
def fam_round(H, L, prev_H, prev_L, step):
    """Wick crosses a $step boundary: up into a higher bucket = resistance; down = support."""
    up = np.floor(H / step) > np.floor(prev_H / step)
    down = np.floor(L / step) < np.floor(prev_L / step)
    return up, down


def fam_prior_day(bars, H, L):
    """First touch of the previous trading day's high / low (level shifted one day, causal)."""
    day = bars["trading_day"]
    dh = bars.groupby(day)["high"].max()
    dl = bars.groupby(day)["low"].min()
    lvl = pd.DataFrame({"ph": dh, "pl": dl}).shift(1)
    ph = day.map(lvl["ph"]).to_numpy()
    pl = day.map(lvl["pl"]).to_numpy()
    res = first_per_group((H >= ph) & np.isfinite(ph), day.to_numpy())
    sup = first_per_group((L <= pl) & np.isfinite(pl), day.to_numpy())
    return res, sup


def fam_weekly(bars, H, L):
    """First touch of last calendar week's high / low, within this week."""
    wk = bars.index.to_period("W-SUN").astype(str).to_numpy()
    ws = pd.Series(wk, index=bars.index)
    wh = bars.groupby(ws)["high"].max()
    wl = bars.groupby(ws)["low"].min()
    lvl = pd.DataFrame({"wh": wh, "wl": wl}).shift(1)
    ph = ws.map(lvl["wh"]).astype("float64").to_numpy()
    pl = ws.map(lvl["wl"]).astype("float64").to_numpy()
    res = first_per_group((H >= ph) & np.isfinite(ph), wk)
    sup = first_per_group((L <= pl) & np.isfinite(pl), wk)
    return res, sup


def fam_session(bars, H, L):
    """First touch this session of the extreme set by PRIOR sessions the same trading day.

    Bars are chronological and config.SESSION_ORDER is chronological within a day, so one
    forward pass carrying the max-high / min-low of finished sessions names the level the
    current session is testing. One touch per (day, session) per side.
    """
    n = len(bars)
    res = np.zeros(n, dtype=bool)
    sup = np.zeros(n, dtype=bool)
    day = bars["trading_day"].to_numpy()
    sess = bars["session"].astype(str).to_numpy()
    prev_hi = prev_lo = run_hi = run_lo = np.nan
    t_hi = t_lo = False
    cur = (None, None)
    for i in range(n):
        key = (day[i], sess[i])
        if key != cur:
            # commit the finished session's extremes into the carried level
            if cur[0] == day[i] and np.isfinite(run_hi):
                prev_hi = run_hi if not np.isfinite(prev_hi) else max(prev_hi, run_hi)
                prev_lo = run_lo if not np.isfinite(prev_lo) else min(prev_lo, run_lo)
            run_hi, run_lo, t_hi, t_lo = np.nan, np.nan, False, False
            if cur[0] != day[i]:                       # new trading day: reset carried level
                prev_hi = prev_lo = np.nan
            cur = key
        if np.isfinite(prev_hi) and not t_hi and H[i] >= prev_hi - EPS:
            res[i], t_hi = True, True
        if np.isfinite(prev_lo) and not t_lo and L[i] <= prev_lo + EPS:
            sup[i], t_lo = True, True
        run_hi = H[i] if not np.isfinite(run_hi) else max(run_hi, H[i])
        run_lo = L[i] if not np.isfinite(run_lo) else min(run_lo, L[i])
    return res, sup


def fam_opening_range(bars, H, L, minutes=OR_MINUTES, bpm=BARS_PER_MIN):
    """First post-OR bar to revisit the opening-range high / low."""
    orng = MS.opening_range(bars, minutes=minutes, bars_per_minute=bpm)
    day = bars["trading_day"]
    orh = day.map(orng["or_high"]).to_numpy()
    orl = day.map(orng["or_low"]).to_numpy()
    nb = int(round(minutes * bpm))
    bod = D.bar_index(bars)["bar_of_day"].to_numpy()
    after = bod >= nb
    res = first_per_group((H >= orh) & np.isfinite(orh) & after, day.to_numpy())
    sup = first_per_group((L <= orl) & np.isfinite(orl) & after, day.to_numpy())
    return res, sup


def fam_swing_pivot(bars, H, L, C, atr, k=PIVOT_LAG, dep=PIVOT_DEP, maxscan=PIVOT_MAXSCAN):
    """A CONFIRMED swing high/low that price LEFT then came back to re-test.

    Requiring a departure (close > dep*ATR beyond the pivot) before the return is what
    separates a genuine S/R re-test from the trivial "pivot bar touching its own high" --
    without it every pivot fires instantly and the level is a formality (the sr_spotcheck
    failure mode). Causal: the pivot is only watched from arm = p + k onward.
    """
    n = len(bars)
    sw = MS.swings(bars, k)
    hi_mark = np.nonzero(sw["swing_high_mark"].to_numpy() == 1)[0]
    lo_mark = np.nonzero(sw["swing_low_mark"].to_numpy() == 1)[0]
    res = np.zeros(n, dtype=bool)
    sup = np.zeros(n, dtype=bool)
    for p in hi_mark:
        lvl, arm = H[p], p + k
        if arm >= n - 1:
            continue
        left = False
        for t in range(arm + 1, min(n - 1, arm + 1 + maxscan)):
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                continue
            if C[t] < lvl - dep * a:
                left = True
            elif left and H[t] >= lvl and H[t - 1] < lvl:
                res[t] = True
                break
    for p in lo_mark:
        lvl, arm = L[p], p + k
        if arm >= n - 1:
            continue
        left = False
        for t in range(arm + 1, min(n - 1, arm + 1 + maxscan)):
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                continue
            if C[t] > lvl + dep * a:
                left = True
            elif left and L[t] <= lvl and L[t - 1] > lvl:
                sup[t] = True
                break
    return res, sup


def fam_drawn(bars, H, L):
    """Hand-drawn levels from annotations/drawn_levels.csv, touched within their own week.

    A level is a hairline: resistance = a bar pushing up through it (prior bar below),
    support = a bar pushing down through it (prior bar above). First touch per level.
    """
    n = len(bars)
    res = np.zeros(n, dtype=bool)
    sup = np.zeros(n, dtype=bool)
    try:
        lv = annotation.load_levels()
    except annotation.MalformedLevelsError as exc:
        print(f"  [drawn] skipped: {exc}")
        return res, sup
    idx = bars.index
    matched = 0
    for r in lv.itertuples():
        seg = np.nonzero((idx >= pd.Timestamp(r.week_start)) &
                         (idx <= pd.Timestamp(r.week_end)))[0]
        if len(seg) == 0:
            continue
        matched += 1
        above = H[seg] >= r.price
        below = L[seg] <= r.price
        if above.any():
            res[seg[np.nonzero(above)[0][0]]] = True
        if below.any():
            sup[seg[np.nonzero(below)[0][0]]] = True
    if matched == 0:
        print(f"  [drawn] {len(lv)} level(s) in the store, none fall inside this frame's "
              f"dates -- run on the M5 root frame to test them")
    else:
        print(f"  [drawn] {matched}/{len(lv)} drawn level(s) overlap this frame")
    return res, sup


# ------------------------------------------------------------------- scoring
def _profile(mask, side, colour, nxt_colour, brk_high, brk_low, has_next,
             base, label, rows, leans):
    """Append one family row (colour + price metrics) and record its reversal lean."""
    m = np.asarray(mask, dtype=bool)
    nn = int(m.sum())
    counter = -1 if side > 0 else 1
    p0_touch = base["p_red_nb"] if side > 0 else base["p_green_nb"]
    p0_next = base["flip_g2r"] if side > 0 else base["flip_r2g"]
    ctr_touch = float((colour[m] == counter).mean()) if nn else float("nan")
    ctr_next = float((nxt_colour[m] == counter).mean()) if nn else float("nan")
    mh = m & has_next
    bh = float(brk_high[mh].mean()) if mh.any() else float("nan")
    bl = float(brk_low[mh].mean()) if mh.any() else float("nan")
    lean = ((bl - bh) if side > 0 else (bh - bl)) * 100 if mh.any() else float("nan")
    rev_break = bl if side > 0 else bh
    rev_base = base["p_bl"] if side > 0 else base["p_bh"]
    rows.append({
        "event": label,
        "n": nn,
        "ctr touch%": round(ctr_touch * 100, 1) if nn else "-",
        "ctr next%": round(ctr_next * 100, 1) if nn else "-",
        "brk HIGH%": round(bh * 100, 1) if mh.any() else "-",
        "brk LOW%": round(bl * 100, 1) if mh.any() else "-",
        "rev lean pp": round(lean, 1) if mh.any() else "-",
        "z(rev)": round(_z_rate(rev_break, int(mh.sum()), rev_base), 2) if mh.any() else "-",
    })
    leans[label] = lean
    return lean


def _control_label(fam):
    return f"    control ({fam})"


def _seq_row(name, mask, H, L, C, atr, side, look=SWEEP_LOOK, rev_atr=REV_ATR):
    """Path decomposition of each touch over the next `look` bars, testing the ordering
    'reverse in the first touch, sweep the liquidity later'.

    Two first-passage lines are tracked independently from the touch bar t:
      * sweep  = break of the touch bar's OWN extreme (resistance: high> H[t]; support:
                 low< L[t]) -- this is the liquidity run / stop-grab beyond the bounce.
      * reverse= an ATR-sized counter-move (resistance: low<= C[t]-rev_atr*ATR; support:
                 high>= C[t]+rev_atr*ATR) -- the fade the eye sees as the counter-colour bar.
    Each touch lands in exactly one bucket by which line is hit first (or only, or neither).
    'rev-first%' = reverse->sweep + reverse-only: how often the fade is paid BEFORE any sweep.
    """
    idx = np.nonzero(np.asarray(mask, dtype=bool))[0]
    cats = {"rev->swp": 0, "swp->rev": 0, "rev only": 0, "swp only": 0, "neither": 0}
    nd = 0
    for t in idx:
        a = atr[t]
        if t + 1 >= len(H) or not np.isfinite(a) or a <= 0:
            continue
        if side > 0:
            sw_line, rv_line = H[t] + EPS, C[t] - rev_atr * a
        else:
            sw_line, rv_line = L[t] - EPS, C[t] + rev_atr * a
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
    row = {"path": name, "n": nd}
    row.update({k: pct(k) for k in cats})
    row["rev-first%"] = (round((cats["rev->swp"] + cats["rev only"]) / nd * 100, 1)
                         if nd else "-")
    return row


def score(bars: pd.DataFrame, families: list[str], or_minutes: int = OR_MINUTES,
          seq_look: int = SWEEP_LOOK, rev_atr: float = REV_ATR) -> None:
    O, H, L, C = (bars[c].to_numpy() for c in ("open", "high", "low", "close"))
    n = len(bars)
    atr_full = MS.atr(bars, 14).to_numpy()
    colour = bar_colour(C, O)

    prev_H = np.concatenate([[np.nan], H[:-1]])
    prev_L = np.concatenate([[np.nan], L[:-1]])
    nxt_colour = np.concatenate([colour[1:], [0]])
    H_next = np.concatenate([H[1:], [np.nan]])
    L_next = np.concatenate([L[1:], [np.nan]])
    has_next = np.isfinite(H_next) & np.isfinite(L_next)
    brk_high = (H_next > H + EPS) & has_next
    brk_low = (L_next < L - EPS) & has_next

    body = colour != 0
    base = {
        "p_red": float((colour < 0).mean()),
        "p_green": float((colour > 0).mean()),
        "p_doji": float((colour == 0).mean()),
        "p_red_nb": float((colour[body] < 0).mean()),
        "p_green_nb": float((colour[body] > 0).mean()),
        "flip_g2r": float((nxt_colour[colour > 0] == -1).mean()),
        "flip_r2g": float((nxt_colour[colour < 0] == 1).mean()),
        "p_bh": float(brk_high.mean()),
        "p_bl": float(brk_low.mean()),
    }

    print(f"\n{bars.index[0].date()} .. {bars.index[-1].date()}   "
          f"{n:,} bars   {bars['trading_day'].nunique()} trading days")
    print(f"COLOUR base:  P(red)={base['p_red']:.1%}  P(green)={base['p_green']:.1%}  "
          f"P(doji)={base['p_doji']:.1%}  flip(g->r)={base['flip_g2r']:.1%}")
    print(f"PRICE base :  P(next breaks HIGH)={base['p_bh']:.1%}  "
          f"P(next breaks LOW)={base['p_bl']:.1%}")
    print("\n  Per family: touch row then its matched LOCAL-EXTREME control. "
          "'rev lean pp' >0 reverses,\n  <0 continues. The verdict is touch lean MINUS "
          "control lean (excess) -- see the bottom table.\n")

    ctrl_up, ctrl_dn = fresh_local_extreme(H, L)
    rows: list[dict] = []
    leans: dict[str, float] = {}
    fam_masks: dict[str, tuple] = {}

    builders = {
        "round-50": lambda: fam_round(H, L, prev_H, prev_L, 50),
        "round-100": lambda: fam_round(H, L, prev_H, prev_L, 100),
        "prior-day": lambda: fam_prior_day(bars, H, L),
        "weekly": lambda: fam_weekly(bars, H, L),
        "session": lambda: fam_session(bars, H, L),
        "opening-range": lambda: fam_opening_range(bars, H, L, minutes=or_minutes),
        "swing-pivot": lambda: fam_swing_pivot(bars, H, L, C, atr_full),
        "drawn": lambda: fam_drawn(bars, H, L),
    }

    for fam in families:
        if fam not in builders:
            print(f"  unknown family '{fam}', skipped")
            continue
        res, sup = builders[fam]()
        fam_masks[fam] = (res, sup)
        rl = f"R  {fam}"
        sl = f"S  {fam}"
        _profile(res, +1, colour, nxt_colour, brk_high, brk_low, has_next, base, rl, rows, leans)
        _profile(ctrl_up & ~res, +1, colour, nxt_colour, brk_high, brk_low, has_next, base,
                 _control_label(rl), rows, leans)
        _profile(sup, -1, colour, nxt_colour, brk_high, brk_low, has_next, base, sl, rows, leans)
        _profile(ctrl_dn & ~sup, -1, colour, nxt_colour, brk_high, brk_low, has_next, base,
                 _control_label(sl), rows, leans)

    print(pd.DataFrame(rows).to_string(index=False))

    # ---- verdict: does each level fade MORE than a plain new extreme? ----
    print("\nVERDICT - reversal lean of the level vs its control (excess pp; >0 = fades "
          "beyond momentum):")
    vrows = []
    for fam in families:
        for side, tag in ((+1, "R"), (-1, "S")):
            key = f"{tag}  {fam}"
            ctl = _control_label(key)
            if key not in leans:
                continue
            lv, cl = leans[key], leans.get(ctl, float("nan"))
            exc = lv - cl if np.isfinite(lv) and np.isfinite(cl) else float("nan")
            vrows.append({"level": key, "touch lean": round(lv, 1) if np.isfinite(lv) else "-",
                          "control lean": round(cl, 1) if np.isfinite(cl) else "-",
                          "excess pp": round(exc, 1) if np.isfinite(exc) else "-"})
    print(pd.DataFrame(vrows).to_string(index=False))
    print("\n  Positive excess = the level fades beyond bare momentum (a fade idea). "
          "Negative = it\n  continues harder than a plain new extreme (a breakout idea, "
          "NOT a fade). |excess| of a few pp\n  with a control that already runs the same "
          "direction = conditioning, not the level.")

    # ---- reverse-then-sweep path ordering: does the touch FADE first, then RUN the
    # ---- liquidity beyond it, as the stop-hunt narrative claims? ----
    print(f"\nREVERSE-THEN-SWEEP path over the next {seq_look} bars "
          f"(reverse = {rev_atr}\u00d7ATR counter-move,\n  sweep = break of the touch "
          "bar's own extreme). The hypothesis lives in 'rev->swp' + 'rev-first%'.")
    seq = [_seq_row("control R (new 20-bar high)", ctrl_up, H, L, C, atr_full, +1,
                    seq_look, rev_atr),
           _seq_row("control S (new 20-bar low)", ctrl_dn, H, L, C, atr_full, -1,
                    seq_look, rev_atr)]
    for fam in families:
        if fam not in fam_masks:
            continue
        res, sup = fam_masks[fam]
        seq.append(_seq_row(f"R  {fam}", res, H, L, C, atr_full, +1, seq_look, rev_atr))
        seq.append(_seq_row(f"S  {fam}", sup, H, L, C, atr_full, -1, seq_look, rev_atr))
    print(pd.DataFrame(seq).to_string(index=False))
    print("\n  rev->swp = fade THEN run the far side (the 'reverse first, sweep later' path). "
          "swp->rev /\n  swp-only = the break comes first (plain continuation). If the level's "
          "rev->swp% beats\n  the control's, the stop-hunt sequence is real at levels; if not, "
          "the bounce you saw is\n  just the noise inside a bar that mostly runs straight "
          "through.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", default=M1_PATH, help="bar CSV to study (naive-HKT datetime index)")
    ap.add_argument("--families", nargs="+",
                    default=["round-50", "round-100", "prior-day", "weekly",
                             "session", "opening-range", "swing-pivot", "drawn"],
                    help="level families to score (default: all)")
    ap.add_argument("--or-minutes", type=int, default=OR_MINUTES, help="opening-range width")
    ap.add_argument("--seq-look", type=int, default=SWEEP_LOOK,
                    help="bars after each touch to scan the reverse/sweep ordering")
    ap.add_argument("--rev-atr", type=float, default=REV_ATR,
                    help="counter-move size in ATR units that counts as the reverse leg")
    args = ap.parse_args()

    p = Path(args.path)
    if not p.exists():
        raise SystemExit(f"{p} missing - for M1 run download_xauusd_m1.py then "
                         f"resample_xauusd.py --timeframe M1")
    bars = D.load_bars(str(p))
    bars = D.add_trading_day(bars)
    bars = D.add_sessions(bars)
    score(bars, args.families, or_minutes=args.or_minutes,
          seq_look=args.seq_look, rev_atr=args.rev_atr)


if __name__ == "__main__":
    main()
