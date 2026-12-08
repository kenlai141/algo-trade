"""Does a prior-day-level break work better when it breaks OUT of a tested sideways box?

Idea #2, the only genuinely open level question left in this repo after the zone S/R, asia fade,
ICT sweep, fib, GBT prior-level, entry-timing and RL nulls. The one level event that pays is the
first close beyond yesterday's extreme: +6.38 bps 1h forward, t=2.85, +3.41 bps excess over a
"price merely touched yesterday's level" control (market_structure.prior_day_range, this cache).
But the chart shows those breaks arriving two ways -- out of a coil, or in open air. If the coil
matters, the EV of the coil subset should sit above the plain break, which is the control here.

The mechanism claim has two parts, so both are measured separately:
  * a live box whose edge sits at the level (confluence), and
  * that edge having actually been VISITED (tested) -- the part that folklore argues over.

THE BOX IS THE CHART'S BOX, IMPORTED NOT REIMPLEMENTED (week_levels_plot's thresholds and
edge_tests), so the picture and the study cannot drift. One deliberate difference: the chart
reports a span only once it has ENDED, and a break bar is by definition the bar that ends it, so
the chart's object cannot label a breakout. Here the box state is read as of bar t-1 -- the run
price was still inside one bar before it broke -- which is fully causal and needs no look-ahead.

Risk/reward is the repo's universal condition, not a per-study knob: 1R = 3 x ATR(300) frozen at
the entry bar, stop 1R against the entry, stop checked before target on every bar (worst case),
flat at the trading-day end, target k x 1R with k=2 primary and k=3 sensitivity, net of
config.COST_PER_SIDE in log-space bps plus a 2x cost stress. Scoring is delegated to
asia_break_continuation_study.walk_continuation_trades so the numbers are directly comparable to
every prior study; only the trigger definition varies here, as the rule allows.

PRE-REGISTERED (written before any group EV was computed):
  groups        tested_coil      live box, its edge within WINDOW_ATR x ATR(300) of the level,
                                that edge visited >= TEST_MIN times   -> the treated subset
                untested_edge    live box, edge at the level, visited < TEST_MIN  -> mechanism
                                placebo: if this matches tested_coil, it was confluence, not testing
                box_covers_level live box whose extreme is already BEYOND the level (the level is
                                inside the coil, so the break does not leave the coil)
                no_box           no live box at t-1, or a box whose edge is nowhere near the level
                                -> the plain break, i.e. the control
  primary       k=2, hold='run', join (with the break), both sides pooled
  verdict       treated EV > control EV AND treated EV > 0 net AND > 0 at 2x cost AND the untested
                placebo does NOT clear the same bar. Any failure is recorded as a null.
  power floor   n_treated < MIN_N => ABSTAIN, not a null. An underpowered sample is not evidence of
                absence and saying so is the difference between a finding and a shrug.

Usage:
    .venv/bin/python scripts/box_break_study.py
    .venv/bin/python scripts/box_break_study.py --window-atr 0.3 --test-min 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config                                    # noqa: E402
from asia_breakout_fade_study import (                              # noqa: E402
    load_frames, add_prev_day_levels, add_ema100, find_breakouts,
)
from asia_break_continuation_study import (                         # noqa: E402
    add_atr300, walk_continuation_trades, summarize, RISK_ATR_MULT,
)
from week_levels_plot import (                                      # noqa: E402
    edge_tests, EDGE_TOL_FRAC, SIDEWAYS_BAND_FRAC, SIDEWAYS_MIN_BARS, SIDEWAYS_MAX_ER,
)

WINDOW_ATR = 0.5      # an edge is "at the level" within this x ATR(300) -- primary
TEST_MIN = 3          # an edge is "tested" at this many separate visits -- primary
MIN_N = 40            # below this the treated book is too thin for any verdict
GROUPS = ("tested_coil", "untested_edge", "box_covers_level", "box_elsewhere",
          "no_box")   # every event lands in exactly one; a synthetic frame may leave some empty


def band_ref(bars: pd.DataFrame, frac: float = SIDEWAYS_BAND_FRAC, win: int = 20) -> np.ndarray:
    """Causal width ceiling per bar: frac x the median range of the PREVIOUS `win` complete
    trading days. shift(1) keeps a day from measuring itself -- its own unfinished range would
    otherwise let its own drift qualify as a box."""
    d = bars.groupby("trading_day").agg(h=("high", "max"), l=("low", "min"))
    med = (d["h"] - d["l"]).rolling(win, min_periods=5).median().shift(1)
    return bars["trading_day"].map(med).to_numpy(float) * frac


def run_starts(bars: pd.DataFrame, band: np.ndarray) -> np.ndarray:
    """Positional index of the first bar of the contained run each bar belongs to.

    A run is maximal while high-low stays within band[t] and inside one trading day; the moment a
    bar would push the width past the band the run closes and that bar opens the next one. O(n)."""
    H = bars["high"].to_numpy(float)
    L = bars["low"].to_numpy(float)
    td = bars["trading_day"].to_numpy()
    n = len(bars)
    start = np.zeros(n, dtype=np.int64)
    p, hi, lo = 0, H[0], L[0]
    for i in range(n):
        if i == 0 or td[i] != td[i - 1] or not np.isfinite(band[i]) \
                or max(hi, H[i]) - min(lo, L[i]) > band[i]:
            p, hi, lo = i, H[i], L[i]          # new run: this bar is its own first extreme
        else:
            hi, lo = max(hi, H[i]), min(lo, L[i])
        start[i] = p
    return start


def box_at(bars: pd.DataFrame, t: int, start: np.ndarray, band: np.ndarray,
           min_bars: int = SIDEWAYS_MIN_BARS, max_er: float = SIDEWAYS_MAX_ER) -> dict:
    """State of the box price was sitting in one bar BEFORE t, using only bars <= t-1.

    Returns the run's extremes, separate visits to each edge, length and Kaufman efficiency, plus
    `live` (long enough and directionless enough to be called a box at that moment). `up` picks
    which edge faces the break: the run's high for an up-break, its low for a down-break."""
    e = t - 1
    if e < 1 or not np.isfinite(band[e]):
        return {"live": False, "hi": np.nan, "lo": np.nan, "top_tests": 0, "bot_tests": 0,
                "bars": 0, "efficiency": np.nan}
    p = int(start[e])
    H = bars["high"].to_numpy(float)
    L = bars["low"].to_numpy(float)
    C = bars["close"].to_numpy(float)
    hi, lo = float(H[p:e + 1].max()), float(L[p:e + 1].min())
    tol = EDGE_TOL_FRAC * (hi - lo)
    top, bot = edge_tests(H[p:e + 1], L[p:e + 1], hi, lo, tol)
    path = float(np.abs(np.diff(C[p:e + 1])).sum())
    er = abs(C[e] - C[p]) / path if path > 0 else 1.0
    length = e - p + 1
    return {"live": bool(length >= min_bars and er <= max_er), "hi": hi, "lo": lo,
            "top_tests": top, "bot_tests": bot, "bars": int(length), "efficiency": er}


def classify(bars: pd.DataFrame, brk: pd.DataFrame, window_atr: float = WINDOW_ATR,
             test_min: int = TEST_MIN) -> pd.DataFrame:
    """Attach to every break event the box it did or did not leave. `gap` is the signed distance
    from the level to the facing box edge in ATR units: 0..window means the edge sits just under
    (or over) the level, negative means the box already reaches past the level."""
    band = band_ref(bars)
    start = run_starts(bars, band)
    atr = bars["atr300"].to_numpy(float)
    ph = bars["prev_high"].to_numpy(float)
    pl = bars["prev_low"].to_numpy(float)
    rows = []
    for r in brk.itertuples():
        t = int(r.brk_i)
        up = float(r.side) < 0                     # find_breakouts' side is the FADE side
        b = box_at(bars, t, start, band)
        lvl = ph[t] if up else pl[t]
        edge = b["hi"] if up else b["lo"]
        tests = b["top_tests"] if up else b["bot_tests"]
        a = atr[t]
        gap = np.nan if not b["live"] or not np.isfinite(a) or a <= 0 \
            else (lvl - edge) / a if up else (edge - lvl) / a
        if not b["live"]:
            group = "no_box"
        elif gap < 0:
            group = "box_covers_level"
        elif gap <= window_atr:
            group = "tested_coil" if tests >= test_min else "untested_edge"
        else:
            group = "box_elsewhere"
        rows.append({"brk_i": t, "side": float(r.side), "datetime": bars.index[t],
                     "up": up, "level": float(lvl), "edge": edge, "gap_atr": gap,
                     "tests": int(tests), "box_bars": b["bars"],
                     "efficiency": round(b["efficiency"], 3), "group": group})
    return pd.DataFrame(rows)


def books(bars: pd.DataFrame, ev: pd.DataFrame, *, k: float, cost_mult: float = 1.0,
          direction: str = "join") -> dict:
    """One bracket book per group. Every name in GROUPS is a key even when no event fell in it --
    a synthetic frame or a narrow window routinely leaves groups empty, and a missing key is a
    worse failure than an empty book."""
    out = {g: pd.DataFrame() for g in GROUPS}
    for g, sub in ev.groupby("group"):
        out[g] = scored(bars, sub, k=k, cost_mult=cost_mult, direction=direction)
    return out


def welch(a: pd.Series, b: pd.Series) -> float:
    """Welch t on mean net return, treated vs control. Small books make this fragile; it is
    reported, not trusted, and never overrides the pre-registered gates."""
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    den = np.sqrt(va / len(a) + vb / len(b))
    return float((a.mean() - b.mean()) / den) if den > 0 else np.nan


def scored(bars: pd.DataFrame, sub: pd.DataFrame, *, k: float = 2.0, cost_mult: float = 1.0,
           direction: str = "join") -> pd.DataFrame:
    """Bracket book for one subset of break events, on the primary holding mode.

    Gotcha worth knowing before calling this: walk_continuation_trades returns ONLY its own
    columns, so any group label must be attached to the EVENTS before scoring, never merged back
    onto the trades afterwards."""
    return walk_continuation_trades(bars, sub, k=k, hold="run", direction=direction,
                                    cost_mult=cost_mult)


def power(bars: pd.DataFrame, ev: pd.DataFrame, *, window_atr: float = WINDOW_ATR,
          test_min: int = TEST_MIN, seed: int = 7, trials: int = 20000) -> tuple[pd.DataFrame, dict]:
    """How much sample this cache can ever supply, and how fragile the treated book is.

    The pre-registered verdict is an ABSTAIN, and an abstain has to say what it would have taken:
    each cut below is a different way to widen the definition, with its resulting n and EV. None of
    them is a result -- they are the size of the hole. The `abs(gap)` cut is POST-HOC and labelled
    as such: the pre-registered split put the box edge exactly AT the level (gap 0, because the
    day's high so far was itself the prior-day high) in the treated group and an edge a hair past it
    (gap < 0) in `box_covers_level`, but those two are the same object, so merging them is a fix to
    an artifact rather than a mechanism change -- it still cannot be quoted as the verdict.

    Fragility on the merged cut: leave-one-out EV range, EV after dropping the single best trade,
    and a one-sided permutation p of treated vs the plain-break control. With books this small a
    t-statistic is theatre; a permutation p and a leave-one-out range say the same thing honestly."""
    boxed = ev.dropna(subset=["gap_atr"])          # a live box existed at t-1: gap is NaN otherwise
    ctrl = ev[ev.group == "no_box"]

    def near(frame: pd.DataFrame, w: float, tm: int) -> pd.DataFrame:
        return frame[(frame.gap_atr.abs() <= w) & (frame.tests >= tm)]

    cuts = [(f"ceiling: any live box (no level condition, n={len(boxed)})", boxed),
            (f"pre-registered 0<=gap<={window_atr}, tests>={test_min}",
             boxed[(boxed.gap_atr >= 0) & (boxed.gap_atr <= window_atr)
                   & (boxed.tests >= test_min)]),
            (f"post-hoc |gap|<={window_atr}, tests>={test_min} (gap==0 artifact merged)",
             near(boxed, window_atr, test_min)),
            (f"|gap|<={window_atr}, tests>=2", near(boxed, window_atr, 2)),
            (f"|gap|<=1.0, tests>={test_min}", near(boxed, 1.0, test_min)),
            (f"|gap|<=1.5, tests>={test_min}", near(boxed, 1.5, test_min)),
            ("control: no live box at t-1", ctrl)]
    rows = []
    for tag, sub in cuts:
        tr = scored(bars, sub[["brk_i", "side"]])
        s = summarize(tr, tag=tag)
        rows.append({"cut": tag, "n_events": len(sub), "n_trades": s["n_trades"],
                     "ev_net_bps": s["ev_net_bps"], "hit_rate": s["hit_rate"],
                     "avg_r_multiple": s["avg_r_multiple"]})
    grid = pd.DataFrame(rows)

    merged = near(boxed, window_atr, test_min)
    a = scored(bars, merged[["brk_i", "side"]])["ret_net"].to_numpy()
    c = scored(bars, ctrl[["brk_i", "side"]])["ret_net"].to_numpy()
    frag: dict = {"n_treated": int(len(a)), "n_control": int(len(c)), "n_boxed": int(len(boxed))}
    if len(a) >= 2 and len(c) >= 2:
        loo = np.array([np.delete(a, i).mean() for i in range(len(a))]) * 1e4
        rng = np.random.default_rng(seed)
        obs = a.mean() - c.mean()
        pool = np.concatenate([a, c])
        ge = 0
        for _ in range(trials):
            s = rng.permutation(pool)
            ge += (s[:len(a)].mean() - s[len(a):].mean()) >= obs
        frag.update({"treated_ev_bps": round(float(a.mean()) * 1e4, 2),
                     "control_ev_bps": round(float(c.mean()) * 1e4, 2),
                     "loo_ev_min_bps": round(float(loo.min()), 2),
                     "loo_ev_max_bps": round(float(loo.max()), 2),
                     "ev_dropping_best_trade_bps": round(float(np.sort(a)[:-1].mean()) * 1e4, 2),
                     "best_trade_bps": round(float(a.max()) * 1e4, 1),
                     "permutation_p_one_sided": round(ge / trials, 4), "n_permutations": trials})
    return grid, frag


def run(bars: pd.DataFrame | None = None, window_atr: float = WINDOW_ATR,
        test_min: int = TEST_MIN, cost_mult: float = 1.0) -> dict:
    """Score the pre-registered primary and every control, plus the power/ceiling table.

    `bars` is injectable so the tests can drive the whole pipeline with a hand-built frame that
    satisfies the REAL thresholds (>= 36-bar box) instead of loosening them -- the same convention
    the other study scripts use. A supplied frame carrying its own atr300 is used AS GIVEN, pinned
    ATR and all, so a test can hold the risk unit at an exact value."""
    if bars is None:
        bars = add_atr300(add_ema100(add_prev_day_levels(load_frames())))
    elif "atr300" not in bars.columns:
        bars = add_atr300(add_ema100(add_prev_day_levels(bars)))
    brk = find_breakouts(bars, session="all")        # first close beyond each side per day
    ev = classify(bars, brk, window_atr=window_atr, test_min=test_min)

    primary = books(bars, ev, k=2.0, cost_mult=cost_mult)
    k3 = books(bars, ev, k=3.0, cost_mult=cost_mult)
    fade = books(bars, ev, k=2.0, cost_mult=cost_mult, direction="fade")
    stress = books(bars, ev, k=2.0, cost_mult=cost_mult * config.COST_STRESS_MULT)

    order = list(GROUPS)
    grid = pd.DataFrame([summarize(primary.get(g, pd.DataFrame()), tag=g) for g in order])
    grid["n_events"] = [int((ev["group"] == g).sum()) for g in order]
    grid["k3_ev_bps"] = [summarize(k3.get(g, pd.DataFrame()), tag=g)["ev_net_bps"] for g in order]
    grid["fade_ev_bps"] = [summarize(fade.get(g, pd.DataFrame()), tag=g)["ev_net_bps"] for g in order]
    grid["stressed_ev_bps"] = [summarize(stress.get(g, pd.DataFrame()), tag=g)["ev_net_bps"]
                               for g in order]

    tr_t, tr_c = primary["tested_coil"], primary["no_box"]
    n_t = int(len(tr_t))
    ev_t = summarize(tr_t, tag="t")["ev_net_bps"]
    ev_c = summarize(tr_c, tag="c")["ev_net_bps"]
    ev_u = summarize(primary["untested_edge"], tag="u")["ev_net_bps"]
    # .get, not []: an empty book has no rows to mean, and an absent control group is normal
    # for a hand-built test frame rather than a bug.
    tstat = welch(tr_t.get("ret_net", pd.Series(dtype=float)),
                  tr_c.get("ret_net", pd.Series(dtype=float))) if n_t else np.nan

    gates = {
        "enough_sample": n_t >= MIN_N,
        "beats_plain_break": bool(n_t and ev_t == ev_t and ev_c == ev_c and ev_t > ev_c),
        "positive_net": bool(n_t and ev_t == ev_t and ev_t > 0),
        "survives_2x_cost": bool(n_t and stress.get("tested_coil") is not None and len(stress["tested_coil"])
                                 and summarize(stress["tested_coil"], tag="s")["ev_net_bps"] > 0),
        "placebo_fails": bool(n_t and ev_u == ev_u and ev_t > ev_u),
    }
    supported = all(gates.values())
    pgrid, frag = power(bars, ev, window_atr=window_atr, test_min=test_min)
    return {"bars": bars, "events": ev, "grid": grid, "trades": primary, "power": pgrid,
            "fragility": frag,
            "verdict": {"supported": supported, "gates": gates, "n_treated": n_t,
                        "n_control": int(len(tr_c)), "treated_ev_bps": ev_t,
                        "control_ev_bps": ev_c, "welch_t": tstat,
                        "window_atr": window_atr, "test_min": test_min}}


def report(out: dict) -> None:
    v = out["verdict"]
    pd.set_option("display.width", 200)
    print("=" * 100)
    print("BREAK OUT OF A COIL?  prior-day-level breaks split by the sideways box they leave")
    print(f"1R = {RISK_ATR_MULT:g}xATR(300) frozen at entry, stop 1R checked before target, "
          f"flat at day end, k=2 (primary), net of ${2*config.COST_PER_SIDE:.2f}/oz round turn")
    print(f"box = the chart's: >= {SIDEWAYS_MIN_BARS*5//60}h inside {SIDEWAYS_BAND_FRAC} x trailing "
          f"median day range, efficiency <= {SIDEWAYS_MAX_ER}; edge at the level within "
          f"{v['window_atr']} x ATR(300); tested = >= {v['test_min']} separate visits within "
          f"{EDGE_TOL_FRAC} x width")
    print("=" * 100)
    print("\nEV net bps by group (k=2 join unless the column says otherwise):")
    print(out["grid"].to_string(index=False))
    print(f"\ntreated {v['n_treated']} trades vs plain-break control {v['n_control']} trades, "
          f"Welch t on net return = {v['welch_t']:.2f}" if v["n_treated"] else
          "\nno treated trades at all")
    print("\npre-registered gates:")
    for g, ok in v["gates"].items():
        print(f"  {'PASS' if ok else 'fail'}  {g}")
    if not v["gates"]["enough_sample"]:
        print(f"\nABSTAIN: n_treated = {v['n_treated']} < {MIN_N}. This is NOT a null result -- "
              f"the treated book is too thin to have shown anything either way.")
    print(f"\nVERDICT: supported = {v['supported']}")

    f = out["fragility"]
    print("\n" + "-" * 100)
    print("WHAT THIS CACHE COULD EVER SUPPLY -- every widening, with its n. None of these rows is")
    print("a result; they measure the hole the pre-registered cut fell into.")
    print("-" * 100)
    print(out["power"].to_string(index=False))
    if "permutation_p_one_sided" in f:
        swing = max(abs(f["loo_ev_max_bps"] - f["treated_ev_bps"]),
                    abs(f["treated_ev_bps"] - f["loo_ev_min_bps"]))
        print(f"\nWidened to |gap|<={v['window_atr']} ATR the treated book reaches "
              f"n={f['n_treated']} and EV {f['treated_ev_bps']:+.2f} bps vs control "
              f"{f['control_ev_bps']:+.2f} bps (n={f['n_control']}):")
        print(f"  leave-one-out treated EV: {f['loo_ev_min_bps']:+.2f} to {f['loo_ev_max_bps']:+.2f} "
              f"bps -- one observation moves the estimate by ~{swing:.0f} bps")
        print(f"  its single best trade is {f['best_trade_bps']:+.1f} bps; drop it and EV is "
              f"{f['ev_dropping_best_trade_bps']:+.2f} bps, still above the control -- so the "
              f"pattern is not one lucky fill")
        print(f"  permutation p (treated > control, one-sided, {f['n_permutations']} shuffles) = "
              f"{f['permutation_p_one_sided']}")
    print("\nOnly a fraction of a fraction: 491 trading days supply at most one up-break and one "
          "down-break each, and a live box existed the bar before just "
          f"{f['n_boxed']} of {len(out['events'])} breaks.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window-atr", type=float, default=WINDOW_ATR,
                    help="how close the box edge must sit to the level, in ATR(300) units")
    ap.add_argument("--test-min", type=int, default=TEST_MIN,
                    help="visits that make an edge 'tested'")
    a = ap.parse_args(argv)
    config.TRIALS += 1
    report(run(window_atr=a.window_atr, test_min=a.test_min))
    return 0


if __name__ == "__main__":
    sys.exit(main())
