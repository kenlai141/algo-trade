"""Spot-check the S/R extraction in market_structure on randomly sampled trading days.

Answers one question: does the causal level machinery actually put a level where that day's
price reacted? It prints, for each sampled day, every level the module can name - the prior-day
extremes, the confirmed pivot stream, the standing 5-day channel, the round-number grid - and
writes a chart per day so the claim is visually checkable rather than asserted.

The placebo controls are the reason this script exists, and both of them came back negative.

1. Pivot-cluster levels. Scoring "did price reverse after touching the extracted level?"
   against the unconditional base rate gives +11.6pp at t=+32, which reads as a tradable level
   effect. Transplanting a *different day's* levels onto the same price path scores +12.2pp at
   t=+34 - slightly better than the real thing. The number was the conditioning, not the level:
   on M5 a confirmed pivot arrives every ~10 bars, so the "nearest level" sits a median 0.06
   ATR from the open and is a formality, not a barrier.

2. Named levels (the default --level-set). Prior-day extremes and the $50/$100 round grid are
   the two families whose distance from the open is meaningful (mean 5.8 ATR), each compared
   against the same construction placed at a price nobody watches *on the same day*, so the
   day's own drift cancels. No family separates from its placebo: every paired |t| is <= 2.1
   across six families, which is what a true null already produces. Nor does any family beat
   the level-free event of "the day printed a new extreme" - on the same touched days the bare
   new-high event continues +2.2 bps while the prior-day-high level manages +1.2 (t=-0.77).

So the honest reading is: the extraction is faithful and leak-free, and the level *location*
carries no measurable information. What survives is plain breakout momentum, which needs no
S/R machinery to trade. Any level study in this repo should ship with a matched placebo row
before its edge is reported.

This module is also the source of notebook 02's §D: `build_verification_notebook.py` loads it by
path and renders these same tables, so the report and the checker cannot drift apart. Keep the
return values (not just the prints) intact when editing, and re-run `--level-set both` after.

Usage:
    .venv/Scripts/python.exe scripts/sr_spotcheck.py                  # 4 days, named levels
    .venv/Scripts/python.exe scripts/sr_spotcheck.py --days 6 --seed 7
    .venv/Scripts/python.exe scripts/sr_spotcheck.py --level-set pivots  # the cluster stream
    .venv/Scripts/python.exe scripts/sr_spotcheck.py --no-placebo     # charts only
    .venv/Scripts/python.exe scripts/sr_spotcheck.py --no-placebo --html data_cache/sr_days.html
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

from alpharesearch import config  # noqa: E402
from alpharesearch import market_structure as MS  # noqa: E402

BARS_PER_DAY = 200          # days with fewer bars are data gaps, not trading days
PIVOT_LAG = 3               # swings(k=3): a pivot at i is only knowable at i + 3
HORIZON = 12                # forward bars for the reversal score, = config MAX_HORIZON_BARS
NAMED_HORIZONS = (3, 12)    # 15m is config.PRIMARY_HORIZON, 60m is the follow-through check
PLACEBO_SHIFT_LO, PLACEBO_SHIFT_HI = 10.0, 45.0   # USD jitter for the prior-extreme placebo
MIN_PIVOTS = 2              # pivots required inside one 0.5 ATR band to call it a level
LOOKBACK_DAYS = 10          # days of pivot history the cluster levels are built from
SEED = 42                   # default seed, exported so the notebook quotes the same run


def grid_level(open_: float, step: float, delta: float, side: int) -> float:
    """Nearest point of the grid {k*step + delta} above (side>0) or below (side<0) the open.

    delta=0 is the grid traders actually watch ($50, $100); a non-zero delta is the matched
    placebo - identical spacing and identical distance-from-open distribution, but the line
    sits on a number nobody anchors to. This is the control a round-number claim has to beat.
    """
    k = np.floor((open_ - delta) / step)
    k = k + 1 if side > 0 else k
    return k * step + delta


def load_bars() -> pd.DataFrame:
    p = Path(config.CACHE_DIR) / "bars.parquet"
    if not p.exists():
        raise SystemExit(f"{p} missing - run scripts/build_cache.py first")
    return pd.read_parquet(p).set_index("datetime").sort_index()


def day_spans(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(day index, first bar, last bar) for every real trading day, positional."""
    pos = np.arange(len(bars))
    first = pd.Series(pos).groupby(bars["trading_day"].to_numpy()).min().to_numpy()
    last = np.append(first[1:], len(bars))
    return first, last


def describe_day(bars: pd.DataFrame, sw: pd.DataFrame, ld: pd.DataFrame,
                 lvl: pd.DataFrame, day: pd.Timestamp) -> None:
    idx = bars.index[bars["trading_day"] == day]
    d = bars.loc[idx]
    print(f"\n{'=' * 96}\nDAY {day.date()}  [{len(d)} bars, "
          f"{idx[0].strftime('%H:%M')} -> {idx[-1].strftime('%H:%M')} HKT]  "
          f"range {d['low'].min():.2f}-{d['high'].max():.2f}  open {d['open'].iloc[0]:.2f}")

    ph, pl = lvl.loc[idx, "prev_high"].iloc[0], lvl.loc[idx, "prev_low"].iloc[0]
    if np.isfinite(ph):
        print(f"  prior-day extremes (causal at the open): high {ph:.2f} -> touched="
              f"{d['high'].max() >= ph}, low {pl:.2f} -> touched={d['low'].min() <= pl}")

    n_h = int((sw.loc[idx, "swing_high_mark"] == 1).sum())
    n_l = int((sw.loc[idx, "swing_low_mark"] == 1).sum())
    print(f"  pivot stream confirmed inside the day: {n_h} highs, {n_l} lows "
          f"(each knowable only {PIVOT_LAG} bars later)")

    tail = ld.loc[idx].iloc[[len(idx) // 4, len(idx) // 2, len(idx) - 1]]
    print("  standing channel (level_distances = 5-day running extreme of confirmed pivots):")
    for t, r in tail.iterrows():
        print(f"    {t.strftime('%H:%M')}  close {d['close'].loc[t]:.2f}"
              f"  resistance {r['resistance_level']:.2f} ({r['dist_to_res_atr']:.0f} ATR away)"
              f"  support {r['support_level']:.2f} ({r['dist_to_sup_atr']:.0f} ATR away)")


def level_table(bars, sw, atr_full, first, last, min_pivots, lookback,
                max_dist_atr=4.0, band_mult=0.5):
    """Strength-filtered levels per day, stored as an offset from the open so the placebo
    control can transplant them onto a different day's price path."""
    pos = np.arange(len(bars))
    H, L, O, C = (bars[c].to_numpy() for c in ("high", "low", "open", "close"))
    is_h = (sw["swing_high_mark"] == 1).to_numpy()
    is_l = (sw["swing_low_mark"] == 1).to_numpy()
    avail_h, price_h = pos[is_h] + PIVOT_LAG, H[is_h]
    avail_l, price_l = pos[is_l] + PIVOT_LAG, L[is_l]
    fwd = np.full(len(bars), np.nan)
    fwd[:-HORIZON] = (C[HORIZON:] / C[:-HORIZON] - 1) * 1e4

    ok = (last - first >= BARS_PER_DAY) & (np.arange(len(first)) >= lookback)
    days = sorted(bars["trading_day"].unique())
    out, base_bars = [], []
    for di in np.nonzero(ok)[0]:
        d0, d1 = first[di], last[di]
        d_prev = first[di - lookback]
        op, a = O[d0], np.nanmedian(atr_full[d0:d1])
        if not np.isfinite(a) or a <= 0:
            continue
        bw = band_mult * a
        f = fwd[d0:d1]
        base_bars.append(f[np.isfinite(f)])
        for prices, avail, side in ((price_h, avail_h, +1), (price_l, avail_l, -1)):
            pr = prices[(avail >= d_prev) & (avail < d0)]
            pr = pr[pr > op] if side > 0 else pr[pr < op]
            pr = pr[np.abs(pr - op) <= max_dist_atr * a]
            if len(pr) == 0:
                continue
            for b, c in pd.Series(np.round(pr / bw).astype(int)).value_counts().items():
                if c < min_pivots:
                    continue
                out.append({"day": pd.Timestamp(days[di]), "side": side,
                            "offset": b * bw - op, "atr": a, "pivots": int(c)})
    base = np.concatenate(base_bars)
    return pd.DataFrame(out), float((base < 0).mean()), float((base > 0).mean())


def score(bars, recs, base_dn, base_up) -> np.ndarray:
    """Reversal excess of each (day, offset-from-open, side) level vs its side-matched base."""
    O, H, L = (bars[c].to_numpy() for c in ("open", "high", "low"))
    C = bars["close"].to_numpy()
    first, last = day_spans(bars)
    day_of = {pd.Timestamp(x): i for i, x in enumerate(sorted(bars["trading_day"].unique()))}
    fwd = np.full(len(bars), np.nan)
    fwd[:-HORIZON] = (C[HORIZON:] / C[:-HORIZON] - 1) * 1e4
    res = []
    for r in recs.itertuples():
        di = day_of[r.day]
        d0, d1 = first[di], last[di]
        lvl = O[d0] + r.offset
        touch = (H[d0:d1] >= lvl) if r.side > 0 else (L[d0:d1] <= lvl)
        f = fwd[d0:d1][touch]
        f = f[np.isfinite(f)]
        if len(f) == 0:
            continue
        rev = float((f < 0).mean() if r.side > 0 else (f > 0).mean())
        res.append(rev - (base_dn if r.side > 0 else base_up))
    return np.asarray(res, dtype=float)


def transplant(recs: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Rebuild the level list using each day's *donor* offsets, so the same price path is
    scored against levels that have nothing to do with it. Same offsets-per-day distribution,
    wrong price locations - which is exactly what a real edge must survive.

    The donor map is a roll of the day list, not a shuffle: rolling by 1 <= k < n is a
    guaranteed derangement (no day ever donates to itself), whereas a sampled Series' to_dict()
    silently returns the identity - index and values are the same objects, so shuffling the
    rows shuffles nothing, and the 'placebo' would score the real levels against themselves.
    """
    donors = np.array(sorted(recs["day"].unique()), dtype="datetime64[ns]")
    if len(donors) < 2:
        raise ValueError("need at least two days with levels to build a placebo")
    rng = np.random.default_rng(seed)
    k = int(rng.integers(1, len(donors)))
    donor_of = {pd.Timestamp(a): pd.Timestamp(b) for a, b in zip(donors, np.roll(donors, k))}
    groups = {pd.Timestamp(day): g for day, g in recs.groupby("day")}
    rows = []
    for day in (pd.Timestamp(d) for d in donors):
        src = groups[donor_of[day]]
        for off, side in zip(src["offset"], src["side"]):
            rows.append({"day": day, "side": side, "offset": off})
    return pd.DataFrame(rows)


def placebo_control(bars, sw, atr_full, first, last, min_pivots, lookback, seed):
    """Returns (per-level records, summary rows) as well as printing, so the verification
    notebook can render this exact table instead of reimplementing the comparison."""
    recs, base_dn, base_up = level_table(bars, sw, atr_full, first, last, min_pivots, lookback)
    if recs.empty:
        print("  no levels extracted - nothing to control for")
        return recs, pd.DataFrame()

    print(f"levels extracted: {len(recs)} over {recs['day'].nunique()} days "
          f"(>= {min_pivots} pivots per 0.5 ATR band, last {lookback} days, "
          f"within 4 ATR of the open)")
    print(f"base rates: P(next {HORIZON} bars down)={base_dn:.1%}, P(up)={base_up:.1%} "
          f"-> a level only 'holds' if its reversal clears these")
    rows = []
    for name, v in (("real levels", score(bars, recs, base_dn, base_up)),
                    ("PLACEBO (another day's levels)",
                     score(bars, transplant(recs, seed), base_dn, base_up)),
                    ("any bar at day's running high (R side)",
                     _running_high_control(bars, recs, base_dn))):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) < 3:
            rows.append({"control": name, "n": len(v)})
            continue
        se = v.std(ddof=1) / np.sqrt(len(v))
        rows.append({"control": name, "n": len(v), "mean_excess": v.mean(),
                     "t": v.mean() / se, "share_positive": (v > 0).mean()})
    summary = pd.DataFrame(rows)
    for r in summary.itertuples():
        if not np.isfinite(r.mean_excess):
            print(f"  {r.control:34s} n={r.n:5d}  (too few samples)")
        else:
            print(f"  {r.control:34s} n={r.n:5d}  mean excess={r.mean_excess:+7.2%}  "
                  f"t={r.t:+7.2f}  share>0={r.share_positive:5.1%}")
    return recs, summary


def _running_high_control(bars, recs, base_dn) -> np.ndarray:
    """The mechanism the placebo cannot see: a bar that touched a resistance is, by
    construction, a bar sitting at a local extreme. Score the reversion of *every* bar at the
    day's running high - no levels involved - and the level effect's true size is the gap."""
    H, C = bars["high"].to_numpy(), bars["close"].to_numpy()
    first, last = day_spans(bars)
    day_of = {pd.Timestamp(x): i for i, x in enumerate(sorted(bars["trading_day"].unique()))}
    fwd = np.full(len(bars), np.nan)
    fwd[:-HORIZON] = (C[HORIZON:] / C[:-HORIZON] - 1) * 1e4
    out = []
    for day in map(pd.Timestamp, recs["day"].unique()):
        d0, d1 = first[day_of[day]], last[day_of[day]]
        seg = H[d0:d1]
        at_rh = seg >= np.maximum.accumulate(seg) - 1e-9
        f = fwd[d0:d1][at_rh]
        f = f[np.isfinite(f)]
        if len(f):
            out.append(float((f < 0).mean()) - base_dn)
    return np.asarray(out)


def named_levels(bars, first, last, atr_full, seed) -> pd.DataFrame:
    """Per-day levels from the two families whose distance from the open is actually
    meaningful - the prior trading day's extremes and the round-number grid - each paired
    with a placebo evaluated on the SAME day.

    Pairing within the day is what makes this a sharper control than the cross-day
    transplant: the day's drift, range and volatility are then held fixed, so a level has to
    beat a wrong-price-nothing-else-changed benchmark on the very same tape.

    Placebos: the prior-extreme level is jittered by a seeded +/-10-45 USD (same kind of
    number, wrong location, symmetric jitter so the distance distribution is unchanged in
    expectation); the round grids are shifted by a fixed non-round delta, which keeps the
    spacing and the distance-from-open distribution identical while landing on a price nobody
    anchors to.
    """
    O = bars["open"].to_numpy()
    day_hi = bars.groupby("trading_day")["high"].max().to_numpy()
    day_lo = bars.groupby("trading_day")["low"].min().to_numpy()
    days = [pd.Timestamp(x) for x in sorted(bars["trading_day"].unique())]
    rng = np.random.default_rng(seed)
    rows = []
    for di in range(1, len(days)):
        d0, d1 = first[di], last[di]
        if d1 - d0 < BARS_PER_DAY:
            continue
        op, a = O[d0], np.nanmedian(atr_full[d0:d1])
        if not np.isfinite(a) or a <= 0:
            continue
        for fam, side, real in (("prior-day high", +1, day_hi[di - 1]),
                                ("prior-day low", -1, day_lo[di - 1])):
            if not np.isfinite(real):
                continue
            jitter = float(rng.uniform(PLACEBO_SHIFT_LO, PLACEBO_SHIFT_HI))
            jitter *= rng.choice([-1.0, 1.0])
            rows.append({"day": days[di], "family": fam, "variant": "real", "side": side,
                         "level": float(real)})
            rows.append({"day": days[di], "family": fam, "variant": "placebo", "side": side,
                         "level": float(real) + jitter})
        for step, delta in ((50.0, 23.0), (100.0, 37.0)):
            for side in (+1, -1):
                fam = f"round ${step:.0f} {'above' if side > 0 else 'below'}"
                rows.append({"day": days[di], "family": fam, "variant": "real", "side": side,
                             "level": grid_level(op, step, 0.0, side)})
                rows.append({"day": days[di], "family": fam, "variant": "placebo", "side": side,
                             "level": grid_level(op, step, delta, side)})
    return pd.DataFrame(rows)


def score_named(bars, ev) -> pd.DataFrame:
    """Score the FIRST touch of each level inside its own day.

    First touch, not every bar beyond the level, because the event a trader could actually act
    on is the arrival. An event is only scoreable if the forward window still closes inside
    the day and clear of config.FLAT_BUFFER_BARS - the same-day-flat mandate says a trade that
    cannot be closed same-day is never taken, so counting it would score an edge that is
    untradeable by construction.
    """
    H, L, C = (bars[c].to_numpy() for c in ("high", "low", "close"))
    O = bars["open"].to_numpy()
    first, last = day_spans(bars)
    day_of = {pd.Timestamp(x): i for i, x in enumerate(sorted(bars["trading_day"].unique()))}
    recs = []
    for r in ev.itertuples():
        di = day_of[r.day]
        d0, d1 = first[di], last[di]
        hit = (np.nonzero(H[d0:d1] >= r.level)[0] if r.side > 0
               else np.nonzero(L[d0:d1] <= r.level)[0])
        rec = {"day": r.day, "family": r.family, "variant": r.variant, "side": r.side,
               "level": r.level, "touched": len(hit) > 0, "dist_atr": np.nan,
               "ev_pos": np.nan}
        for h in NAMED_HORIZONS:
            rec[f"fwd{h}"] = rec[f"follow{h}"] = np.nan
        if len(hit):
            t = d0 + int(hit[0])
            rec["ev_pos"] = int(t)
            rec["dist_atr"] = abs(r.level - O[d0]) / np.nanmedian(atr_cache(bars, d0, d1))
            for h in NAMED_HORIZONS:
                if t + h <= d1 - config.FLAT_BUFFER_BARS:
                    rec[f"fwd{h}"] = float((C[t + h] / C[t] - 1) * 1e4)
                    rec[f"follow{h}"] = rec[f"fwd{h}"] * r.side
        recs.append(rec)
    return pd.DataFrame(recs)


_ATR_CACHE: dict = {}


def atr_cache(bars, d0, d1) -> np.ndarray:
    """ATR(14) of the whole frame, computed once and sliced - recomputing it per day inside
    the scoring loop would be the slowest thing in the script for no change in the answer.
    Keyed on the frame's identity because the verification notebook now calls these functions
    too, and a cache that silently returns another frame's ATR would mislabel every distance."""
    key = id(bars)
    if key not in _ATR_CACHE:
        _ATR_CACHE[key] = MS.atr(bars, 14).to_numpy()
    return _ATR_CACHE[key][d0:d1]


def zone_events(bars, zones, horizons=NAMED_HORIZONS, max_search=276 * 5):
    """Event study: turn each armed zone into its first-return touch EPISODES and label them.

    For a zone (box [lo, hi], side, arm_i) price re-enters when a wick reaches the near edge
    (supply: high >= lo; demand: low <= hi). Consecutive in-box bars are ONE episode; a new
    episode needs price to leave and come back. The FIRST episode is `fresh`, later ones while
    the box is still intact (nothing CLOSED beyond the far edge) are `mitigated`, and the first
    episode at/after a close-through break is `broken`. `follow{h}` = side-signed forward bps,
    so a level that held shows a NEGATIVE number (price was rejected back). Tradability: the
    forward window must end before that day's flat buffer, else the event is dropped (NaN).
    """
    H, L, C = (bars[c].to_numpy() for c in ("high", "low", "close"))
    a = MS.atr(bars, 14).to_numpy()
    n = len(bars)
    day_last = (pd.Series(np.arange(n)).groupby(bars["trading_day"].to_numpy())
                .transform("max").to_numpy())
    fwd = {h: MS._fwd(bars["close"], h).to_numpy() for h in horizons}
    rows = []
    for z in zones.itertuples():
        lo, hi, side, arm = float(z.lo), float(z.hi), int(z.side), int(z.arm_i)
        stop = min(n, arm + 1 + max_search)
        first_break = None
        for t in range(arm + 1, stop):
            broke = (C[t] > hi) if side < 0 else (C[t] < lo)
            if broke:
                first_break = t
                break
        touches, prev = [], False
        for t in range(arm + 1, stop):
            inb = (H[t] >= lo) if side < 0 else (L[t] <= hi)
            if inb and not prev:
                touches.append(t)
            prev = inb
        seen_fresh = broken_taken = False
        for t in touches:
            if first_break is not None and t >= first_break:
                if broken_taken:
                    continue
                group, broken_taken = "broken", True
            elif not seen_fresh:
                group, seen_fresh = "fresh", True
            else:
                group = "mitigated"
            rec = {"zone_id": z.zone_id, "kind": z.kind, "side": side,
                   "group": group, "touch_pos": int(t)}
            for h in horizons:
                ok = (t + h) <= (day_last[t] - config.FLAT_BUFFER_BARS)
                rec[f"fwd{h}"] = (float(fwd[h][t] * 1e4)
                                  if ok and np.isfinite(fwd[h][t]) else np.nan)
                rec[f"follow{h}"] = (rec[f"fwd{h}"] * side
                                     if np.isfinite(rec[f"fwd{h}"]) else np.nan)
            rows.append(rec)
    return pd.DataFrame(rows)


def _paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Paired t of (a - b) on aligned samples; (nan, 0) if underivable."""
    d = a - b
    d = d[np.isfinite(d)]
    if len(d) < 3 or d.std(ddof=1) == 0:
        return float("nan"), len(d)
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d)


def zone_control(bars, zones, quiet=False):
    """The experiment from the spec: does FRESH&INTACT reject more than MITIGATED or BROKEN,
    when all three are 'price returned to a prior zone'?

    Primary contrast is WITHIN-ZONE (touch #1 vs touch #2+ of the SAME box), so the only thing
    differing is freshness. A level that holds shows a NEGATIVE follow3, so an edge is a
    fresh-mitigated difference that is significantly < 0. Pre-registered verdict per kind:
    fresh mean clears round-turn cost AND paired (fresh - mitigated) t < -2.5 AND fresh mean <
    broken mean. Returns (events, group_means, paired_table).
    """
    ev = zone_events(bars, zones)
    cost_bps = config.COST_ROUNDTURN / float(bars["close"].mean()) * 1e4
    trad = ev.dropna(subset=["follow3"]).copy()
    gm_rows = []
    for (kind, grp), g in trad.groupby(["kind", "group"], sort=False):
        v = g["follow3"].to_numpy()
        if len(v) < 10 or v.std(ddof=1) == 0:
            continue
        gm_rows.append({"kind": kind, "group": grp, "n": len(v),
                        "mean_follow3": round(float(v.mean()), 2),
                        "t_vs0": round(float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))), 2)})
    gm = pd.DataFrame(gm_rows)

    pr_rows, verdicts = [], {}
    for kind in ("base", "pivot"):
        sub = trad[trad["kind"] == kind]
        f = sub[sub["group"] == "fresh"].groupby("zone_id")["follow3"].mean()
        m = sub[sub["group"] == "mitigated"].groupby("zone_id")["follow3"].mean()
        both = pd.concat([f.rename("f"), m.rename("m")], axis=1).dropna()
        t, npair = _paired_t(both["f"].to_numpy(), both["m"].to_numpy()) if len(both) else (float("nan"), 0)
        if npair:
            pr_rows.append({"kind": kind, "contrast": "fresh - mitigated", "n_pairs": npair,
                            "diff": round(float((both["f"] - both["m"]).mean()), 2),
                            "t": round(t, 2)})
        fresh_mean = float(f.mean()) if len(f) else float("nan")
        broken = sub[sub["group"] == "broken"]["follow3"]
        broken_mean = float(broken.mean()) if len(broken) else float("nan")
        edge = (len(f) >= 10 and npair >= 10 and fresh_mean < -cost_bps
                and np.isfinite(t) and t < -2.5
                and (not np.isfinite(broken_mean) or fresh_mean < broken_mean))
        verdicts[kind] = {"fresh_mean": fresh_mean, "broken_mean": broken_mean,
                          "paired_t": t, "cost_bps": cost_bps, "edge": bool(edge)}

    if not quiet:
        print(f"round-turn cost = {cost_bps:.1f} bps; follow3 is side-signed -> a HELD zone is "
              f"NEGATIVE; an edge needs fresh < -cost and paired t < -2.5\n")
        print("  group means (follow3 bps):")
        print("  " + (gm.to_string(index=False) if len(gm) else "(no group with n>=10)").replace("\n", "\n  "))
        print("\n  within-zone paired contrast (touch#1 vs touch#2+ of the SAME box):")
        print("  " + (pd.DataFrame(pr_rows).to_string(index=False) if pr_rows
                      else "(no zone had both a fresh and a mitigated touch)").replace("\n", "\n  "))
        for kind, v in verdicts.items():
            tag = "SURVIVES the control" if v["edge"] else "FAILS the control (null)"
            print(f"\n  [{kind}] fresh={v['fresh_mean']:.1f} broken={v['broken_mean']:.1f} "
                  f"paired_t={v['paired_t']:.2f} cost={v['cost_bps']:.1f} -> {tag}")
        print("\n  note: 2 kinds x 2 contrasts is ~4 tests; the largest |t| under a true null is "
              "already ~2.0,\n  which is why the pre-registered bar is |t|>2.5, not |t|>2.")
    return ev, gm, pd.DataFrame(pr_rows)


def named_control(bars, ev):
    """Real vs within-day placebo, paired by day, per level family.

    Returns (per-event scores, family summary). The summary is built once here and only then
    printed, so the verification notebook renders the identical object rather than a second
    implementation of the pairing that could disagree with this one.
    """
    sc = score_named(bars, ev)
    cost_bps = config.COST_ROUNDTURN / float(bars["close"].mean()) * 1e4
    print(f"round-turn cost = {config.COST_ROUNDTURN:.2f} USD = {cost_bps:.1f} bps at "
          f"{bars['close'].mean():.0f}; follow-through has to clear that to be an edge\n")
    rows = []
    for fam, grp in sc.groupby("family", sort=False):
        real = grp[grp["variant"] == "real"].set_index("day")
        plac = grp[grp["variant"] == "placebo"].set_index("day")
        both = (real[["follow3", "fwd3", "side"]]
                .join(plac[["follow3", "fwd3"]], suffixes=("_r", "_p"), how="inner")
                .dropna(subset=["follow3_r", "follow3_p", "fwd3_r", "fwd3_p"]))
        rec = {"family": fam, "days": len(real), "touched_real": int(real["touched"].sum()),
               "touched_placebo": int(plac["touched"].sum()), "pairs": len(both)}
        if len(both) >= 10:
            # reversal = price came back inside the level 15m after the arrival
            rec["rev3_real"] = float((both["fwd3_r"] * both["side"] < 0).mean())
            rec["rev3_placebo"] = float((both["fwd3_p"] * both["side"] < 0).mean())
            rec["follow3_real"] = float(both["follow3_r"].mean())
            rec["follow3_placebo"] = float(both["follow3_p"].mean())
            d = (both["follow3_r"] - both["follow3_p"]).to_numpy()
            rec["paired_t"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
        rows.append(rec)
    summary = pd.DataFrame(rows)
    print(_named_table(summary).to_string(index=False))
    return sc, summary


NAMED_HEADERS = {"family": "family", "days": "days", "touched_real": "touched",
                 "touched_placebo": "plac", "pairs": "pairs", "rev3_real": "rev3 real",
                 "rev3_placebo": "rev3 plac", "follow3_real": "follow3 bps",
                 "follow3_placebo": "f3 plac", "paired_t": "paired t"}


def _named_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Display copy: follow3 in bps, reversal as a rate. Values only - the numbers stay numeric
    in `summary` for anything that has to test them."""
    s = summary.copy()
    for c in ("rev3_real", "rev3_placebo"):
        s[c] = s[c].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}")
    for c in ("follow3_real", "follow3_placebo"):
        s[c] = s[c].map(lambda v: "-" if pd.isna(v) else f"{v:+.1f}")
    s["paired_t"] = s["paired_t"].map(lambda v: "-" if pd.isna(v) else f"{v:+.2f}")
    return s[list(NAMED_HEADERS)].rename(columns=NAMED_HEADERS)


def extreme_baseline(bars, sc):
    """Is the follow-through the LEVEL's, or simply 'the day printed a new extreme'?

    prior_day_range reports a breakout above the prior-day high continuing +2.8 bps at t~2.2,
    which clears the 1 bps round turn and looks like the one surviving level effect. But the
    first bar to touch a resistance standing above the open is *necessarily* a bar making a new
    day high - so the same trade could be taken on that event with no level in the system. This
    pairs the two by day: if the generic new-extreme row matches the level row, the level is
    decoration on a momentum signal.

    Returns (generic-event table, level-vs-generic paired table), both also printed.
    """
    H, L, O, C = (bars[c].to_numpy() for c in ("high", "low", "open", "close"))
    first, last = day_spans(bars)
    days = [pd.Timestamp(x) for x in sorted(bars["trading_day"].unique())]
    gen = []
    for di, (d0, d1) in enumerate(zip(first, last)):
        if d1 - d0 < BARS_PER_DAY:
            continue
        op = O[d0]
        for side in (+1, -1):
            seg = H[d0:d1] if side > 0 else L[d0:d1]
            beyond = seg > op if side > 0 else seg < op
            hit = np.nonzero(beyond)[0]
            follow = np.nan
            if len(hit):
                t = d0 + int(hit[0])
                if t + 3 <= d1 - config.FLAT_BUFFER_BARS:
                    follow = float((C[t + 3] / C[t] - 1) * 1e4) * side
            gen.append({"day": days[di], "side": side, "generic_follow3": follow})
    g = pd.DataFrame(gen)

    print("\n  the level vs the bare event of a new day extreme (paired by day, follow3 bps):")
    # the generic event's own significance, so a null level result is not read as a null market:
    # the new-extreme momentum may be real and simply have nothing to do with where the level is
    generic = []
    for side, nm in ((+1, "first new day HIGH"), (-1, "first new day LOW")):
        v = g[g["side"] == side]["generic_follow3"].dropna().to_numpy()
        se = v.std(ddof=1) / np.sqrt(len(v))
        generic.append({"event": nm, "mean": v.mean(), "t vs 0": v.mean() / se, "n": len(v)})
    generic = pd.DataFrame(generic)
    print("    " + generic.round(2).to_string(index=False).replace("\n", "\n    "))
    print()
    real = sc[sc["variant"] == "real"].dropna(subset=["follow3"])
    rows = []
    for (fam, side), grp in real.groupby(["family", "side"], sort=False):
        base = g[g["side"] == side].dropna(subset=["generic_follow3"]).set_index("day")
        pair = grp.set_index("day")[["follow3"]].join(base[["generic_follow3"]], how="inner")
        if len(pair) < 20:
            continue
        d = (pair["follow3"] - pair["generic_follow3"]).to_numpy()
        rows.append({"level family": fam, "level": pair["follow3"].mean(),
                     "generic": pair["generic_follow3"].mean(), "diff": d.mean(),
                     "t": d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), "n": len(d)})
    paired = pd.DataFrame(rows)
    print("    " + paired.round(2).to_string(index=False).replace("\n", "\n    "))
    print("    -> a small |t| here means the level adds nothing over 'price just made a new "
          "day\n       extreme', which needs no S/R machinery at all to trade.")
    print("    -> note the multiple-comparison cost on both paired tables: with 6 families, the\n"
          "       largest |t| expected under a true null is already ~2.0, so a lone t of 2\n"
          "       is not evidence.")
    return generic, paired


def make_charts(bars, sw, ld, lvl, days, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(days), 1, figsize=(15, 5 * len(days)))
    for ax, day in zip(np.atleast_1d(axes), days):
        idx = bars.index[bars["trading_day"] == day]
        d = bars.loc[idx]
        x = idx.to_pydatetime()
        ax.plot(x, d["high"], lw=0.6, color="0.75", label="bar high")
        ax.plot(x, d["low"], lw=0.6, color="0.75", ls="--", label="bar low")
        ax.plot(x, d["close"], lw=1.3, color="navy", label="close")
        ax.step(x, ld.loc[idx, "resistance_level"], where="post", color="crimson", lw=1.4,
                label="resistance (5-day running extreme)")
        ax.step(x, ld.loc[idx, "support_level"], where="post", color="seagreen", lw=1.4,
                label="support (5-day running extreme)")
        ph, pl = lvl.loc[idx, "prev_high"].iloc[0], lvl.loc[idx, "prev_low"].iloc[0]
        if np.isfinite(ph):
            ax.axhline(ph, color="crimson", ls=":", lw=1.2)
            ax.text(x[0], ph, f" prev-day high {ph:.2f}", color="crimson", fontsize=8, va="bottom")
        if np.isfinite(pl):
            ax.axhline(pl, color="seagreen", ls=":", lw=1.2)
            ax.text(x[0], pl, f" prev-day low {pl:.2f}", color="seagreen", fontsize=8, va="top")
        for rn in (d["close"] / 50).round().mul(50).unique():
            if d["low"].min() <= rn <= d["high"].max():
                ax.axhline(rn, color="darkorange", ls="-.", lw=0.7, alpha=0.55)
        mh = (sw.loc[idx, "swing_high_mark"] == 1).to_numpy()
        ml = (sw.loc[idx, "swing_low_mark"] == 1).to_numpy()
        ax.scatter(np.array(x)[mh], d["high"].to_numpy()[mh], marker="v", s=26, color="crimson",
                   zorder=5, label="confirmed swing high")
        ax.scatter(np.array(x)[ml], d["low"].to_numpy()[ml], marker="^", s=26, color="seagreen",
                   zorder=5, label="confirmed swing low")
        ax.set_title(f"XAUUSD M5 - trading day {day.date()} "
                     f"(HKT {idx[0].strftime('%H:%M')} -> {idx[-1].strftime('%H:%M')})", fontsize=11)
        ax.set_ylabel("price (USD)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=4, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    print(f"\nchart written: {out_path}")


def _jsonable(v):
    """float or None - NaN/inf would be invalid JSON and the JS side has to see null to
    break the level step line rather than draw a spike to zero."""
    v = float(v)
    return v if np.isfinite(v) else None


def _day_payload(bars, sw, ld, lvl, day):
    """Everything one interactive panel needs for a single day, as plain JSON-safe values.

    The x-axis is the bar index, not the timestamp: the M5 grid is contiguous inside a
    trading day, so plotting against the index keeps candles evenly spaced and lets the
    level step lines line up with the bars they were computed from.
    """
    idx = bars.index[bars["trading_day"] == day]
    d, swd, ldd = bars.loc[idx], sw.loc[idx], ld.loc[idx]
    o = [_jsonable(x) for x in d["open"]]
    h = [_jsonable(x) for x in d["high"]]
    l = [_jsonable(x) for x in d["low"]]
    c = [_jsonable(x) for x in d["close"]]
    ish = swd["swing_high_mark"].to_numpy()
    isl = swd["swing_low_mark"].to_numpy()
    lo_all = min(x for x in l if x is not None)
    hi_all = max(x for x in h if x is not None)
    ph = _jsonable(lvl.loc[idx, "prev_high"].iloc[0])
    pl = _jsonable(lvl.loc[idx, "prev_low"].iloc[0])
    rounds = sorted(float(r) for r in (d["close"] / 50).round().mul(50).unique()
                    if lo_all <= r <= hi_all)
    note = (f"{len(d)} bars   range {lo_all:.2f}-{hi_all:.2f}   open {o[0]:.2f}")
    if ph is not None:
        note += f"   prior-day high {ph:.2f} -> touched={hi_all >= ph}"
    if pl is not None:
        note += f"   prior-day low {pl:.2f} -> touched={lo_all <= pl}"
    return {
        "date": str(pd.Timestamp(day).date()),
        "span": f"{idx[0].strftime('%H:%M')} -> {idx[-1].strftime('%H:%M')} HKT",
        "note": note,
        "times": [t.strftime("%H:%M") for t in idx],
        "o": o, "h": h, "l": l, "c": c,
        "res": [_jsonable(x) for x in ldd["resistance_level"]],
        "sup": [_jsonable(x) for x in ldd["support_level"]],
        "ph": ph, "pl": pl,
        "rounds": rounds,
        "mh": [{"i": int(i), "p": h[i]} for i in range(len(h)) if ish[i] == 1 and h[i] is not None],
        "ml": [{"i": int(i), "p": l[i]} for i in range(len(l)) if isl[i] == 1 and l[i] is not None],
    }


def make_html(bars, sw, ld, lvl, days, out_path) -> None:
    """Self-contained interactive HTML - no CDN, no plotly, works offline by double-clicking.

    It is the same extraction as make_charts (pivots, the 5-day running-extreme channel,
    the prior-day extremes, the round grid), just inspectable: toggle each layer off to see
    what it adds, hover any bar for its OHLC and the level sitting there, drag to zoom. The
    point is to let a human verify the level *placement* is faithful before trusting the
    placebo verdict in the tables - the charts are evidence, not decoration.
    """
    import json

    payload = {"meta": __doc__.splitlines()[0],
               "days": [_day_payload(bars, sw, ld, lvl, d) for d in days]}
    html = _HTML_TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    Path(out_path).write_text(html, encoding="utf-8")
    print(f"interactive html written: {out_path}  "
          f"({len(html) // 1024} KB, {len(days)} days)")


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Support / Resistance spot-check</title>
<style>
  :root { --res:#c0392b; --sup:#2e8b57; --prev:#8e44ad; --round:#e67e22; --close:#1f3b73; }
  * { box-sizing: border-box; }
  body { font: 13px/1.4 -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 0; color: #222; background: #fafafa; }
  header { padding: 12px 16px; background: #fff; border-bottom: 1px solid #e2e2e2; }
  h1 { font-size: 16px; margin: 0 0 4px; }
  .sub { color: #666; font-size: 12px; }
  .bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px 16px; background: #fff; border-bottom: 1px solid #eee; position: sticky; top: 0; z-index: 5; }
  .tabs button { border: 1px solid #ccc; background: #f4f4f4; padding: 5px 10px; border-radius: 6px; cursor: pointer; }
  .tabs button.on { background: #1f3b73; color: #fff; border-color: #1f3b73; }
  .layers label { margin-right: 12px; cursor: pointer; white-space: nowrap; }
  .layers input { vertical-align: middle; margin-right: 3px; }
  button.act { border: 1px solid #ccc; background: #fff; padding: 5px 10px; border-radius: 6px; cursor: pointer; }
  #wrap { padding: 12px 16px; }
  #note { margin: 2px 0 8px; color: #444; }
  #chart { position: relative; background: #fff; border: 1px solid #e2e2e2; border-radius: 8px; }
  svg { display: block; width: 100%; height: auto; cursor: crosshair; user-select: none; }
  #tip { position: absolute; pointer-events: none; background: rgba(255,255,255,.97); border: 1px solid #ccc; border-radius: 6px; padding: 6px 8px; font-size: 11px; box-shadow: 0 2px 6px rgba(0,0,0,.12); display: none; white-space: nowrap; }
  #tip b { color: #1f3b73; }
  .k { display:inline-block; width: 46px; color:#888; }
  footer { padding: 10px 16px 24px; color: #777; font-size: 11px; }
</style></head>
<body>
<header><h1 id="title">Support / Resistance spot-check</h1>
  <div class="sub">Candles are the day's raw M5 bars. Every overlay is what the causal extractor actually returned - no future information. Toggle a layer to see if the day's reaction tracks it. Drag horizontally to zoom, double-click to reset.</div>
</header>
<div class="bar">
  <span class="tabs" id="tabs"></span>
  <span class="layers" id="layers"></span>
  <button class="act" id="reset">reset zoom</button>
</div>
<div id="wrap"><div id="note"></div><div id="chart"><svg id="svg" viewBox="0 0 1000 470" preserveAspectRatio="none"></svg><div id="tip"></div></div></div>
<footer id="foot"></footer>
<script>
const DATA = __DATA__;
const W=1000,H=470,mL=56,mR=18,mT=14,mB=30;
let cur=0, view=null;
const T={candles:true,res:true,sup:true,prev:true,rounds:true,swings:true};
const LBL={candles:'candles',res:'resistance (5d)',sup:'support (5d)',prev:'prior-day extremes',rounds:'round $50 grid',swings:'confirmed pivots'};
const day=()=>DATA.days[cur];

function bounds(){
  const D=day(), n=D.o.length-1;
  const i0=view?view[0]:0, i1=view?view[1]:n;
  let lo=Infinity, hi=-Infinity;
  const add=v=>{ if(v!=null){ if(v<lo)lo=v; if(v>hi)hi=v; } };
  for(let i=i0;i<=i1;i++){
    if(T.candles){ add(D.l[i]); add(D.h[i]); }
    if(T.res) add(D.res[i]);
    if(T.sup) add(D.sup[i]);
  }
  if(T.prev){ add(D.ph); add(D.pl); }
  if(!isFinite(lo)){ for(let i=0;i<=n;i++){add(D.l[i]);add(D.h[i]);} }
  const pad=(hi-lo)*0.06||1; return {i0,i1,lo:lo-pad,hi:hi+pad};
}
function niceTicks(lo,hi,n){const s0=(hi-lo)/n,m=Math.pow(10,Math.floor(Math.log10(s0))),r=s0/m;let st=(r<1.5?1:r<3?2:r<7?5:10)*m;const out=[];for(let v=Math.ceil(lo/st)*st;v<=hi+1e-9;v+=st)out.push(v);return out;}

function render(){
  const D=day(), b=bounds(), n=D.o.length-1;
  const dx=(W-mL-mR)/Math.max(1,b.i1-b.i0);
  const X=i=>mL+(i-b.i0)*dx, Y=p=>mT+(b.hi-p)/(b.hi-b.lo)*(H-mT-mB);
  let s='';
  niceTicks(b.lo,b.hi,6).forEach(t=>{const y=Y(t);s+=`<line x1="${mL}" y1="${y}" x2="${W-mR}" y2="${y}" stroke="#eee"/><text x="${mL-5}" y="${y+3}" font-size="10" text-anchor="end" fill="#777">${t.toFixed(1)}</text>`;});
  const step=Math.max(1,Math.round((b.i1-b.i0)/9));
  for(let i=b.i0;i<=b.i1;i+=step) s+=`<text x="${X(i)}" y="${H-mB+16}" font-size="9" text-anchor="middle" fill="#777">${D.times[i]}</text>`;
  const line=(arr,color,dash,w)=>{let d='',pen=false;for(let i=b.i0;i<=b.i1;i++){const v=arr[i];if(v==null){pen=false;continue;}d+=(pen?'L':'M')+X(i).toFixed(1)+' '+Y(v).toFixed(1)+' ';pen=true;}return d?`<path d="${d}" fill="none" stroke="${color}" stroke-width="${w}" ${dash?'stroke-dasharray="5 3"':''}/>`:'';};
  const hline=(p,color,dash,lab)=>{if(p==null||p<b.lo||p>b.hi)return '';const y=Y(p);return `<line x1="${mL}" y1="${y}" x2="${W-mR}" y2="${y}" stroke="${color}" stroke-width="1.2" ${dash?'stroke-dasharray="3 3"':''}/><text x="${W-mR-2}" y="${y-3}" fill="${color}" font-size="10" text-anchor="end">${lab} ${p.toFixed(2)}</text>`;};
  if(T.rounds) D.rounds.forEach(r=>s+=`<line x1="${mL}" y1="${Y(r)}" x2="${W-mR}" y2="${Y(r)}" stroke="var(--round)" stroke-width="0.7" stroke-dasharray="2 4" opacity="0.6"/>`);
  if(T.prev){s+=hline(D.ph,'var(--prev)',true,'prev high');s+=hline(D.pl,'var(--prev)',true,'prev low');}
  if(T.res)s+=line(D.res,'var(--res)',false,1.7);
  if(T.sup)s+=line(D.sup,'var(--sup)',false,1.7);
  if(T.candles){const bw=Math.max(1.5,dx*0.62);for(let i=b.i0;i<=b.i1;i++){if(D.h[i]==null)continue;const up=D.c[i]>=D.o[i],col=up?'#2e8b57':'#c0392b',xw=X(i);s+=`<line x1="${xw}" y1="${Y(D.h[i])}" x2="${xw}" y2="${Y(D.l[i])}" stroke="${col}" stroke-width="1"/>`;const yo=Y(D.o[i]),yc=Y(D.c[i]);s+=`<rect x="${xw-bw/2}" y="${Math.min(yo,yc)}" width="${bw}" height="${Math.max(1,Math.abs(yc-yo))}" fill="${col}" opacity="0.9"/>`;}}
  if(T.swings){D.mh.forEach(m=>{if(m.i>=b.i0&&m.i<=b.i1){const x=X(m.i),y=Y(m.p);s+=`<path d="M${x-5} ${y-8}L${x+5} ${y-8}L${x} ${y-1}Z" fill="var(--res)"/>`;}});D.ml.forEach(m=>{if(m.i>=b.i0&&m.i<=b.i1){const x=X(m.i),y=Y(m.p);s+=`<path d="M${x-5} ${y+8}L${x+5} ${y+8}L${x} ${y+1}Z" fill="var(--sup)"/>`;}});}
  s+=`<line id="cx" x1="0" y1="${mT}" x2="0" y2="${H-mB}" stroke="#333" stroke-dasharray="2 2" opacity="0"/>`;
  s+=`<rect id="sel" x="0" y="${mT}" width="0" height="${H-mT-mB}" fill="#1f3b73" opacity="0"/>`;
  const svg=document.getElementById('svg'); svg.innerHTML=s;
  svg._b=b; svg._X=X; svg._dx=dx;
  document.getElementById('note').innerHTML=`<b>${D.date}</b> (${D.span}) &nbsp; ${D.note}`;
}

function buildTabs(){document.getElementById('tabs').innerHTML=DATA.days.map((d,i)=>`<button data-i="${i}" class="${i===cur?'on':''}">${d.date}</button>`).join('');}
function buildLayers(){document.getElementById('layers').innerHTML=Object.keys(T).map(k=>`<label><input type="checkbox" data-k="${k}" ${T[k]?'checked':''}>${LBL[k]}</label>`).join('');}

document.getElementById('tabs').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;cur=+b.dataset.i;view=null;buildTabs();render();});
document.getElementById('layers').addEventListener('change',e=>{T[e.target.dataset.k]=e.target.checked;render();});
document.getElementById('reset').addEventListener('click',()=>{view=null;render();});

const svg=document.getElementById('svg'), tip=document.getElementById('tip');
let drag=null;
function vx(e){const r=svg.getBoundingClientRect();return (e.clientX-r.left)/r.width*W;}
svg.addEventListener('mousedown',e=>{drag={x0:vx(e)};});
svg.addEventListener('mousemove',e=>{
  const b=svg._b; if(!b)return; const x=vx(e);
  if(drag){drag.x1=x;const sel=svg.querySelector('#sel');const a=Math.min(drag.x0,x),c2=Math.max(drag.x0,x);sel.setAttribute('x',a);sel.setAttribute('width',c2-a);sel.setAttribute('opacity','0.15');tip.style.display='none';return;}
  const i=Math.round((x-mL)/svg._dx+b.i0); if(i<b.i0||i>b.i1||i<0||i>=day().o.length){tip.style.display='none';svg.querySelector('#cx').setAttribute('opacity','0');return;}
  const D=day(),cx=svg._X(i);svg.querySelector('#cx').setAttribute('x1',cx);svg.querySelector('#cx').setAttribute('x2',cx);svg.querySelector('#cx').setAttribute('opacity','0.5');
  const fmt=v=>v==null?'-':v.toFixed(2);
  let rows=`<b>${D.date} ${D.times[i]}</b><br><span class="k">O</span>${fmt(D.o[i])} <span class="k">H</span>${fmt(D.h[i])}<br><span class="k">L</span>${fmt(D.l[i])} <span class="k">C</span>${fmt(D.c[i])}<br><span class="k">resist</span>${fmt(D.res[i])} <span class="k">support</span>${fmt(D.sup[i])}<br>`;
  if(D.ph!=null)rows+=`<span class="k">p-high</span>${fmt(D.ph)} <span class="k">p-low</span>${fmt(D.pl)}<br>`;
  tip.innerHTML=rows; tip.style.display='block';
  const r=svg.getBoundingClientRect(); tip.style.left=Math.min(r.width-150, cx/W*r.width+12)+'px'; tip.style.top=(e.clientY-r.top+12)+'px';
});
svg.addEventListener('mouseleave',()=>{tip.style.display='none';if(svg._b)svg.querySelector('#cx').setAttribute('opacity','0');});
window.addEventListener('mouseup',e=>{
  if(!drag||drag.x1==null){drag=null;return;}
  const b=svg._b, dx=svg._dx; const toI=x=>Math.round((x-mL)/dx+b.i0);
  let a=Math.max(0,toI(Math.min(drag.x0,drag.x1))), c2=Math.min(day().o.length-1,toI(Math.max(drag.x0,drag.x1)));
  drag=null; svg.querySelector('#sel').setAttribute('opacity','0');
  if(c2-a>=3){view=[a,c2];render();}
});
svg.addEventListener('dblclick',()=>{view=null;render();});

document.getElementById('title').textContent=DATA.meta;
document.getElementById('foot').textContent=`${DATA.days.length} sampled trading days - XAUUSD M5. Levels are causal: a pivot is only drawn where it was knowable (3 bars later), and the channel is the running extreme of confirmed pivots only.`;
buildTabs();buildLayers();render();
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=4, help="random trading days to sample")
    ap.add_argument("--seed", type=int, default=SEED, help="sampling seed (reproducible)")
    ap.add_argument("--min-pivots", type=int, default=MIN_PIVOTS, help="band strength threshold")
    ap.add_argument("--lookback", type=int, default=LOOKBACK_DAYS,
                    help="days of pivot history for levels")
    ap.add_argument("--level-set", choices=("named", "pivots", "both", "zones"), default="named",
                    help="named = prior-day extremes + round grid, each with a within-day "
                         "placebo; pivots = the clustered-pivot stream with a cross-day placebo; "
                         "zones = the fresh/unbroken/newest zone test (see the zone S/R spec)")
    ap.add_argument("--no-placebo", action="store_true", help="skip the sweep and control")
    ap.add_argument("--out", default=str(Path(config.CACHE_DIR) / "sr_spotcheck.png"))
    ap.add_argument("--html", default=str(Path(config.CACHE_DIR) / "sr_spotcheck.html"),
                    help="interactive HTML output path; pass '' to skip")
    args = ap.parse_args()

    bars = load_bars()
    print(f"{len(bars)} M5 bars, {bars.index[0].date()} .. {bars.index[-1].date()}; "
          f"{bars['trading_day'].nunique()} trading days")

    sw = MS.swings(bars, k=PIVOT_LAG)
    ld = MS.level_distances(bars, k=PIVOT_LAG)
    lvl = MS.prior_day_levels(bars)
    ld = ld.assign(close=bars["close"])

    real_days = [d for d in sorted(bars["trading_day"].unique())
                 if int((bars["trading_day"] == d).sum()) >= BARS_PER_DAY]
    rng = np.random.default_rng(args.seed)
    sample = [pd.Timestamp(d) for d in rng.choice(real_days, size=min(args.days, len(real_days)),
                                                 replace=False)]
    for day in sorted(sample):
        describe_day(bars, sw, ld, lvl, day)

    make_charts(bars, sw, ld, lvl, sorted(sample), args.out)
    if args.html:
        make_html(bars, sw, ld, lvl, sorted(sample), args.html)

    if not args.no_placebo:
        first, last = day_spans(bars)
        atr_full = MS.atr(bars, 14).to_numpy()
        if args.level_set in ("named", "both"):
            print(f"\n{'=' * 108}\nNAMED LEVELS vs WITHIN-DAY PLACEBO - prior-day extremes and "
                  f"the round grid\n{'=' * 108}")
            print("  Each row compares the real level against the same construction placed at a "
                  "price\n  nobody watches, on the SAME day and the SAME tape, so the day's own "
                  "drift cancels.\n  follow3 = side-signed 15m return after the first touch: "
                  "negative means the level held.\n")
            sc, _named = named_control(bars, named_levels(bars, first, last, atr_full, args.seed))
            summarise_named(sc)
            extreme_baseline(bars, sc)
        if args.level_set in ("pivots", "both"):
            print(f"\n{'=' * 108}\nPIVOT-CLUSTER LEVELS vs CROSS-DAY PLACEBO - "
                  f"{'same run, for reference' if args.level_set == 'both' else ''}\n{'=' * 108}")
            placebo_control(bars, sw, atr_full, first, last, args.min_pivots, args.lookback,
                            args.seed)
            print("  -> if the placebo matches the real row, the extracted levels carry no "
                  "information\n     beyond 'price was at a local extreme'.")
        if args.level_set == "zones":
            print(f"\n{'=' * 108}\nZONE S/R: fresh&intact vs mitigated vs broken - "
                  f"spec docs/superpowers/specs/2026-12-01-zone-support-resistance-design.md\n{'=' * 108}")
            zones = MS.swing_zones(bars, k=PIVOT_LAG)
            print(f"  {len(zones)} zones ({(zones['kind']=='base').sum()} base, "
                  f"{(zones['kind']=='pivot').sum()} pivot)")
            zone_control(bars, zones)


def summarise_named(sc: pd.DataFrame) -> None:
    """The two numbers that decide whether a level is worth trading: the level's own
    follow-through against the placebo, and whether the gap survives round-turn cost."""
    real = sc[sc["variant"] == "real"].dropna(subset=["follow3"])
    print(f"\n  all named levels pooled: mean follow3 = {real['follow3'].mean():+.1f} bps on "
          f"n={len(real)} first touches\n"
          f"  mean |distance| of a real level from the open = "
          f"{real['dist_atr'].mean():.2f} ATR, vs the pivot stream's 0.06 ATR -\n"
          f"  these levels are far enough away to be a decision rather than a formality.")


if __name__ == "__main__":
    main()
