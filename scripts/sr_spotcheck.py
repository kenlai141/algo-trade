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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=4, help="random trading days to sample")
    ap.add_argument("--seed", type=int, default=SEED, help="sampling seed (reproducible)")
    ap.add_argument("--min-pivots", type=int, default=MIN_PIVOTS, help="band strength threshold")
    ap.add_argument("--lookback", type=int, default=LOOKBACK_DAYS,
                    help="days of pivot history for levels")
    ap.add_argument("--level-set", choices=("named", "pivots", "both"), default="named",
                    help="named = prior-day extremes + round grid, each with a within-day "
                         "placebo; pivots = the clustered-pivot stream with a cross-day placebo")
    ap.add_argument("--no-placebo", action="store_true", help="skip the sweep and control")
    ap.add_argument("--out", default=str(Path(config.CACHE_DIR) / "sr_spotcheck.png"))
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
