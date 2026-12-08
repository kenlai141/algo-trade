"""Plot one randomly chosen trading week of XAUUSD M5 with its key levels drawn as horizontal lines.

Levels come from the repo's own causal machinery, never eyeballed off the chart:

* prior-day high / low -- `market_structure.prior_day_levels`, shifted one day so a bar never sees
  its own still-forming extreme. Drawn only across the day it is live, which is how intraday
  traders actually reference it.
* the $50 / $100 round grid -- gold gravitates to round numbers, so every grid line inside the
  week's range is drawn ($100 solid, $50 dotted).
* week high / low -- the range the week actually traded in.
* confirmed pivots (swings k=3) as small markers, so the eye can see where the levels came from.
* sideways stretches -- `sideways_spans`: >= 3h that stayed inside a band of 0.35 x the week's
  median day range AND went nowhere (efficiency ratio <= 0.15). Only the two EDGES are drawn, as
  lines - that is where a range gets sold, bought, or broken, and a filled box over the candles
  hides the price action that made the range. Edges are counted too: an edge nobody tested is just
  a wick. The time-at-price centre of mass is drawn dotted as secondary context only.

Usage:
    .venv/bin/python scripts/week_levels_plot.py                     # random week, prints the seed
    .venv/bin/python scripts/week_levels_plot.py --seed 7 --days 5   # reproducible
    .venv/bin/python scripts/week_levels_plot.py --out docs/figures/week.png

Honest framing (see scripts/sr_spotcheck.py): the spot-check found these lines mark *locations*,
not edges -- prior-day levels do not reverse better than a bare "the day printed a new extreme"
event, and pivot-cluster levels sit a median 0.06 ATR from price. Read the chart as structure, not
as buy/sell signals.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import config  # noqa: E402
from alpharesearch import market_structure as MS  # noqa: E402

BARS_PER_DAY = 200      # days with fewer bars are data gaps, not trading days (sr_spotcheck)
PIVOT_K = 3             # swings(k): a pivot at i is knowable at i + k
ROUND_STEPS = (50.0, 100.0)
#: a sideways box may be no wider than this x the week's median day range (cache median 72.2 USD,
#: so ~25 USD: about a third of a normal day, which is what an eye reads as "a box")
SIDEWAYS_BAND_FRAC = 0.35
#: bars in a stretch before it is worth drawing (36 x M5 = 3h)
SIDEWAYS_MIN_BARS = 36
#: Kaufman efficiency ratio |close_end - close_start| / sum|delta close| under which a contained
#: stretch counts as going sideways rather than drifting diagonally (contained boxes run p50 = 0.10)
SIDEWAYS_MAX_ER = 0.15
#: price bins used to build the time-at-price distribution inside a sideways box
PRICE_BINS = 24
#: a box edge counts as tested when price reaches within this fraction of the box width of it
EDGE_TOL_FRAC = 0.1


def load_bars() -> pd.DataFrame:
    p = Path(config.CACHE_DIR) / "bars.parquet"
    if not p.exists():
        raise SystemExit(f"{p} missing - run scripts/build_cache.py first")
    return pd.read_parquet(p).set_index("datetime").sort_index()


def day_bounds(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(day timestamps, first bar, last bar) positionally, in chronological order."""
    td = bars["trading_day"].to_numpy()
    days = pd.unique(td)
    first = np.searchsorted(td, days)
    return days, first, np.append(first[1:], len(bars))


def pick_week(days, first, last, rng, n_days=5) -> np.ndarray:
    """Day indices of a run of `n_days` CONSECUTIVE complete trading days, chosen at random."""
    full = np.nonzero((last - first) >= BARS_PER_DAY)[0]
    if len(full) < n_days:
        raise SystemExit(f"only {len(full)} complete days in the cache, need {n_days}")
    starts = [j for j in range(len(full) - n_days + 1)
              if np.array_equal(full[j:j + n_days], np.arange(full[j], full[j] + n_days))]
    if not starts:
        raise SystemExit("no run of consecutive complete trading days - the cache has gaps")
    j = int(starts[int(rng.integers(len(starts)))])
    return full[j:j + n_days]


def level_rows(bars, sel, first, last, x0):
    """One row per drawn level: price, its live x-span, and how often the week traded through it."""
    lvl = MS.prior_day_levels(bars)
    x_end = int(last[sel[-1]])
    H, L, C = (bars[c].to_numpy() for c in ("high", "low", "close"))
    rows = []
    for d in sel:
        a, b = int(first[d]), int(last[d])
        s, e = a - x0, b - x0
        for kind, price, above in (("prev-day high", lvl["prev_high"].to_numpy()[a], True),
                                   ("prev-day low", lvl["prev_low"].to_numpy()[a], False)):
            if not np.isfinite(price):
                continue
            cross = (H[a:b] >= price) if above else (L[a:b] <= price)
            t = int(np.argmax(cross)) if cross.any() else -1
            rows.append({"label": f"{kind} ({pd.Timestamp(bars.index[a]).strftime('%a')})",
                         "price": float(price), "x0": s, "x1": e, "above": above,
                         "touches": int(cross.sum()),
                         "first_touch": str(bars.index[a + t].strftime("%a %H:%M")) if t >= 0 else "-",
                         "closed_beyond": bool((C[b - 1] > price) if above else (C[b - 1] < price)),
                         "group": "day"})
    wlo, whi = float(L[x0:x_end].min()), float(H[x0:x_end].max())
    for kind, price, above in (("week high", whi, True), ("week low", wlo, False)):
        rows.append({"label": kind, "price": price, "x0": 0, "x1": x_end - x0, "above": above,
                     "touches": int((H[x0:x_end] >= price).sum() if above
                                    else (L[x0:x_end] <= price).sum()),
                     "first_touch": str(bars.index[x0 + (int(np.argmax(H[x0:x_end] >= price)) if above
                                                         else int(np.argmax(L[x0:x_end] <= price)))]
                                        .strftime("%a %H:%M")),
                     "closed_beyond": False, "group": "week"})
    for step in ROUND_STEPS:
        for p in np.arange(np.ceil(wlo / step) * step, whi, step):
            if step == 50.0 and p % 100 == 0:
                continue                      # already drawn as a $100 line
            hit = H[x0:x_end] >= p
            rows.append({"label": f"${p:g} grid", "price": float(p), "x0": 0, "x1": x_end - x0,
                         "above": True, "touches": int(hit.sum()),
                         "first_touch": str(bars.index[x0 + int(np.argmax(hit))]
                                            .strftime("%a %H:%M")) if hit.any() else "-",
                         "closed_beyond": bool(C[x_end - 1] > p), "group": f"round{int(step):d}"})
    return pd.DataFrame(rows), wlo, whi


def price_mass(lo: float, hi: float, H, L, C, nbins: int = PRICE_BINS):
    """Time-at-price weights over [lo, hi]: each bar spends its one unit of time spread across the
    price bins it crossed, in proportion to how much of its high-low range fell in each bin (the
    usual OHLC assumption that price moves linearly inside a bar). Bar-count weighting would treat a
    25 USD spike and a 1 USD tick as one bar each; this treats them as 25 and 1 of market time.

    The feed carries no volume (all zeros in bars.parquet), so time is the only mass available -
    which is also what "centre of mass" means for a balance: the price the tape kept returning to.
    """
    edges = np.linspace(lo, hi, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = np.zeros(nbins)
    span = H - L
    full = span > 1e-9
    for i in range(nbins):
        ov = np.clip(np.minimum(H[full], edges[i + 1]) - np.maximum(L[full], edges[i]), 0.0, None)
        w[i] += float((ov / span[full]).sum())
    flat = ~full                                    # doji bars: all their time sits at the close
    if flat.any():
        for p in np.unique(C[flat]):
            w[max(min(int(np.searchsorted(edges, p) - 1), nbins - 1), 0)] += int((C[flat] == p).sum())
    return centers, w


def edge_tests(H, L, hi: float, lo: float, tol: float) -> tuple[int, int]:
    """How many separate times each edge of a box was tested, as episodes not bars: a run of bars
    sitting at the level is one visit, and the count of visits is what makes an edge a level.

    The tolerance is a fraction of the box width, so a wick that grazes 90% of the range counts.
    """
    def runs(touch: np.ndarray) -> int:
        t = np.asarray(touch, dtype=bool)
        return int((t & ~np.r_[False, t[:-1]]).sum())
    return runs(H >= hi - tol), runs(L <= lo + tol)


def sideways_spans(bars, x0, x_end, band_frac: float = SIDEWAYS_BAND_FRAC,
                   min_bars: int = SIDEWAYS_MIN_BARS,
                   max_er: float = SIDEWAYS_MAX_ER) -> tuple[pd.DataFrame, float]:
    """Boxes in [x0, x_end) where price genuinely went sideways: >= min_bars bars that never left a
    band of `band_frac` x the week's median day range, cut at trading-day boundaries, and whose net
    drift stayed under `max_er` of the path actually walked (Kaufman's efficiency ratio).

    Both halves matter. Containment alone would call a 5h diagonal crawl sideways; efficiency alone
    would call a 200 USD round trip sideways. And the band is relative, not a dollar figure, because
    25 USD is a box when a day ranges 70 and a trend when a day ranges 200 - the same reason
    `MS.swing_zones` keys its width to ATR.

    Not `MS.swing_zones` itself: its consolidation boxes exist only once price has DEPARTED them, so
    a mid-session sideways that never broke out is invisible there, which is the case being missed.
    """
    H, L, C = (bars[c].to_numpy(float) for c in ("high", "low", "close"))
    td = bars["trading_day"].to_numpy()
    w = bars.iloc[x0:x_end]
    day_rng = w.groupby("trading_day").agg(h=("high", "max"), l=("low", "min"))
    band = band_frac * float((day_rng["h"] - day_rng["l"]).median())
    step = np.abs(np.diff(C[x0:x_end], prepend=C[x0]))
    rows, p = [], x0
    while p < x_end:
        hi, lo, q = H[p], L[p], p
        while q + 1 < x_end and td[q + 1] == td[p]:
            nhi, nlo = max(hi, H[q + 1]), min(lo, L[q + 1])
            if nhi - nlo > band:
                break
            hi, lo, q = nhi, nlo, q + 1
        if q - p + 1 >= min_bars:
            path = float(step[p + 1 - x0:q + 1 - x0].sum())
            er = abs(C[q] - C[p]) / path if path > 0 else 1.0
            if er <= max_er:
                # centre of mass of the box: the price the tape actually kept returning to, not the
                # midpoint of whatever it happened to wick into once.
                centers, w = price_mass(lo, hi, H[p:q + 1], L[p:q + 1], C[p:q + 1])
                com = float((centers * w).sum() / w.sum())
                poc = float(centers[int(np.argmax(w))])
                sgn = (C[p:q + 1] - com)
                recross = int((sgn[:-1] * sgn[1:] < 0).sum())   # strict crossings of the COM
                tol = EDGE_TOL_FRAC * (hi - lo)
                top, bot = edge_tests(H[p:q + 1], L[p:q + 1], hi, lo, tol)
                rows.append({"start": str(bars.index[p].strftime("%a %H:%M")),
                             "end": str(bars.index[q].strftime("%a %H:%M")),
                             "hours": round((q - p + 1) * 5 / 60, 1),
                             "lo": round(lo, 1), "hi": round(hi, 1),
                             "width_usd": round(hi - lo, 1),
                             "com": round(com, 1), "poc": round(poc, 1),
                             "mid": round(0.5 * (lo + hi), 1),
                             "com_vs_poc": round(abs(com - poc) / (hi - lo), 3),
                             "top_tests": top, "bot_tests": bot,
                             # how much of each edge is wick rather than a shelf closes held onto
                             "top_wick_usd": round(float(H[p:q + 1].max() - C[p:q + 1].max()), 1),
                             "bot_wick_usd": round(float(C[p:q + 1].min() - L[p:q + 1].min()), 1),
                             "recross": recross,
                             "drift_usd": round(C[q] - C[p], 1),
                             "efficiency": round(er, 3),
                             "after_2h_usd": round(after_move(bars, q, x_end), 1),
                             "x0": p - x0, "x1": q + 1 - x0})
                p = q + 1
                continue
        p += 1                        # too short, or drifting: step one bar and try again
    return pd.DataFrame(rows), band


def after_move(bars, q: int, x_end: int, horizon: int = 24) -> float:
    """Where price went in the `horizon` bars after the box ended (0 if the week runs out)."""
    c = bars["close"].to_numpy(float)
    j = min(q + horizon, x_end - 1)
    return float(c[j] - c[q]) if j > q else 0.0


def plot(bars, x0, x_end, levels, flat, wlo, whi, seed, out):
    x0, x1 = x0, x_end
    seen: set[str] = set()

    def lab(group: str, text: str) -> str | None:
        """Legend text once per group, so 12 grid lines do not make 12 legend entries."""
        if group in seen:
            return None
        seen.add(group)
        return text

    d = bars.iloc[x0:x1]
    x = np.arange(x1 - x0)
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.fill_between(x, d["low"].to_numpy(), d["high"].to_numpy(), color="#94a3b8", alpha=0.30,
                    lw=0, label="M5 high-low")
    ax.plot(x, d["close"].to_numpy(), color="#0f172a", lw=0.8, label="close")

    sw = MS.swings(bars, k=PIVOT_K)
    for mark, price_col, style in (("swing_high_mark", "high", "^"), ("swing_low_mark", "low", "v")):
        m = (sw[mark] == 1).to_numpy()[x0:x1]
        ax.plot(x[m], d[price_col].to_numpy()[m], style, ms=3.2, color="#7c3aed", alpha=0.45,
                mec="none", label=None if mark == "swing_low_mark" else "confirmed pivots (k=3)")

    for r in levels.itertuples():
        if r.group == "day":
            ax.hlines(r.price, r.x0, r.x1, color="#b3261e" if r.above else "#047857", lw=1.7,
                      zorder=4, label=lab("day" + ("res" if r.above else "sup"),
                                          "prior-day high (resistance)" if r.above
                                          else "prior-day low (support)"))
            ax.annotate(f"{r.price:.1f}", (r.x1 - 2, r.price), fontsize=7,
                        color="#b3261e" if r.above else "#047857", va="bottom" if r.above else "top",
                        ha="right", zorder=5)
        elif r.group == "week":
            ax.hlines(r.price, r.x0, r.x1, color="#d97706", lw=1.4, ls="--", zorder=3,
                      label=lab("week", "week high / low"))
        elif r.group == "round100":
            ax.hlines(r.price, r.x0, r.x1, color="#334155", lw=0.9, alpha=0.65, zorder=2,
                      label=lab("round100", "$100 round grid"))
        else:
            ax.hlines(r.price, r.x0, r.x1, color="#334155", lw=0.6, ls=":", alpha=0.5, zorder=2,
                      label=lab("round50", "$50 round grid"))

    # sideways stretches: only the EDGES are drawn - a filled box over the candles is an overlay,
    # and it hides the very price action that made the range (sell the top, buy the bottom, or wait
    # for the break). The centre of mass stays as faint context, not a level.
    for r in flat.itertuples():
        ax.hlines([r.hi, r.lo], r.x0, r.x1, color="#4338ca", lw=1.5, zorder=5,
                  label=lab("edge", f"sideways range edges (contained >="
                                    f"{SIDEWAYS_MIN_BARS * 5 // 60}h, efficiency <="
                                    f"{SIDEWAYS_MAX_ER:g}, tested within {EDGE_TOL_FRAC:g} x width)"))
        ax.hlines(r.com, r.x0, r.x1, color="#818cf8", lw=0.8, ls=":", zorder=4,
                  label=lab("com", "centre of mass (context only)"))
        if r.hours >= 6.0:              # quote edges only on the boxes long enough to mean them
            txt = f"{r.hours:.1f}h  top {r.hi:.1f} x{r.top_tests}  bot {r.lo:.1f} x{r.bot_tests}"
        else:
            txt = None
        if txt:                     # one label per box, or neighbouring boxes collide
            ax.annotate(txt, ((r.x0 + r.x1) / 2, r.hi), fontsize=7, color="#3730a3",
                        ha="center", va="bottom", zorder=6)

    # day boundaries + labels
    tick_x, tick_s = [], []
    day_arr = d["trading_day"].to_numpy()
    bnd = np.nonzero(day_arr[1:] != day_arr[:-1])[0] + 1
    for b in bnd:
        ax.axvline(b - 0.5, color="#cbd5e1", lw=0.8, zorder=1)
    for b in np.concatenate(([0], bnd)):
        tick_x.append(b + 2)
        tick_s.append(pd.Timestamp(d.index[b]).strftime("%a %d %b"))
    ax.set_xticks(tick_x)
    ax.set_xticklabels(tick_s, fontsize=8)
    ax.set_xlim(-4, x1 - x0 + 4)
    pad = 0.06 * (whi - wlo)
    ax.set_ylim(wlo - pad, whi + pad)
    ax.set_ylabel("XAUUSD (USD/oz)")
    ax.grid(axis="y", color="#e2e8f0", lw=0.6)
    ax.set_title(f"XAUUSD M5 - one random trading week "
                 f"({pd.Timestamp(bars.index[x0]).date()} -> {pd.Timestamp(bars.index[x1 - 1]).date()}, "
                 f"{x1 - x0} bars)  [seed {seed}]", fontsize=11)
    ax.legend(fontsize=8, loc="upper left", ncols=2, framealpha=0.9)
    fig.text(0.01, 0.005, "levels: sideways range edges (solid indigo, the actionable part), "
             "prior-day extremes (green/red, live one day), $50/$100 round grid (grey), week range "
             "(amber dashed), centre of mass (dotted, context). Locations, not signals - see "
             "scripts/sr_spotcheck.py.", fontsize=7, color="#475569")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--seed", type=int, default=None, help="RNG seed (default: draw one and print it)")
    ap.add_argument("--days", type=int, default=5, help="consecutive trading days per week")
    ap.add_argument("--out", default=str(Path(config.CACHE_DIR) / "week_levels.png"))
    args = ap.parse_args(argv)

    seed = int(np.random.default_rng().integers(0, 10**6)) if args.seed is None else args.seed
    rng = np.random.default_rng(seed)
    bars = load_bars()
    days, first, last = day_bounds(bars)
    sel = pick_week(days, first, last, rng, args.days)
    x0, x_end = int(first[sel[0]]), int(last[sel[-1]])
    levels, wlo, whi = level_rows(bars, sel, first, last, x0)
    flat, band = sideways_spans(bars, x0, x_end)

    print(f"seed {seed}  week {pd.Timestamp(bars.index[x0]).date()} -> "
          f"{pd.Timestamp(bars.index[x_end - 1]).date()}  ({x_end - x0} M5 bars, "
          f"range {wlo:.2f}-{whi:.2f})")
    if len(flat):
        print(f"\nsideways boxes ({len(flat)}): stayed inside {band:.1f} USD "
              f"({SIDEWAYS_BAND_FRAC} x the week's median day range) for "
              f">={SIDEWAYS_MIN_BARS * 5 // 60}h with efficiency <= {SIDEWAYS_MAX_ER}")
        print("edges are the level (top_tests/bot_tests = separate visits within 0.1 x width); "
              "*_wick_usd = how far the extreme sits above the best close, i.e. an edge only a wick "
              "reached; com = time-at-price centre of mass, context only")
        with pd.option_context("display.width", 170):
            print(flat[["start", "end", "hours", "lo", "hi", "top_tests", "bot_tests",
                        "top_wick_usd", "bot_wick_usd", "width_usd", "com", "recross",
                        "efficiency", "after_2h_usd"]].to_string(index=False))
    else:
        print("\nsideways boxes: none - nothing stayed contained and directionless for 3h")
    cols = ["label", "price", "touches", "first_touch", "closed_beyond"]
    with pd.option_context("display.width", 120, "display.max_rows", 200):
        print(levels.sort_values(["group", "x0", "price"], ascending=[True, True, False])[cols]
              .to_string(index=False, formatters={"price": lambda v: f"{v:.2f}"}))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(bars, x0, x_end, levels, flat, wlo, whi, seed, out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
