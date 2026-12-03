"""Asia poke of prior-day H/L + London sweep of both Asia extremes (XAUUSD M5).

Exploratory frequency/conditioning study, two parts:

Part 1  Did the Asia session (00:00-08:00 London) poke the *prior* trading day's
        high or low intrabar? Conditioned on how close the Asia open sat to the
        poked level (the "open near prior-day high -> poke the high" idea).
        poke   = intrabar high > prev_high (strict); reported alongside the
                 stricter close-through variant for definition sensitivity.
Part 2  Did the London session (08:00-15:00 London, i.e. london_am + london_pm +
        the LBMA windows) sweep BOTH the Asia-session high and low in the same
        day?  sweep = London intrabar high > Asia high AND London low < Asia low.

Also reports crude directional EVs (poke-fade to day close; sweep reversal to
day close, both 2x cost, next-bar-open entry) purely as magnitudes - neither is
gated behind the repo's full validation battery, so treat them as descriptive.

Mirrors scripts/asia_breakout_fade_study.py for loading / prev-day levels.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import config  # noqa: E402
from alpharesearch import data as D  # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402
from scripts.asia_breakout_fade_study import add_prev_day_levels, load_frames  # noqa: E402

LONDON_TOD = (8 * 60, 15 * 60)          # [08:00, 15:00) London wall clock


def build_day_table(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day: Asia/London session aggregates + prior-day levels.

    bars.parquet's tod_min is HKT, not the London clock the session windows use
    (and London sits 1 h off across BST), so London minutes go through the same
    IANA conversion as add_sessions. Asia = the bars labelled 'asia' (the
    priority-assigned residual bucket ~ 00:00-08:00 London); London = the
    08:00-15:00 London window, which spans london_am + the LBMA fix windows +
    london_pm (NY starts 15:15 London, so no NY bleed)."""
    b = bars
    atr = M.atr(b, 14)
    lmin = D._wallclock_minutes(b.index, "Europe/London")
    d = pd.DataFrame({
        "day":    b["trading_day"].to_numpy(),
        "sess":   b["session"].astype(str).to_numpy(),
        "lmin":   lmin,
        "bfe":    b["bar_from_end"].to_numpy(),
        "o":      b["open"].to_numpy(float),
        "h":      b["high"].to_numpy(float),
        "l":      b["low"].to_numpy(float),
        "c":      b["close"].to_numpy(float),
        "atr":    atr.to_numpy(float),
        "ph":     b["prev_high"].to_numpy(float),
        "pl":     b["prev_low"].to_numpy(float),
    })
    asia = (d["sess"] == "asia").to_numpy()
    lon = (d["lmin"] >= LONDON_TOD[0]) & (d["lmin"] < LONDON_TOD[1])
    d["is_asia"], d["is_london"] = asia, lon

    g = d.groupby("day", sort=True)

    def _sel(col, fn):
        """Apply fn to the selected column per day; NaN when the day has no such bars
        (session labels are priority-assigned, so a day can occasionally miss a bucket)."""
        src = {"first_o": "o", "last_c": "c", "max_h": "h", "min_l": "l",
               "max_c": "c", "min_c": "c"}[fn]
        def f(x):
            v = x.loc[x[col], src]
            if v.empty:
                return np.nan
            if fn == "first_o":
                return v.iloc[0]
            if fn == "last_c":
                return v.iloc[-1]
            return v.max() if fn in ("max_h", "max_c") else v.min()
        return g.apply(f, include_groups=False)

    out = pd.DataFrame({
        "asia_open":   _sel("is_asia", "first_o"),
        "asia_high":   _sel("is_asia", "max_h"),
        "asia_low":    _sel("is_asia", "min_l"),
        "asia_close":  _sel("is_asia", "last_c"),
        "asia_cmax":   _sel("is_asia", "max_c"),
        "asia_cmin":   _sel("is_asia", "min_c"),
        "lon_high":    _sel("is_london", "max_h"),
        "lon_low":     _sel("is_london", "min_l"),
        "day_close":   g.apply(
            lambda x: x.loc[x["bfe"] == 0, "c"].iloc[0] if (x["bfe"] == 0).any() else np.nan,
            include_groups=False),
        "prev_high":   g["ph"].first(),
        "prev_low":    g["pl"].first(),
        "atr_day":     g["atr"].median(),
        "n_asia":      g["is_asia"].sum(),
        "n_london":    g["is_london"].sum(),
    })
    return out.dropna(subset=["asia_open", "lon_high", "prev_high", "day_close"])


def poke_stats(t: pd.DataFrame) -> pd.DataFrame:
    """Per-day poke flags vs the prior day's levels + open proximity to them."""
    up = t["asia_high"] > t["prev_high"]                    # strict intrabar touch
    dn = t["asia_low"] < t["prev_low"]
    r = pd.DataFrame(index=t.index)
    r["poke_up"] = up
    r["poke_dn"] = dn
    r["close_above"] = t["asia_close"] > t["prev_high"]     # stricter: held the close through
    r["close_below"] = t["asia_close"] < t["prev_low"]
    # ANY Asia bar (not just the last) finishing its close beyond the level
    r["anyclose_above"] = t["asia_cmax"] > t["prev_high"]
    r["anyclose_below"] = t["asia_cmin"] < t["prev_low"]
    r["anyclose_either"] = r["anyclose_above"] | r["anyclose_below"]
    a = t["atr_day"]
    r["poke_up_size_atr"] = np.where(up, (t["asia_high"] - t["prev_high"]) / a, np.nan)
    r["poke_dn_size_atr"] = np.where(dn, (t["prev_low"] - t["asia_low"]) / a, np.nan)
    # how far the Asia open sat from each level (ATR and USD; 0 = open exactly on it)
    r["open_dist_ph_atr"] = (t["prev_high"] - t["asia_open"]).abs() / a
    r["open_dist_pl_atr"] = (t["asia_open"] - t["prev_low"]).abs() / a
    r["open_dist_ph_usd"] = (t["prev_high"] - t["asia_open"]).abs()
    r["open_dist_pl_usd"] = (t["asia_open"] - t["prev_low"]).abs()
    # after the session max pokes the level, how far back does asia_close retracement go
    r["retrace_up_atr"] = np.where(up, (t["asia_high"] - t["asia_close"]) / a, np.nan)
    r["retrace_dn_atr"] = np.where(dn, (t["asia_close"] - t["asia_low"]) / a, np.nan)
    return r


def sweep_stats(t: pd.DataFrame) -> pd.DataFrame:
    """Did London take out both Asia extremes (any order)? Plus one-sided variants."""
    hi = t["lon_high"] > t["asia_high"]
    lo = t["lon_low"] < t["asia_low"]
    r = pd.DataFrame(index=t.index)
    r["sweep_hi"] = hi
    r["sweep_lo"] = lo
    r["sweep_both"] = hi & lo
    r["sweep_none"] = ~hi & ~lo
    a = t["atr_day"]
    r["asia_range_atr"] = (t["asia_high"] - t["asia_low"]) / a
    r["lon_range_atr"] = (t["lon_high"] - t["lon_low"]) / a
    return r


def crude_ev(bars: pd.DataFrame, t: pd.DataFrame, p: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """Descriptive net $/oz magnitudes for the two toy rules (NOT validated signals).

    Rule A (poke-fade): first Asia bar whose high>prev_high (or low<prev_low);
    enter opposite side at next bar open; exit at day close. Rule B (sweep fade):
    London swept both Asia extremes; enter opposite of the LAST London side
    (proxied by where the London close sits between the Asia extremes); exit day
    close. Costs = config.COST_ROUNDTURN per ounce both ways.
    """
    b = bars
    day = b["trading_day"].to_numpy()
    h, l, o, c = (b[k].to_numpy(float) for k in ("high", "low", "open", "close"))
    ph, pl = b["prev_high"].to_numpy(float), b["prev_low"].to_numpy(float)
    sess = b["session"].astype(str).to_numpy()
    lmin = D._wallclock_minutes(b.index, "Europe/London")
    asia = sess == "asia"
    lon = (lmin >= LONDON_TOD[0]) & (lmin < LONDON_TOD[1])
    last_lon = pd.Series(lon).groupby(pd.Series(day)).transform("max") & lon
    last_lon = np.asarray(last_lon)
    eod = b["bar_from_end"].to_numpy() == 0
    cost = config.COST_ROUNDTURN

    rows = {}
    days = list(t.index)
    res_a, res_b = [], []
    for dcode in days:
        dm = day == dcode
        # --- Rule A: first asia poke bar, fade next open -> day close
        ia = np.flatnonzero(dm & asia)
        side_a = np.nan
        for i in ia:
            if h[i] > ph[i]:
                side_a = -1.0
                break
            if l[i] < pl[i]:
                side_a = +1.0
                break
        if np.isfinite(side_a):
            k = np.flatnonzero(dm & eod)[0]
            j = i + 1
            if j < len(b) and day[j] == dcode:
                res_a.append(side_a * (c[k] - o[j]))          # $/oz, pre-cost
        # --- Rule B: london swept both asia levels; fade last-sweep direction
        il = np.flatnonzero(dm & lon)
        if len(il) == 0 or dcode not in s.index or not s.at[dcode, "sweep_both"]:
            continue
        ah, al_ = t.at[dcode, "asia_high"], t.at[dcode, "asia_low"]
        kL = il[-1]
        side_b = -1.0 if c[kL] > 0.5 * (ah + al_) else +1.0   # closed upper half -> fade short
        k = np.flatnonzero(dm & eod)[0]
        j = kL + 1
        if j < len(b) and day[j] == dcode:
            res_b.append(side_b * (c[k] - o[j]))
    return pd.DataFrame({
        "poke_fade":   {"n_days": len(res_a),
                        "mean_gross_usd_oz": np.mean(res_a) - cost if res_a else np.nan,
                        "win_rate": float(np.mean(np.asarray(res_a) > cost)) if res_a else np.nan},
        "sweep_fade":  {"n_days": len(res_b),
                        "mean_gross_usd_oz": np.mean(res_b) - cost if res_b else np.nan,
                        "win_rate": float(np.mean(np.asarray(res_b) > cost)) if res_b else np.nan},
    }).T


def asia_open_bar_probs(bars: pd.DataFrame) -> pd.DataFrame:
    """The ASIA OPENING BAR only (first bar of each trading day, bar_of_day==0 ~ 00:00
    London): across days, P that single bar CLOSES beyond prev_high/prev_low vs P its
    HIGH/LOW REACHES beyond. One event per day -> independent across days."""
    b = bars
    ob = b[b["bar_of_day"] == 0]
    o, h, l, c = (ob[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ph, pl = ob["prev_high"].to_numpy(float), ob["prev_low"].to_numpy(float)
    live = np.isfinite(ph) & np.isfinite(pl) & np.isfinite(o)
    o, h, l, c, ph, pl = (x[live] for x in (o, h, l, c, ph, pl))
    d = len(o)
    return pd.DataFrame({
        "n_days": [d],
        "p_close_above_prev_high": [float((c > ph).mean())],
        "p_close_below_prev_low": [float((c < pl).mean())],
        "p_high_reach_prev_high": [float((h > ph).mean())],
        "p_low_reach_prev_low": [float((l < pl).mean())],
        "p_close_beyond_any": [float(((c > ph) | (c < pl)).mean())],
        "p_reach_beyond_any": [float(((h > ph) | (l < pl)).mean())],
    }).set_index("n_days")


def bar_level_probs(bars: pd.DataFrame) -> pd.DataFrame:
    """PER-BAR (M5) probabilities, not per-day: over every bar that has a prior-day
    level, the share whose CLOSE finishes beyond the level vs whose HIGH/LOW merely
    REACHES (wicks) beyond it. Reported overall and by session bucket."""
    b = bars
    o = b["open"].to_numpy(float)
    h, l, c = b["high"].to_numpy(float), b["low"].to_numpy(float), b["close"].to_numpy(float)
    ph, pl = b["prev_high"].to_numpy(float), b["prev_low"].to_numpy(float)
    live = np.isfinite(ph) & np.isfinite(pl) & np.isfinite(c)
    sess = b["session"].astype(str).to_numpy()
    close_above = c > ph
    close_below = c < pl
    high_reach = h > ph
    low_reach = l < pl

    def row(mask, name):
        m = mask & live
        d = m.sum()
        if d == 0:
            return {"scope": name, "n_bars": 0}
        return {
            "scope": name, "n_bars": int(d),
            "p_close_above": float(close_above[m].mean()),
            "p_close_below": float(close_below[m].mean()),
            "p_high_reach": float(high_reach[m].mean()),
            "p_low_reach": float(low_reach[m].mean()),
            "p_close_beyond_any": float((close_above | close_below)[m].mean()),
            "p_reach_beyond_any": float((high_reach | low_reach)[m].mean()),
        }

    rows = [row(np.ones(len(b), dtype=bool), "ALL")]
    for sname in config.SESSION_ORDER:
        rows.append(row(sess == sname, sname))
    out = pd.DataFrame(rows).set_index("scope")
    return out


def main() -> int:
    pd.set_option("display.width", 140)
    bars = add_prev_day_levels(load_frames())
    t = build_day_table(bars)
    t["year"] = [pd.Timestamp(d).year for d in t.index]
    p = poke_stats(t)
    s = sweep_stats(t)
    p["year"] = s["year"] = t["year"]
    n = len(t)
    print(f"days={n}  (trading days with complete asia+london windows and prev-day levels)")

    print("\n== Part 1: Asia pokes prior-day levels (intrabar, strict) ==")
    print(pd.DataFrame({
        "days": [n, n, n],
        "rate": [p["poke_up"].mean(), p["poke_dn"].mean(), (p["poke_up"] | p["poke_dn"]).mean()],
    }, index=["poke prev HIGH", "poke prev LOW", "poke either"]).round(3).to_string())
    print(f"  ANY bar closes beyond either level: {p['anyclose_either'].mean():.3f}")
    print("\n== PER-M5-BAR probabilities vs prior-day level (all bars, not per-day) ==")
    blp = bar_level_probs(bars)
    print(blp.round(4).to_string())
    print("  close_* = bar CLOSE beyond prev_high/prev_low;  reach_* = bar HIGH/LOW wick beyond it.")
    print("\n== ASIA OPENING BAR ONLY (first bar of each trading day, one event/day) ==")
    aob = asia_open_bar_probs(bars)
    print(aob.T.round(4).to_string())
    print("\nmean poke size (per-bar ATR):  up={:.2f}  dn={:.2f}  | median ATR14=${:.2f}".format(
        p["poke_up_size_atr"].mean(), p["poke_dn_size_atr"].mean(), t["atr_day"].median()))
    print("median |open - level| (USD):  prev_high=${:.1f}  prev_low=${:.1f}  | median prev-day range=${:.1f}".format(
        p["open_dist_ph_usd"].median(), p["open_dist_pl_usd"].median(),
        (t["prev_high"] - t["prev_low"]).median()))

    print("\n-- 'open close to the level -> it gets poked' conditioning --")
    for lev, dist, poke, close_hold in [("prev_high", "open_dist_ph_atr", "poke_up", "close_above"),
                                        ("prev_low", "open_dist_pl_atr", "poke_dn", "close_below")]:
        buckets = pd.cut(p[dist], [-np.inf, 0.25, 0.5, 1.0, 2.0, np.inf],
                         labels=["<=0.25", "0.25-0.5", "0.5-1", "1-2", ">2"])
        tab = pd.DataFrame({"open_dist_atr_bucket": buckets,
                            "poked": p[poke].astype(float),
                            "close_held": p[close_hold].astype(float)}) \
            .groupby("open_dist_atr_bucket", observed=True).agg(
                n=("poked", "size"), poke_rate=("poked", "mean"),
                close_hold_rate=("close_held", "mean"))
        print(f"\nAsia open vs {lev}:")
        print(tab.round(3).to_string())

    # ---- open position expressed as % of the prior day's range ----
    # 0% = Asia open sits exactly on prev_high, 100% = on prev_low; the nearer
    # to 0 the closer the open is to the prior-day high ("poke the high" idea).
    rng = (t["prev_high"] - t["prev_low"])
    pos_ph = (t["prev_high"] - t["asia_open"]) / rng * 100.0
    pb = pd.cut(pos_ph, [-np.inf, 0, 40, 60, 100, np.inf],
                labels=["<0 (open above high)", "0-40", "40-60", "60-100", ">100 (open below low)"])
    tab_ph = pd.DataFrame({"bucket": pb, "poked": p["poke_up"].astype(float),
                           "close_held": p["close_above"].astype(float)}) \
        .groupby("bucket", observed=True).agg(
            n=("poked", "size"), poke_up_rate=("poked", "mean"),
            close_hold_rate=("close_held", "mean"))
    print("\nAsia open position in prev-day range vs prev_high poke (% below prev_high / range):")
    print(tab_ph.reindex(["<0 (open above high)", "0-40", "40-60", "60-100",
                          ">100 (open below low)"]).round(3).to_string())

    pos_pl = (t["asia_open"] - t["prev_low"]) / rng * 100.0   # 0% = on prev_low (mirror)
    pb2 = pd.cut(pos_pl, [-np.inf, 0, 40, 60, 100, np.inf],
                 labels=["<0 (open below low)", "0-40", "40-60", "60-100", ">100 (open above high)"])
    tab_pl = pd.DataFrame({"bucket": pb2, "poked": p["poke_dn"].astype(float),
                           "close_held": p["close_below"].astype(float)}) \
        .groupby("bucket", observed=True).agg(
            n=("poked", "size"), poke_dn_rate=("poked", "mean"),
            close_hold_rate=("close_held", "mean"))
    print("\n[mirror] Asia open position vs prev_low poke (% above prev_low / range):")
    print(tab_pl.reindex(["<0 (open below low)", "0-40", "40-60", "60-100",
                          ">100 (open above high)"]).round(3).to_string())

    print("\n-- after a poke, does Asia hold it or fall back? (per-bar ATR) --")
    print(pd.DataFrame({
        "n": [int(p['poke_up'].sum()), int(p['poke_dn'].sum())],
        "poke_depth_mean": [p.loc[p['poke_up'], 'poke_up_size_atr'].mean(),
                            p.loc[p['poke_dn'], 'poke_dn_size_atr'].mean()],
        "asia_close_retrace": [p.loc[p['poke_up'], 'retrace_up_atr'].mean(),
                               p.loc[p['poke_dn'], 'retrace_dn_atr'].mean()],
        "fully_fell_back(=close inside)": [
            (p.loc[p['poke_up'], 'retrace_up_atr'] > p.loc[p['poke_up'], 'poke_up_size_atr']).mean(),
            (p.loc[p['poke_dn'], 'retrace_dn_atr'] > p.loc[p['poke_dn'], 'poke_dn_size_atr']).mean()],
    }, index=["up-poke", "dn-poke"]).round(3).to_string())

    print("\n== Part 2: London sweeps BOTH Asia-session extremes, same day ==")
    print(pd.DataFrame({
        "days": [n] * 4,
        "rate": [s["sweep_both"].mean(), (s["sweep_hi"] & ~s["sweep_lo"]).mean(),
                 (~s["sweep_hi"] & s["sweep_lo"]).mean(), s["sweep_none"].mean()],
    }, index=["BOTH sides swept", "hi only", "lo only", "neither (London inside Asia)"]).round(3).to_string())
    print("\nmedian range (ATR): asia={:.2f}  london={:.2f}".format(
        s["asia_range_atr"].median(), s["lon_range_atr"].median()))
    print("\nper-year sweep_both rate:")
    print(s.groupby("year")["sweep_both"].agg(["size", "mean"]).round(3)
          .rename(columns={"size": "days", "mean": "sweep_both_rate"}).to_string())

    print("\n-- does it matter whether Asia had already poked prior-day levels? --")
    both = p["poke_up"] | p["poke_dn"]
    print(pd.DataFrame({
        "sweep_both_rate": [s.loc[both, "sweep_both"].mean(), s.loc[~both, "sweep_both"].mean()],
        "days": [int(both.sum()), int((~both).sum())],
    }, index=["asia poked prior H/L", "asia stayed inside"]).round(3).to_string())

    print("\n== crude descriptive EVs (2x cost, next-open entry, EOD exit; NOT validated) ==")
    print(crude_ev(bars, t, p, s).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
