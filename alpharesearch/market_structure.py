"""Market structure and price-action mechanics.

Everything here is *causal* except the functions in the final `structure_summary`
group, which are event studies that legitimately use future bars to measure an
edge. That distinction is enforced by naming: anything a model may consume ends up
in a column whose availability is guaranteed at that bar (pivot prices are exposed
only after the k-bar confirmation lag), while anything that measures an outcome is
clearly an event-study table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- volatility
def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"],
                      (df["high"] - pc).abs(),
                      (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder ATR. Uses ewm(alpha=1/n) which is the Wilder recursion exactly."""
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()


def wilder_smooth(s: pd.Series, n: int) -> pd.Series:
    """Wilder's recursion, i.e. an EWM with alpha = 1/n. min_periods=n so the first
    n-1 values are NaN rather than a partially-warmed average."""
    return s.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder ADX with the +DI / -DI pair.

    LIVES HERE, NOT IN features: regime.py needs an ADX gate and importing the feature
    builder for it would drag the whole ~95-column pipeline along. Everything ADX-adjacent
    stays next to true_range/atr, and features.py re-exports it.
    """
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr_ = wilder_smooth(true_range(df), n).replace(0.0, np.nan)
    pdi = 100 * wilder_smooth(plus_dm, n) / atr_
    mdi = 100 * wilder_smooth(minus_dm, n) / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pd.DataFrame({"adx": wilder_smooth(dx, n), "plus_di": pdi, "minus_di": mdi})


# ---------------------------------------------------------------- bar anatomy
def bar_anatomy(df: pd.DataFrame) -> pd.DataFrame:
    """Intra-bar decomposition. With volume identically zero this is the only
    microstructure information the feed carries."""
    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    body = (df["close"] - df["open"]).abs()
    out = pd.DataFrame(index=df.index)
    out["range"] = df["high"] - df["low"]
    out["clv"] = (df["close"] - df["low"]) / rng                       # 0..1, NaN on doji
    out["body_ratio"] = body / rng
    out["upper_wick_ratio"] = (df["high"] - df[["open", "close"]].max(axis=1)) / rng
    out["lower_wick_ratio"] = (df[["open", "close"]].min(axis=1) - df["low"]) / rng
    out["bar_direction"] = np.sign(df["close"] - df["open"])
    out["intra_bar_momentum"] = (df["close"] - df["open"]) / rng
    out["is_doji"] = (out["body_ratio"] < 0.15).astype(float)
    out["is_broadening"] = ((out["upper_wick_ratio"] > 0.35) &
                            (out["lower_wick_ratio"] > 0.35)).astype(float)
    out["range_z"] = ((out["range"] - out["range"].rolling(288).mean())
                      / out["range"].rolling(288).std())
    return out


# --------------------------------------------------------------------- swings
def _pivot_masks(df: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Local extrema over the (i-k .. i+k) window.

    The left side must be strictly lower and the right side lower-or-equal. That
    asymmetry is deliberate: on a flat plateau exactly one bar (the leftmost) is
    marked, instead of the whole plateau firing at once.
    """
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(h)
    is_h = np.zeros(n, dtype=bool)
    is_l = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return is_h, is_l
    c = slice(k, n - k)
    ch = np.ones(n - 2 * k, dtype=bool)
    cl = np.ones(n - 2 * k, dtype=bool)
    for off in range(1, k + 1):
        ch &= (h[k - off:n - k - off] < h[c]) & (h[k + off:n - k + off] <= h[c])
        cl &= (l[k - off:n - k - off] > l[c]) & (l[k + off:n - k + off] >= l[c])
    is_h[c] = ch
    is_l[c] = cl
    return is_h, is_l


def swings(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Pivot detection plus the *leak-free* as-of-t view of the last confirmed pivot.

    Columns:
      swing_high_mark / swing_low_mark  : 1 at the pivot bar itself (plotting only).
                                          NaN for the trailing k bars, which cannot
                                          yet be confirmed.
      last_swing_high / last_swing_low  : price of the most recent pivot that has
                                          finished confirming as of this bar, i.e.
                                          available at pivot_index + k. Safe to feed
                                          a model.
      bars_since_swing_high / _low      : age of that pivot in bars (>= k).
    """
    n = len(df)
    is_h, is_l = _pivot_masks(df, k)
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    idx_h, idx_l = np.nonzero(is_h)[0], np.nonzero(is_l)[0]

    out = pd.DataFrame(index=df.index)
    out["swing_high_mark"] = np.where(is_h, 1.0, 0.0)
    out["swing_low_mark"] = np.where(is_l, 1.0, 0.0)
    if n > k:
        # the last k bars are undetermined: a future bar could still disqualify them
        out.iloc[n - k:, out.columns.get_loc("swing_high_mark")] = np.nan
        out.iloc[n - k:, out.columns.get_loc("swing_low_mark")] = np.nan

    def asof(pidx: np.ndarray, prices: np.ndarray) -> tuple[pd.Series, pd.Series]:
        avail = pidx + k
        keep = avail < n
        avail, src = avail[keep], pidx[keep]
        slot_price = np.full(n, np.nan)
        slot_pivot = np.full(n, np.nan)
        slot_price[avail] = prices[src]
        slot_pivot[avail] = src
        price = pd.Series(slot_price, index=df.index).ffill()
        pivot = pd.Series(slot_pivot, index=df.index).ffill()
        age = pd.Series(np.arange(n, dtype=float), index=df.index) - pivot
        return price, age

    out["last_swing_high"], out["bars_since_swing_high"] = asof(idx_h, h)
    out["last_swing_low"], out["bars_since_swing_low"] = asof(idx_l, l)
    return out


def market_structure_sequence(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """HH/HL/LH/LL labelling, break-of-structure and change-of-character.

    Walks the confirmed pivot stream once, so every label at bar t depends only on
    pivots that had finished confirming by t.
    """
    n = len(df)
    sw = swings(df, k)
    is_h, is_l = _pivot_masks(df, k)
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    idx_h, idx_l = np.nonzero(is_h)[0], np.nonzero(is_l)[0]

    # events are keyed by the bar at which they *become knowable*
    ev_pos = np.concatenate([idx_h + k, idx_l + k])
    ev_kind = np.concatenate([np.ones(len(idx_h), dtype=np.int8),
                              np.zeros(len(idx_l), dtype=np.int8)])  # 1=high 0=low
    ev_price = np.concatenate([h[idx_h], l[idx_l]])
    ok = ev_pos < n
    ev_pos, ev_kind, ev_price = ev_pos[ok], ev_kind[ok], ev_price[ok]
    order = np.lexsort((ev_kind, ev_pos))
    ev_pos, ev_kind, ev_price = ev_pos[order], ev_kind[order], ev_price[order]

    trend = np.full(n, np.nan)
    hh = np.zeros(n, dtype=bool)
    ll = np.zeros(n, dtype=bool)
    last_h = prev_h = last_l = prev_l = np.nan
    state = np.nan
    for p, kind, price in zip(ev_pos, ev_kind, ev_price):
        if kind == 1:
            if not np.isnan(last_h):
                prev_h = last_h
            last_h = price
        else:
            if not np.isnan(last_l):
                prev_l = last_l
            last_l = price
        if np.isnan(prev_h) or np.isnan(prev_l):
            trend[p] = state
            continue
        up = last_h > prev_h and last_l > prev_l
        dn = last_h < prev_h and last_l < prev_l
        hh[p], ll[p] = up, dn
        if up or dn:
            state = 1.0 if up else -1.0
        trend[p] = state

    close = df["close"]
    lvl_h = sw["last_swing_high"]
    lvl_l = sw["last_swing_low"]
    prev_lvl_h, prev_lvl_l = lvl_h.shift(1), lvl_l.shift(1)

    out = pd.DataFrame(index=df.index)
    out["structure_trend"] = pd.Series(trend, index=df.index).ffill()
    out["pivot_hh"] = hh.astype(float)
    out["pivot_ll"] = ll.astype(float)
    # cross of the level that was standing coming into this bar
    out["bos_up"] = (((close > prev_lvl_h) & (close.shift(1) <= prev_lvl_h)
                      & prev_lvl_h.notna())).astype(float)
    out["bos_down"] = (((close < prev_lvl_l) & (close.shift(1) >= prev_lvl_l)
                        & prev_lvl_l.notna())).astype(float)
    tr = out["structure_trend"]
    # change of character = the structure trend itself flipping
    out["choch_up"] = ((tr > 0) & (tr.shift(1) < 0)).astype(float)
    out["choch_down"] = ((tr < 0) & (tr.shift(1) > 0)).astype(float)
    return out


# ----------------------------------------------------------------- S/R levels
def level_distances(df: pd.DataFrame, k: int = 3, atr_n: int = 14) -> pd.DataFrame:
    """Distance from close to the standing resistance / support.

    Resistance is the running maximum of confirmed swing highs, support the running
    minimum of confirmed swing lows. Full band-clustering per bar over 112k bars is
    O(n*w) and not worth it; the extreme of the confirmed pivot stream is the level
    traders actually reference, and it is computable in one pass.
    """
    sw = swings(df, k)
    a = atr(df, atr_n).replace(0.0, np.nan)
    res = sw["last_swing_high"].rolling(288 * 5, min_periods=1).max()
    sup = sw["last_swing_low"].rolling(288 * 5, min_periods=1).min()
    out = pd.DataFrame(index=df.index)
    out["resistance_level"] = res
    out["support_level"] = sup
    out["dist_to_res_atr"] = (res - df["close"]) / a
    out["dist_to_sup_atr"] = (df["close"] - sup) / a
    out["channel_width_atr"] = (res - sup) / a
    return out


def level_clusters(df: pd.DataFrame, k: int = 3, step_atr: float = 0.5) -> pd.DataFrame:
    """Price bands where confirmed pivots pile up, with a touch/rejection tally.

    Event-study output (uses future bars to score the reaction), returned as a
    level table rather than a per-bar feature.
    """
    sw = swings(df, k)
    a = atr(df, 14).median()
    if not np.isfinite(a) or a <= 0:
        return pd.DataFrame()
    piv = pd.concat([
        df["high"].where(sw["swing_high_mark"] == 1),
        df["low"].where(sw["swing_low_mark"] == 1),
    ]).dropna()
    band = (piv / (a * step_atr)).round()
    counts = band.value_counts().sort_index()
    rows = []
    for b, c in counts.items():
        lo, hi = b * a * step_atr, (b + 1) * a * step_atr
        touch = df.index[(df["low"] <= hi) & (df["high"] >= lo)]
        if len(touch) < 20:
            continue
        nxt = df["close"].shift(-3).reindex(touch)
        base = df["close"].reindex(touch)
        rows.append({"band_low": lo, "band_high": hi, "pivots": int(c),
                     "touches": len(touch),
                     "fwd3_bps_mean": float(((nxt / base - 1) * 1e4).mean()),
                     "reversal_rate": float((np.sign(nxt - base) !=
                                             np.sign(base - (lo + hi) / 2)).mean())})
    return pd.DataFrame(rows).sort_values("pivots", ascending=False)


def swing_zones(df: pd.DataFrame, k: int = 3, base_min_bars: int = 3,
                base_width: float = 0.5, dep: float = 0.5, tol: float = 0.25,
                max_scan: int = 40) -> pd.DataFrame:
    """Causal support/resistance ZONES: where price parked (a consolidation base) or turned
    (a sharp pivot) and then DEPARTED. One row per armed zone, leak-free (no forward returns):

        zone_id   unique int
        kind      'base' (consolidation pocket) | 'pivot' (single swing bar)
        side      -1 supply/resistance (departure was down, box sits above) |
                  +1 demand/support    (departure was up,   box sits below)
        lo, hi    the zone's price box (the consolidation range, or tip +/- tol*ATR)
        origin_i  first bar of the base / the pivot bar
        arm_i     bar whose CLOSE departed the box; the zone only exists for events after it

    A box is not a zone until price leaves it (arm). Touch/break/mitigation classification is
    the event study and lives in sr_spotcheck.zone_events, not here.
    """
    n = len(df)
    H, L, C = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a = atr(df, 14).to_numpy()
    rows: list[dict] = []
    zid = 0

    def arm_scan(b: int, lo: float, hi: float) -> tuple[int, int]:
        for d in range(b + 1, n):
            ad = a[d]
            if not np.isfinite(ad) or ad <= 0:
                continue
            if C[d] < lo - dep * ad:
                return d, -1          # departed down -> supply/resistance
            if C[d] > hi + dep * ad:
                return d, +1          # departed up   -> demand/support
        return 0, 0

    # --- consolidation bases: maximal tight runs of >= base_min_bars bars, then a departure ---
    s = 0
    while s < n - base_min_bars:
        if not np.isfinite(a[s]) or a[s] <= 0:
            s += 1
            continue
        hi = lo = None
        e = s
        while e + 1 < n and (e + 1 - s + 1) <= max_scan:
            nhi, nlo = max(H[s:e + 2]), min(L[s:e + 2])
            if np.isfinite(a[e + 1]) and a[e + 1] > 0 and (nhi - nlo) <= base_width * a[e + 1]:
                hi, lo, e = nhi, nlo, e + 1
            else:
                break
        if hi is None:
            s += 1
            continue
        if (e - s + 1) >= base_min_bars:
            arm_i, side = arm_scan(e, lo, hi)
            if arm_i:
                rows.append({"zone_id": zid, "kind": "base", "side": side,
                             "lo": lo, "hi": hi, "origin_i": s, "arm_i": arm_i})
                zid += 1
            s = e + 1
        else:
            s = e + 1 if e > s else s + 1

    # --- sharp pivots: confirmed single-bar extremes (the degenerate 1-bar base) ---
    sw = swings(df, k)
    for p in np.nonzero(sw["swing_high_mark"].to_numpy() == 1)[0]:
        if not (np.isfinite(a[p]) and a[p] > 0):
            continue
        arm_i = p + k
        if arm_i >= n:
            continue
        tip = H[p]
        rows.append({"zone_id": zid, "kind": "pivot", "side": -1,
                     "lo": tip - tol * a[p], "hi": tip, "origin_i": int(p),
                     "arm_i": int(arm_i)})
        zid += 1
    for p in np.nonzero(sw["swing_low_mark"].to_numpy() == 1)[0]:
        if not (np.isfinite(a[p]) and a[p] > 0):
            continue
        arm_i = p + k
        if arm_i >= n:
            continue
        tip = L[p]
        rows.append({"zone_id": zid, "kind": "pivot", "side": +1,
                     "lo": tip, "hi": tip + tol * a[p], "origin_i": int(p),
                     "arm_i": int(arm_i)})
        zid += 1

    return pd.DataFrame(rows, columns=["zone_id", "kind", "side", "lo", "hi",
                                        "origin_i", "arm_i"])


def round_number_proximity(df: pd.DataFrame, step: float = 50.0,
                           atr_n: int = 14) -> pd.DataFrame:
    """XAU gravitates to and rejects from round numbers. Both a $50 and a $100 grid."""
    a = atr(df, atr_n).replace(0.0, np.nan)
    close = df["close"]
    nearest = (close / step).round() * step
    dist = close - nearest
    out = pd.DataFrame(index=df.index)
    out["nearest_round"] = nearest
    out["dist_to_round"] = dist
    out["dist_to_round_atr"] = dist / a
    out["is_at_round_50"] = ((dist.abs() <= 0.15 * a)).astype(float)
    out["round_100"] = (close / 100.0).round() * 100.0
    out["is_at_round_100"] = ((close % 100.0).clip(upper=50).pipe(
        lambda x: (x <= 0.15 * a) | ((100 - x) <= 0.15 * a))).astype(float)
    out["above_round"] = (dist > 0).astype(float)
    return out


# ------------------------------------------------------- daily / session shape
def opening_range(df: pd.DataFrame, minutes: int = 30,
                  bars_per_minute: int = 1 / 5) -> pd.DataFrame:
    """First `minutes` of each trading day (indexed by trading_day)."""
    nb = int(minutes * bars_per_minute)
    g = df.groupby("trading_day")
    head = g.head(nb)
    agg = head.groupby("trading_day").agg(or_open=("open", "first"),
                                          or_high=("high", "max"),
                                          or_low=("low", "min"))
    full = g.agg(day_high=("high", "max"), day_low=("low", "min"),
                 day_close=("close", "last"), n_bars=("close", "size"))
    out = agg.join(full, how="inner")
    out = out[out["n_bars"] >= nb]           # skip stub days
    out["or_width"] = out["or_high"] - out["or_low"]
    out["day_range"] = out["day_high"] - out["day_low"]
    out["range_or_ratio"] = out["day_range"] / out["or_width"].replace(0, np.nan)
    out["closed_above_or"] = (out["day_close"] > out["or_high"]).astype(float)
    out["closed_below_or"] = (out["day_close"] < out["or_low"]).astype(float)
    return out


def prior_day_levels(bars: pd.DataFrame) -> pd.DataFrame:
    """The previous trading day's high and low, mapped onto every bar of the current day.

    The level intraday traders actually watch: yesterday's extremes. Shifted by one day so a
    bar never sees its own (still-forming) day's high/low - that would be look-ahead. The first
    trading day has no prior day and carries NaN.
    """
    day_hi = bars.groupby("trading_day")["high"].max()
    day_lo = bars.groupby("trading_day")["low"].min()
    lvl = pd.DataFrame({"prev_high": day_hi, "prev_low": day_lo}).shift(1)
    return bars[["trading_day"]].join(lvl, on="trading_day")


def prior_day_range(bars: pd.DataFrame, horizons=(3, 6, 12)) -> pd.DataFrame:
    """Breakthrough vs rejection when price reaches the prior day's high or low.

    Four first-touch-per-day events, scored with the same forward-return convention as
    `structure_summary` (log forward return from close; `hit%` = share moving in the event's
    implied direction). The extra `follow_through_6` column answers the actual question - once
    the level is reached, does the reaction stick 6 bars later:

    - breakout/breakdown: share still *beyond* the level (a real break, not a one-bar spike)
    - rejection: share that had *not* broken through the level (the rejection held)

    A rejection whose follow-through is high (keeps failing to break) and a breakout whose
    follow-through is high (keeps holding beyond) is what makes the level tradable; ~0.5 on both
    means yesterday's high/low is noise.

    Scored against a random-walk baseline: the `BASE at prior-day level` row is the day's FIRST bar
    that touches either extreme (break *or* reject, no direction imposed), and `excess_fwd12_bps` is
    each event's fwd-12 mean over that level-matched null. Discounting the null strips any drift
    that is simply "being at yesterday's level"; an event is only an edge if its excess clears cost.
    """
    lvl = prior_day_levels(bars)
    ph, pl = lvl["prev_high"], lvl["prev_low"]
    td, close = bars["trading_day"], bars["close"]

    brk_up = (close > ph) & ph.notna()
    brk_dn = (close < pl) & pl.notna()
    # touched the level intrabar but closed back on the inside: a rejection, not a break
    rej_hi = (bars["high"] >= ph) & (close < ph) & ph.notna()
    rej_lo = (bars["low"] <= pl) & (close > pl) & pl.notna()

    def first_per_day(mask: pd.Series) -> pd.Series:
        return (mask & (mask.groupby(td).cumsum() == 1)).fillna(False).astype(bool)

    fwd = {h: _fwd(close, h) for h in horizons}
    close_6, high_6, low_6 = close.shift(-6), bars["high"].shift(-6), bars["low"].shift(-6)

    # the random-walk null for this mechanic: the day's FIRST bar touching either prior-day extreme
    # (break or reject, high or low), scored with no direction imposed.
    touch_level = (((bars["high"] >= ph) & ph.notna()) |
                   ((bars["low"] <= pl) & pl.notna()))
    base_mask = first_per_day(touch_level)

    def mk_row(name, m, direction, stick=None):
        r = {"event": name, "n": int(m.sum()),
             "dir": "+" if direction > 0 else ("-" if direction < 0 else "0")}
        for h in horizons:
            f = fwd[h][m].dropna()
            if len(f) == 0:
                r[f"fwd{h}_bps"] = r[f"fwd{h}_hit%"] = r[f"fwd{h}_t"] = np.nan
            else:
                r[f"fwd{h}_bps"] = round(float(f.mean() * 1e4), 2)
                r[f"fwd{h}_hit%"] = (round(float((np.sign(f) == direction).mean() * 100), 1)
                                     if direction else round(float((f > 0).mean() * 100), 1))
                r[f"fwd{h}_t"] = (round(float(f.mean() / (f.std() / np.sqrt(len(f)))), 2)
                                  if len(f) > 30 and f.std() > 0 else np.nan)
        if stick is None:
            r["follow_through_6"] = np.nan
        else:
            nn = int(m.sum())
            r["follow_through_6"] = round(float((stick & m).sum() / nn), 3) if nn else np.nan
        return r

    rows = [
        mk_row("BASE at prior-day level (random-walk null)", base_mask, 0),
        mk_row("Breakout above prior-day high", first_per_day(brk_up), +1, close_6 > ph),
        mk_row("Rejection at prior-day high", first_per_day(rej_hi), -1, high_6 < ph),
        mk_row("Breakdown below prior-day low", first_per_day(brk_dn), -1, close_6 < pl),
        mk_row("Rejection at prior-day low", first_per_day(rej_lo), +1, low_6 > pl),
    ]
    out = pd.DataFrame(rows)
    if "fwd12_bps" in out.columns:
        out["excess_fwd12_bps"] = out["fwd12_bps"] - out.loc[0, "fwd12_bps"]
    return out


def prior_day_breakout_entries(bars: pd.DataFrame) -> pd.DataFrame:
    """Resting buy-stop entries for the H11 prior-day-high breakout.

    Emits signal=+1 at the FIRST bar of each trading day whose high pierces the prior day's
    high (the intrabar analog of prior_day_range's close-based brk_up: a resting buy-stop is
    triggered by the high, not the close), with level=prev_high. Causality
    rides on prior_day_levels(): prev_high is shifted one day, so a bar never sees its own
    forming day's extreme. One event per day; the order is cancelled at day end.
    """
    ph = prior_day_levels(bars)["prev_high"]
    brk = (bars["high"] >= ph) & ph.notna()
    first = (brk & (brk.groupby(bars["trading_day"]).cumsum() == 1)).fillna(False)
    out = pd.DataFrame(index=bars.index)
    out["signal"] = np.where(first.to_numpy(), 1.0, 0.0)
    out["level"] = ph.where(first).to_numpy()
    return out


def _session_bucket(hour: int) -> str:
    """Coarse HKT session split used by the see-saw test."""
    if 6 <= hour <= 15:
        return "Asia"
    if 16 <= hour <= 20:
        return "London"
    return "NY"


def session_seesaw(bars: pd.DataFrame, horizons=(3, 6, 12)) -> pd.DataFrame:
    """Directional forward-return test of the H12 Asia<->NY daily-extreme see-saw.

    Causal, one observation per trading day taken at that day's FIRST NY-session bar: by then we
    already know where the day's high-so-far and low-so-far printed (no look-ahead - the running
    extreme only uses bars up to and including that bar). The see-saw predicts the not-yet-printed
    extreme appears in the opposite session, so:

    - a day whose high-so-far was made in Asia should see the NY leg drift DOWN toward the low
      (dir -);
    - a day whose low-so-far was made in Asia should see the NY leg rally UP toward the high
      (dir +).

    Forward returns use the same log-close convention as the other event studies. The BASE row
    (first-NY bar, unconditional) is the random-walk null at this time-of-day; `excess_fwd12_bps`
    is each event's fwd-12 mean over that base, and `fwd12_t` is the honest t on ~one-sample-per-day.
    """
    sess = bars["hour"].map(_session_bucket)
    close = bars["close"]
    fwd = {h: _fwd(close, h) for h in horizons}

    events = []
    for _day, idx in bars.groupby("trading_day").groups.items():
        ny = [t for t in idx if sess.loc[t] == "NY"]
        if not ny:
            continue
        t0 = ny[0]
        upto = idx[idx <= t0]
        hi_sess = sess.loc[upto[np.argmax(bars["high"].loc[upto].to_numpy())]]
        lo_sess = sess.loc[upto[np.argmin(bars["low"].loc[upto].to_numpy())]]
        events.append((t0, hi_sess, lo_sess))
    s = pd.DataFrame(events, columns=["ts", "hi_sess", "lo_sess"]).set_index("ts")

    def row(name: str, mask, direction: int) -> dict:
        idx = s.index[mask]
        r = {"event": name, "n": int(len(idx)),
             "dir": "+" if direction > 0 else ("-" if direction < 0 else "0")}
        for h in horizons:
            f = fwd[h].reindex(idx).dropna()
            if len(f) == 0:
                r[f"fwd{h}_bps"] = r[f"fwd{h}_hit%"] = r[f"fwd{h}_t"] = np.nan
            else:
                r[f"fwd{h}_bps"] = round(float(f.mean() * 1e4), 2)
                r[f"fwd{h}_hit%"] = (round(float((np.sign(f) == direction).mean() * 100), 1)
                                      if direction else np.nan)
                r[f"fwd{h}_t"] = (round(float(f.mean() / (f.std() / np.sqrt(len(f)))), 2)
                                   if len(f) > 20 and f.std() > 0 else np.nan)
        return r

    base = row("BASE first-NY-bar (random-walk null)", np.ones(len(s), dtype=bool), 0)
    down = row("High-so-far in Asia -> NY fade", (s["hi_sess"] == "Asia").to_numpy(), -1)
    up = row("Low-so-far in Asia -> NY rally", (s["lo_sess"] == "Asia").to_numpy(), +1)

    out = pd.DataFrame([base, down, up])
    out["excess_fwd12_bps"] = out["fwd12_bps"] - base["fwd12_bps"]
    return out


def daily_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Gap between today's first open and the prior day's last close."""
    g = df.groupby("trading_day").agg(open=("open", "first"),
                                      high=("high", "max"),
                                      low=("low", "min"),
                                      close=("close", "last"))
    g["prev_close"] = g["close"].shift(1)
    g["gap"] = g["open"] - g["prev_close"]
    a = g["high"] - g["low"]
    # shift(1): the normaliser must come from PRIOR days only. Without it, mapping
    # gap_atr onto intraday bars would expose that bar's own not-yet-complete range.
    med_range = a.rolling(20, min_periods=5).median().shift(1).replace(0, np.nan)
    g["gap_atr"] = g["gap"] / med_range
    g["gap_direction"] = np.sign(g["gap"])
    up = g["gap"] > 0
    # a gap-up fills if the day traded down to the prior close
    g["gap_filled"] = np.where(up, g["low"] <= g["prev_close"],
                               np.where(g["gap"] < 0, g["high"] >= g["prev_close"], np.nan))
    g["gap_fill_frac"] = np.where(
        up, (g["open"] - g["low"]) / g["gap"].abs(),
        np.where(g["gap"] < 0, (g["high"] - g["open"]) / g["gap"].abs(), np.nan))
    g["gap_fill_frac"] = g["gap_fill_frac"].clip(upper=2.0)
    return g


def range_compression(df: pd.DataFrame, k: int = 7) -> pd.DataFrame:
    """NR-k and inside bars: the compression that precedes expansion."""
    rng = df["high"] - df["low"]
    out = pd.DataFrame(index=df.index)
    out["nr_k_bars"] = (rng <= rng.rolling(k).min()).astype(float)
    inside = (df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1))
    out["inside_bar"] = inside.astype(float)
    run = (inside != inside.shift()).cumsum()
    out["consecutive_inside"] = inside.groupby(run).cumcount().add(1).where(inside, 0.0)
    out["range_pctile"] = rng.rolling(288 * 5, min_periods=288).rank(pct=True)
    out["squeeze"] = ((out["range_pctile"] < 0.2) & (out["nr_k_bars"] > 0)).astype(float)
    return out


# ------------------------------------------------------------- event studies
def _fwd(close: pd.Series, h: int) -> pd.Series:
    return close.shift(-h) / close - 1.0


def structure_summary(df: pd.DataFrame, horizons=(3, 6, 12)) -> dict[str, pd.DataFrame]:
    """Every mechanics claim in the report, computed rather than asserted.

    These are event studies: the `fwd*` columns look forward by design and must
    never be handed to a model as features. `hit%` is the share of events whose
    forward return matches the direction the event implies (the base rate row uses
    +1, so its hit% is simply P(up)).
    """
    k = 3
    ms = market_structure_sequence(df, k)
    comp = range_compression(df, k=7)
    rn = round_number_proximity(df)
    sw = swings(df, k)
    a = atr(df, 14).replace(0.0, np.nan)
    close = df["close"]
    fwd = {h: _fwd(close, h) for h in horizons}

    def cond(mask: pd.Series, name: str, direction: int) -> dict:
        m = mask.fillna(0) > 0
        row = {"event": name, "n": int(m.sum()), "dir": "+" if direction > 0 else "-"}
        for h in horizons:
            f = fwd[h][m].dropna()
            if len(f) == 0:
                row[f"fwd{h}_bps"] = row[f"fwd{h}_hit%"] = row[f"fwd{h}_t"] = np.nan
                continue
            row[f"fwd{h}_bps"] = round(float(f.mean() * 1e4), 2)
            row[f"fwd{h}_hit%"] = round(float((np.sign(f) == direction).mean() * 100), 1)
            row[f"fwd{h}_t"] = (round(float(f.mean() / (f.std() / np.sqrt(len(f)))), 2)
                                 if len(f) > 30 and f.std() > 0 else np.nan)
        return row

    base = {"event": "ALL BARS (base rate)", "n": len(close), "dir": "+"}
    for h in horizons:
        f = fwd[h].dropna()
        base[f"fwd{h}_bps"] = round(float(f.mean() * 1e4), 2)
        base[f"fwd{h}_hit%"] = round(float((f > 0).mean() * 100), 1)
        base[f"fwd{h}_t"] = np.nan

    rows = [base]
    rows.append(cond(ms["bos_up"], "BOS up (break of swing high)", +1))
    rows.append(cond(ms["bos_down"], "BOS down (break of swing low)", -1))
    rows.append(cond(ms["choch_up"], "CHoCH up (structure flips bullish)", +1))
    rows.append(cond(ms["choch_down"], "CHoCH down (structure flips bearish)", -1))
    rows.append(cond(ms["pivot_hh"] == 1, "Confirmed higher high", +1))
    rows.append(cond(ms["pivot_ll"] == 1, "Confirmed lower low", -1))
    rows.append(cond(comp["nr_k_bars"] == 1, "NR7 compression bar", +1))
    rows.append(cond(comp["inside_bar"] == 1, "Inside bar", +1))
    rows.append(cond(comp["squeeze"] == 1, "Squeeze (NR7 in <20th pctile)", +1))
    rows.append(cond(rn["is_at_round_50"] == 1, "Within 0.15 ATR of $50 round", -1))
    rows.append(cond(rn["is_at_round_100"] == 1, "Within 0.15 ATR of $100 round", -1))
    rows.append(cond(sw["swing_high_mark"] == 1, "Confirmed swing high", -1))
    rows.append(cond(sw["swing_low_mark"] == 1, "Confirmed swing low", +1))
    events = pd.DataFrame(rows)

    # range expansion after compression, against the unconditional rate
    nxt_range = df["high"].shift(-1) - df["low"].shift(-1)
    ratio = (nxt_range / a)
    is_nr = (comp["nr_k_bars"] == 1)
    thr = a * 1.5
    comp_tbl = pd.DataFrame({
        "condition": ["after NR7 bar", "all bars"],
        "n": [int(is_nr.sum()), len(df)],
        "P(next range > 1.5 ATR)": [
            round(float((nxt_range[is_nr] > thr[is_nr]).mean()), 4),
            round(float((nxt_range > thr).mean()), 4)],
        "mean next range / ATR": [
            round(float(ratio[is_nr].mean()), 4), round(float(ratio.mean()), 4)],
        "mean next |return| bps": [
            round(float(close.diff().abs()[is_nr.shift(-1).fillna(False)].mean() / close.mean() * 1e4), 2),
            round(float(close.diff().abs().mean() / close.mean() * 1e4), 2)],
    })

    # gap behaviour by size bucket
    gaps = daily_gaps(df).dropna(subset=["gap_filled", "gap_atr"])
    buckets = pd.cut(gaps["gap_atr"].abs(), [0, 0.2, 0.5, 1.0, np.inf],
                     labels=["<0.2", "0.2-0.5", "0.5-1.0", ">1.0"])
    nxt_day = gaps["close"].shift(-1) / gaps["close"] - 1
    parts = []
    for lab, grp in gaps.groupby(buckets, observed=True):
        sub = grp["gap_filled"].astype(bool)
        parts.append({
            "gap size (x median day range)": lab,
            "days": int(len(grp)),
            "fill rate": round(float(sub.mean()), 3),
            "mean fill fraction": round(float(grp["gap_fill_frac"].mean()), 3),
            "mean |gap| USD": round(float(grp["gap"].abs().mean()), 2),
            "next-day bps after filled": round(float(nxt_day[grp.index][sub].mean() * 1e4), 1),
            "next-day bps after unfilled": round(float(nxt_day[grp.index][~sub].mean() * 1e4), 1),
        })
    gap_tbl = pd.DataFrame(parts)

    orng = opening_range(df)
    or_tbl = pd.DataFrame({
        "metric": ["median day range / OR width (expansion beyond OR)", "P(close > OR high)",
                   "P(close < OR low)",
                   "P(close outside OR)", "median OR width (USD)", "median day range (USD)",
                   "days"],
        "value": [round(float(orng["range_or_ratio"].median()), 3),
                  round(float(orng["closed_above_or"].mean()), 3),
                  round(float(orng["closed_below_or"].mean()), 3),
                  round(float(orng["closed_above_or"].mean() + orng["closed_below_or"].mean()), 3),
                  round(float(orng["or_width"].median()), 2),
                  round(float(orng["day_range"].median()), 2),
                  int(len(orng))],
    })

    # break-and-retest: after BOS up does price revisit the broken level, and does it hold?
    bos = ms["bos_up"] > 0
    broken = sw["last_swing_high"]
    # a retest within the next 12 bars = the forward window's low touches the level
    fwd_min_low = df["low"].shift(-1).rolling(12, min_periods=1).min().shift(11)
    retested = (fwd_min_low <= broken)
    both = bos & retested.fillna(False)
    clean = bos & (~retested).fillna(True)
    f12 = _fwd(close, 12)
    retest_tbl = pd.DataFrame({
        "metric": ["BOS-up events", "retested broken high within 12 bars",
                   "P(next 12 bars > 0) | retested",
                   "P(next 12 bars > 0) | not retested", "P(next 12 bars > 0) | all BOS up"],
        "value": [int(bos.sum()),
                  round(float(retested[bos].mean()), 3),
                  round(float((f12[both] > 0).mean()), 3) if both.any() else np.nan,
                  round(float((f12[clean] > 0).mean()), 3) if clean.any() else np.nan,
                  round(float((f12[bos] > 0).mean()), 3)],
    })

    # level clustering
    lv = level_clusters(df).head(12)

    return {"events": events, "compression": comp_tbl, "gaps": gap_tbl,
            "opening_range": or_tbl, "break_retest": retest_tbl,
            "prior_day_range": prior_day_range(df, horizons),
            "seesaw": session_seesaw(df, horizons), "levels": lv}
