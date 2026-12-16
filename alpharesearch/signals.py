"""Signal construction: normalisation, threshold calibration, hysteresis, sizing.

The threshold is not a convention here. It is chosen from the conditional expected
value curve, so "enter when z > 1.5" is replaced by "enter at the percentile where
net-of-cost EV first turns reliably positive" - a number the data picks, per feature,
per horizon, and printed in the report so it can be argued with.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# -------------------------------------------------------------- normalisation
def winsorize_causal(s: pd.Series, window: int = config.ZSCORE_WINDOW,
                     p: float = config.WINSOR_PCT) -> pd.Series:
    """Clip to causal rolling quantiles. Full-sample quantiles would leak."""
    lo = s.rolling(window, min_periods=window // 4).quantile(p)
    hi = s.rolling(window, min_periods=window // 4).quantile(1 - p)
    return s.clip(lower=lo, upper=hi)


def zscore_causal(s: pd.Series, win: int = config.ZSCORE_WINDOW) -> pd.Series:
    m = s.rolling(win, min_periods=win // 4).mean()
    sd = s.rolling(win, min_periods=win // 4).std()
    return ((s - m) / sd.replace(0, np.nan)).clip(-6, 6)


def rank_norm(s: pd.Series, win: int = config.RANK_WINDOW) -> pd.Series:
    """Rolling percentile in [-1, 1]. Immune to distributional scale drift, which
    z-scoring is not - relevant here because bar volatility roughly doubles over the
    sample."""
    return (s.rolling(win, min_periods=win // 4).rank(pct=True) - 0.5) * 2


def normalise(s: pd.Series, how: str = "z", win: int | None = None) -> pd.Series:
    win = win or config.ZSCORE_WINDOW
    if how == "z":
        return zscore_causal(s, win)
    if how == "rank":
        return rank_norm(s, win)
    if how == "raw":
        # a copy: returning the caller's object would let a later in-place edit on the
        # feature frame silently change an already-calibrated score
        return s.copy()
    raise ValueError(how)


# ----------------------------------------------------- threshold calibration
def _cost_vector(cost: float | pd.Series, index: pd.Index) -> np.ndarray:
    """Resolve a cost to one value per observation, aligned to `index`.

    A scalar is accepted for tests and synthetic scores. For real work the caller passes
    the per-bar cost in return units, because price roughly doubles across this sample and
    a fixed USD spread is therefore a shrinking hurdle: a median scalar overstates the
    early-sample cost and lets late-sample noise through.
    """
    if isinstance(cost, pd.Series):
        v = cost.reindex(index).to_numpy(dtype=float)
        if not np.isfinite(v).all():
            raise ValueError("cost series does not cover the score's index")
        return v
    return np.full(len(index), float(cost))


def _region_blocks(obs: np.ndarray, keys: np.ndarray | None, block: int):
    """Split region observations into clusters that are resampled as a unit.

    A forward-looking label overlaps its neighbours' windows, so consecutive bars are not
    independent draws. Bootstrapping them iid understates the variance by roughly
    sqrt(overlap) and manufactures a 95% lower bound above zero for a flat edge - which is
    precisely the number the threshold decision rests on. Clustering by trading day, or by
    a contiguous block of at least the longest label horizon when no calendar is supplied,
    keeps the dependence inside the resampled unit.
    """
    if keys is None:
        edges = np.arange(0, len(obs) + block, block)
        return [obs[a:b] for a, b in zip(edges[:-1], edges[1:]) if b > a]
    order = np.unique(keys)
    return [obs[keys == k] for k in order]


def conditional_ev(sig: pd.Series, label: pd.Series, cost: float | pd.Series,
                   n_bins: int = 50) -> pd.DataFrame:
    """E[forward return | signal percentile] and the net curve implied by it.

    Monotone-in-percentile rather than a single cut, so the report can show the
    shape: usually EV rises steeply then flattens, and the flat part is where an
    aggressive threshold buys nothing.

    `cost` is a scalar or a per-bar series in return units, aligned to `sig`.

    All `*_bps` columns are 1e4 x (label units): with ATR-unit labels from
    data.make_labels they are per-myriad-of-ATR, not basis points of price. The
    arithmetic is unit-agnostic as long as `cost` is converted through the label's
    own normaliser (make_signal's `scale`); mixing a price-converted cost with
    ATR-unit labels understates the hurdle ~1000x at the sample median (the $/ATR
    vs $/price divide is price/ATR itself: ~80x on the widest-ATR bars, thousands on
    the tightest).

    `ev_gross_stderr` is the plain iid standard error within a bin. It is *not* HAC and
    ignores label overlap, so it understates the true interval; the honest significance
    test on a cut is the cluster bootstrap inside `curve_threshold`, and this column is
    only for drawing a band around the curve.
    """
    m = pd.concat([sig, label], axis=1).dropna()
    m.columns = ["sig", "lab"]
    if len(m) < n_bins * 20:
        return pd.DataFrame()
    m["cost"] = _cost_vector(cost, m.index)
    m["pct"] = m["sig"].rank(pct=True)
    m["bin"] = (m["pct"] * n_bins).astype(int).clip(0, n_bins - 1)
    g = m.groupby("bin")
    counts = g.size()
    out = pd.DataFrame({
        "pct_lo": g["pct"].min(), "pct_hi": g["pct"].max(),
        "sig_mid": g["sig"].median(), "n": counts,
        "ev_gross_bps": g["lab"].mean() * 1e4,
        "ev_gross_stderr": g["lab"].std() / np.sqrt(counts) * 1e4,
        "cost_bps": g["cost"].mean() * 1e4,
    })
    out["ev_net_bps"] = out["ev_gross_bps"] - out["cost_bps"]
    w = out["n"].to_numpy(dtype=float)
    c_bps = out["cost_bps"].to_numpy(dtype=float)
    # tail: mean gross EV over every bin at or above the cut. head: at or below it.
    tail_gross = np.cumsum((out["ev_gross_bps"].to_numpy(dtype=float) * w)[::-1])[::-1]
    tail_den = np.cumsum(w[::-1])[::-1]
    head_gross = np.cumsum(out["ev_gross_bps"].to_numpy(dtype=float) * w)
    head_den = np.cumsum(w)
    tail_cost = np.cumsum((c_bps * w)[::-1])[::-1] / np.maximum(tail_den, 1)
    head_cost = np.cumsum(c_bps * w) / np.maximum(head_den, 1)
    out["tail_ev_gross_bps"] = tail_gross / np.maximum(tail_den, 1)
    out["tail_n"] = tail_den
    out["head_ev_gross_bps"] = head_gross / np.maximum(head_den, 1)
    out["head_n"] = head_den
    # convenience columns: the net EV of the directionally obvious trade in each region.
    # cost is charged the same for a long or a short round turn, so it never flips sign.
    out["tail_ev_net_bps"] = out["tail_ev_gross_bps"] - tail_cost
    out["head_ev_net_bps"] = -out["head_ev_gross_bps"] - head_cost
    # Coverage of each region at the cut rather than in the bin. Reported so the reader can
    # see that a cut firing on 97% of bars is a directional-exposure claim, not selection.
    n_tot = max(len(m), 1)
    out["coverage"] = tail_den / n_tot
    out["head_coverage"] = head_den / n_tot
    return out


def score_direction(sig: pd.Series, label: pd.Series, min_abs_ic: float = 0.01,
                    min_abs_t: float = 2.0) -> int:
    """+1 / -1 / 0: whether the score predicts with the sign or against it.

    The sign of an alpha has to be estimated, not assumed. A fade feature (RSI, %B, VWAP
    distance) is just as informative as a trend feature, and hard-coding "higher score =
    longer position" makes every one of them look worthless. 0 means the relationship is
    too weak to trade in either direction.

    "Too weak" is a t-statistic, not a fixed rank-correlation floor. The standard error of a
    Spearman rho is about 1/sqrt(n-1), so a bare |rho| >= 0.01 bar is satisfied by roughly half
    of all pure-noise samples of 5,000 bars - which is the size of a walk-forward fold - and the
    direction of a coin flip is not a hypothesis. `min_abs_ic` stays as a floor so a huge sample
    cannot certify a technically-significant, economically-zero relation as tradeable.

    Estimated on whatever `label` range the caller passes, so in walk-forward this must be
    given training labels only - the same discipline as the threshold itself.
    """
    from scipy.stats import spearmanr
    m = pd.concat([sig, label], axis=1).dropna()
    n = len(m)
    if n < 500:
        return 0
    rho = float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic)
    if not np.isfinite(rho) or abs(rho) < min_abs_ic:
        return 0
    t = abs(rho) * np.sqrt((n - 2) / max(1 - rho * rho, 1e-12))
    if t < min_abs_t:
        return 0
    return 1 if rho > 0 else -1


def curve_threshold(sig: pd.Series, label: pd.Series, cost: float | pd.Series,
                    n_bins: int = 50, min_tail_n: int = 500, region: str = "upper",
                    sign: float = 1.0, max_coverage: float = 0.5,
                    n_boot: int = 300, seed: int = 0,
                    day: pd.Series | None = None,
                    block: int = config.PURGE_BARS,
                    min_clusters: int = 5) -> tuple[float, pd.DataFrame]:
    """The loosest cut whose region is net-profitable with a bootstrap 95% lower bound
    above zero, for a stated region and trade direction.

    `region` picks which tail is being cut ("upper": sig >= c, "lower": sig <= c) and
    `sign` is the position taken there, so the tested EV is `sign * E[lab | region] - cost`.
    They are separate arguments because they are separate decisions: for a positively
    predictive score the short region is the lower tail, and for a fade score it is the
    upper one. Collapsing the two into one "long/short" flag quietly makes every
    negatively-predictive feature untradeable.

    `max_coverage` bounds how much of the sample one region may claim. It is not an
    aesthetic: both tails are searched independently, and without a bound an informative
    score returns "long anything above -1.9" *and* "short anything below +1.9" - regions
    that overlap, contradict each other, and produce a state machine that flips every bar.
    The candidate search stops at the loosest cut inside the bound, and the full curve and
    its coverage column are returned so the rejected looser cuts stay visible.

    The significance test resamples *clusters*, not rows: pass `day` (the trading-day label)
    to bootstrap whole sessions, and otherwise a contiguous `block` of bars at least as long
    as the longest label horizon. A region with fewer than `min_clusters` clusters returns
    NaN, because an interval from three observations is not an interval.

    Returns (threshold, table). The table carries `ci95_lo_bps`, the cluster-bootstrap 2.5%
    bound on the region's net EV, for every cut the search actually evaluated - i.e. the
    looser cuts it rejected plus the one it kept, never the tighter ones it never needed to
    look at. That column is the audit trail: it shows *why* a cut was chosen instead of
    asking the reader to trust a flag. NaN means no profitable cut, which is a result rather
    than a failure - the report should say so.
    """
    if region not in ("upper", "lower"):
        raise ValueError(f"region must be 'upper' or 'lower', got {region!r}")
    if sign not in (1, -1, 1.0, -1.0):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    tbl = conditional_ev(sig, label, cost, n_bins)
    if tbl.empty:
        return np.nan, tbl
    m = pd.concat([sig, label], axis=1).dropna()
    m.columns = ["sig", "lab"]
    m["cost"] = _cost_vector(cost, m.index)
    dvec = None if day is None else day.reindex(m.index).to_numpy()
    rng = np.random.default_rng(seed)
    cov_col, n_col = (("coverage", "tail_n") if region == "upper"
                      else ("head_coverage", "head_n"))
    cands = tbl.index[(tbl[n_col] >= min_tail_n) & (tbl[cov_col] <= max_coverage)]
    # loosest first: ascending cuts for the upper region, descending for the lower
    cands = cands.sort_values(ascending=(region == "upper"))
    chosen = np.nan
    lo: dict[int, float] = {}
    for bin_id in cands:
        thr = float(tbl.loc[bin_id, "sig_mid"])
        keep = m["sig"] >= thr if region == "upper" else m["sig"] <= thr
        sub = m.loc[keep]
        if len(sub) < min_tail_n:
            continue
        # one round turn per bar in the region, in the direction actually taken there
        obs = sign * sub["lab"].to_numpy(dtype=float) - sub["cost"].to_numpy(dtype=float)
        keys = None if dvec is None else dvec[np.asarray(keep)]
        blocks = _region_blocks(obs, keys, block)
        if len(blocks) < min_clusters:
            lo[int(bin_id)] = np.nan
            continue
        sums = np.fromiter((b.sum() for b in blocks), float, len(blocks))
        sizes = np.fromiter((len(b) for b in blocks), float, len(blocks))
        pick = rng.integers(0, len(blocks), size=(n_boot, len(blocks)))
        means = sums[pick].sum(axis=1) / np.maximum(sizes[pick].sum(axis=1), 1)
        lo[int(bin_id)] = float(np.quantile(means, 0.025)) * 1e4
        if lo[int(bin_id)] > 0:
            chosen = thr
            break
    tbl = tbl.assign(selected=tbl["sig_mid"] == chosen)
    tbl["ci95_lo_bps"] = [lo.get(int(b), np.nan) for b in tbl.index]
    return chosen, tbl


def two_sided_band(thr_hi: float, thr_lo: float, tbl: pd.DataFrame,
                   bins: int = 1) -> tuple[float, float, float, float]:
    """Four ordered thresholds from an upper-region cut and a lower-region cut.

    Ordering is not optional: the exit must sit strictly inside the entry on each side or
    the machine opens and closes on adjacent bars and the cost model takes everything. The
    margin is therefore taken from the calibrated curve itself as `bins` bin widths of the
    score, never as a multiple of the cut - `exit = 0.5 * thr` inverts whenever thr is
    negative, which is routine for a cut near zero.

    It is also capped at half the gap between the two cuts. `bins` is a property of the
    score distribution, not of how far apart the regions ended up, and an uncapped margin
    larger than that gap pushes each exit past the other side's entry: the "neutral zone"
    disappears and the machine again flips every bar, which is the exact failure the band
    exists to prevent. So a wide `bins` setting degrades gracefully to a tight-but-valid
    band rather than to a broken one.

    A side that found no cut is disabled with +/-inf so it can never fire, rather than
    being quietly replaced by a made-up level. Returns all NaN when neither side has a cut
    or when the two regions overlap, because then there is no coherent band to build.

    Returns (enter_hi, exit_hi, enter_lo, exit_lo).
    """
    if tbl is None or tbl.empty:
        return (np.nan,) * 4
    mids = tbl["sig_mid"].to_numpy(dtype=float)
    step = abs(float(np.median(np.diff(mids)))) if len(mids) > 1 else 0.0
    if not np.isfinite(step) or step == 0:
        step = 1e-9
    margin = step * max(int(bins), 1)
    have_hi, have_lo = thr_hi == thr_hi, thr_lo == thr_lo
    if not have_hi and not have_lo:
        return (np.nan,) * 4
    if have_hi and have_lo:
        gap = float(thr_hi) - float(thr_lo)
        if gap <= 0:
            return (np.nan,) * 4
        margin = min(margin, 0.5 * gap)
    enter_hi = float(thr_hi) if have_hi else np.inf
    enter_lo = float(thr_lo) if have_lo else -np.inf
    return (enter_hi, enter_hi - margin, enter_lo, enter_lo + margin)


def hysteresis_band(sig: pd.Series, enter: float, exit_: float,
                    side: str = "long") -> pd.Series:
    """State machine with separate enter and exit thresholds.

    Requiring a deeper fall to close than the rise that opened (enter > exit_) is
    what suppresses whipsaw. A single threshold has no such property, which is why
    naive z-cuts churn at exactly the turnover the cost model punishes.
    """
    s = sig.to_numpy(dtype=float)
    pos = np.zeros(len(s))
    state = 0.0
    for i, v in enumerate(s):
        if np.isnan(v):
            pos[i] = state
            continue
        if side == "long":
            if state == 0 and v > enter:
                state = 1.0
            elif state == 1 and v < exit_:
                state = 0.0
        else:
            if state == 0 and v < -enter:
                state = -1.0
            elif state == -1 and v > -exit_:
                state = 0.0
        pos[i] = state
    return pd.Series(pos, index=sig.index)


def hysteresis_band_dual(sig: pd.Series, enter_hi: float, exit_hi: float,
                         enter_lo: float, exit_lo: float) -> pd.Series:
    """Long and short in one machine, with a neutral band between."""
    s = sig.to_numpy(dtype=float)
    pos = np.zeros(len(s))
    state = 0.0
    for i, v in enumerate(s):
        if np.isnan(v):
            pos[i] = state
            continue
        if state == 0:
            if v > enter_hi:
                state = 1.0
            elif v < enter_lo:
                state = -1.0
        elif state == 1 and v < exit_hi:
            state = 0.0
        elif state == -1 and v > exit_lo:
            state = 0.0
        pos[i] = state
    return pd.Series(pos, index=sig.index)


# ---------------------------------------------------------------- combination
def combine_ic_weighted(ic: pd.Series) -> pd.Series:
    """Sign-preserving L1 weights, so |w| sums to 1."""
    a = ic.abs().sum()
    if not np.isfinite(a) or a == 0:
        return pd.Series(0.0, index=ic.index)
    return ic / a


def combine_equal_weight(feats: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    return feats[names].mean(axis=1)


def combine_orthogonal(feats: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Sequential Gram-Schmidt on demeaned columns.

    Each successive alpha is what is left after removing exposure to the ones ahead
    of it. Without this, a 'portfolio' of eight momentum features is one bet written
    eight times, and the IC-weighted combination just over-weights that bet.
    """
    out = pd.DataFrame(index=feats.index)
    basis = []
    for name in order:
        v = feats[name].astype(float).copy()
        v = v - v.mean()
        v = v.fillna(0.0).to_numpy()
        for b in basis:
            denom = float(b @ b)
            if denom > 0:
                v = v - (v @ b) / denom * b
        norm = float(np.sqrt(v @ v))
        if norm == 0:
            out[name] = np.nan
            continue
        basis.append(v / norm)
        out[name] = v / norm
    return out


def combine_by_ic(feats: pd.DataFrame, label: pd.Series, names: list[str],
                  scheme: str = "ic_weighted") -> pd.Series:
    """Score = weighted sum of normalised features, weights estimated on `label`.

    Every scheme orients a feature by the *sign* of its IC before combining it. Averaging
    raw features treats a fade (negative IC) as if it pointed the same way as a trend
    (positive IC), so the two partially cancel and the composite looks mediocre while the
    individual hypotheses are sound; orthogonalising without first flipping the sign adds
    each component with the wrong polarity and does the same damage more subtly. Only the
    magnitude is a weighting choice - the direction is a fact about the feature.

    A feature whose IC is indistinguishable from zero gets weight zero and drops out, which
    is the correct reading of "equal weight across these hypotheses" when one of them has no
    hypothesis at all.
    """
    from scipy.stats import spearmanr
    ics = {}
    for n in names:
        m = pd.concat([feats[n], label], axis=1).dropna()
        ics[n] = float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic) if len(m) > 200 else 0.0
    ic = pd.Series(ics).fillna(0.0)
    sgn = np.sign(ic).to_numpy(dtype=float)
    if scheme == "equal":
        w = pd.Series(sgn / len(names), index=names)
    elif scheme == "orthogonal":
        # orient before Gram-Schmidt: the basis is built from the signed exposures
        oriented = feats[names].mul(sgn, axis=1)
        return combine_orthogonal(oriented, list(ic.abs().sort_values(ascending=False).index)).sum(axis=1)
    else:
        w = combine_ic_weighted(ic)
    return feats[list(w.index)].mul(w, axis=1).sum(axis=1, min_count=1)


# --------------------------------------------------------------------- sizing
def vol_target(position: pd.Series, realized_vol: pd.Series,
               target: float = config.VOL_TARGET_PER_BAR,
               cap: float = config.SIZE_CAP) -> pd.Series:
    """Scale signed position magnitude so per-bar risk is roughly constant."""
    scale = (target / realized_vol.replace(0, np.nan)).clip(upper=cap)
    return position.clip(-1, 1) * scale


def apply_intraday_flat(position: pd.Series, bar_from_end: pd.Series,
                        flat_buffer: int = config.FLAT_BUFFER_BARS) -> pd.Series:
    """Force the position level to zero over the final `flat_buffer` bars of a day.

    The mandate is same-day open and close, so this is a constraint, not an option.
    Driving the *level* (not the entry decision) is deliberate: the backtester charges
    cost on |delta position|, so a level that drops to zero at the start of the buffer
    books exactly one exit there and carries no exposure into the next session.
    """
    return position.where(bar_from_end >= flat_buffer, 0.0)


def cost_in_returns(price: pd.Series, multiplier: float = 1.0) -> pd.Series:
    """Turn the USD round-turn cost into log-return units so it is comparable to a
    label. Price roughly doubles across this sample, so a fixed USD cost is a
    *shrinking* fraction of price; a single scalar would overstate the late-sample
    hurdle and understate the early one.

    Legacy unit path: data.make_labels now yields ATR-unit labels, whose matching
    hurdle is `COST_ROUNDTURN / scale` with `scale = data.label_scale(bars)` - see
    `make_signal(scale=...)`. Use this only for return-unit targets (E.backtest).
    """
    return (config.COST_ROUNDTURN * multiplier) / price


def make_signal(feats: pd.DataFrame, label: pd.Series, price: pd.Series,
                feature: str, transform: str = "z",
                window: int = config.ZSCORE_WINDOW, cost_mult: float = 1.0,
                gate: pd.Series | None = None,
                gate_values: tuple[str, ...] = (),
                n_bins: int = 50, min_tail_n: int = 500, band_bins: int = 4,
                day: pd.Series | None = None,
                scale: pd.Series | None = None,
                calib_end=None) -> pd.DataFrame:
    """One fully specified hypothesis: feature -> normalised score -> position.

    `gate` is a regime label series; scores outside `gate_values` are suppressed.
    Score and position are returned apart because the IC analysis needs the
    continuous score while the backtest needs the discrete position.

    Both tails are calibrated independently and the trade direction is estimated from the
    rank correlation, so a feature whose edge lives in the lower tail (the whole fade family)
    still trades. `threshold` / `threshold_lo` are the two cuts and `direction` is the sign
    applied to the band, so the report can show the levels and the polarity the data picked.
    NaN threshold means that side found nothing; if neither side yields a coherent band the
    position series is all zero, which is a finding rather than a failure. `band_bins` is
    the hysteresis width, measured in bins of the score distribution.

    **The calibration seam.** A threshold, a direction and a bootstrap verdict are fitted
    quantities, so fitting them on labels the backtest then trades is the overfitting this
    package exists to measure. `calib_end` restricts every one of those three estimates to
    `label.index <= calib_end` while still returning positions for the whole index; pass the
    last bar of a walk-forward training window and the out-of-sample segment is genuinely
    unseen. Omitting it calibrates on everything passed, which is correct only when `label`
    has already been truncated by the caller. The seam is a parameter rather than a convention
    because a convention is what someone forgets at 2am.

    `day` is forwarded to the cluster bootstrap; without it the block fallback is used.

    `scale` is the label's normaliser (data.label_scale). The threshold search nets
    `E[label | region] - cost`, so the hurdle must be in the LABEL's units: pass
    `scale=...` for ATR-unit labels from data.make_labels (cost becomes
    COST_ROUNDTURN/scale, a dollar-per-ATR hurdle), and leave it None only for
    return-unit targets, where the legacy `price` conversion applies.
    """
    raw = normalise(feats[feature], transform, window)
    if gate is not None and gate_values:
        raw = raw.where(gate.isin(list(gate_values)))
    cost = ((config.COST_ROUNDTURN * cost_mult / scale).rename(None)
            if scale is not None else cost_in_returns(price, cost_mult))
    lab = label.loc[:calib_end] if calib_end is not None else label
    # a price series that stops short of the feature frame used to be papered over by taking
    # a median: the bars it never covered were calibrated against a hurdle they never faced.
    # Only bars with a usable label need a hurdle - label warm-up NaNs (ATR window) carry no
    # calibration evidence, so their cost NaNs are expected, not a coverage failure.
    gaps = int((cost.reindex(lab.index).isna() & lab.notna()).sum())
    if gaps:
        raise ValueError(f"price/scale does not cover {gaps} of {len(lab)} calibration bars; "
                         "align it to the feature frame (or slice feats to price.index) so the "
                         "cost hurdle is the one these bars actually traded")
    raw_tr = raw.loc[lab.index]
    cost_tr = cost.reindex(lab.index)
    day_tr = None if day is None else day.reindex(lab.index)
    d = score_direction(raw_tr, lab)
    if d == 0:
        thr_hi = thr_lo = np.nan
        band = (np.nan,) * 4
    else:
        # the upper region is traded with the estimated sign, the lower region against it
        kw = dict(min_tail_n=min_tail_n, day=day_tr)
        thr_hi, tbl_hi = curve_threshold(raw_tr, lab, cost_tr, n_bins, region="upper",
                                         sign=d, **kw)
        thr_lo, _ = curve_threshold(raw_tr, lab, cost_tr, n_bins, region="lower",
                                    sign=-d, **kw)
        band = two_sided_band(thr_hi, thr_lo, tbl_hi, bins=band_bins)
    pos = (pd.Series(0.0, index=raw.index) if band[0] != band[0]
           else hysteresis_band_dual(raw, *band) * d)
    out = pd.DataFrame(index=feats.index)
    out["raw_score"] = raw
    out["threshold"] = thr_hi
    out["threshold_lo"] = thr_lo
    out["direction"] = float(d)
    out["position"] = pos.where(raw.notna(), 0.0)
    return out
