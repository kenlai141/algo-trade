"""EMA250 displacement-regime hypothesis study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-01-ema250-regime-design.md

The hypothesis: anchor on a 250-period EMA of the M5 close; when price is *near* it follow
the trend (sign of the EMA slope), when price has *stretched too far* fade it back. This
script turns that sentence into a falsifiable two-stage study and, per the repo's rule,
gates every positive claim behind a matched control:

  Stage 1  conditional EV of forward return binned by signed distance-from-EMA250, sliced
           by time-of-day and horizon. Establishes whether the N/tent *shape* exists before
           any position is traded.
  Stage 2  constructs the dual-mode position, sweeps a bounded (entry-hour x horizon x K)
           grid net of cost, increments config.TRIALS for every scored cell, then demands
           the winner clear a placebo, a walk-forward sign test, and a beta decomposition.

Mirrors scripts/sr_spotcheck.py: returns DataFrames (not just prints) so a notebook renders
the exact objects this checker used. This module owns the position constructor and the
controls; the reusable statistics live in alpharesearch.{signals, evaluation}.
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
from alpharesearch import evaluation as E  # noqa: E402
from alpharesearch import features as F  # noqa: E402
from alpharesearch import signals as S  # noqa: E402

DIST_COL = "dist_ema_250_atr"
SLOPE_COL = "ema250_slope"
DEFAULT_KS = (1.0, 1.5, 2.0, 2.5, 3.0)


# ------------------------------------------------------------ position constructors
def dual_mode_position(dist: pd.Series, slope: pd.Series, K: float = 2.0) -> pd.Series:
    """The hypothesis as a deterministic function: fade when |dist|>=K, trend when |dist|<K.

    The far leg is defined purely by the displacement (``-sign(dist)``) and never consults
    the slope; the near leg rides ``sign(slope)``. ``|dist| == K`` is classified far, so the
    stretch regime is the closed side. A NaN dist is flat; a NaN slope only flattens the
    near leg (the far leg still fades). Elementwise, hence causal by construction.
    """
    d = pd.Series(dist).astype(float)
    sv = pd.Series(slope).astype(float).reindex(d.index).to_numpy(dtype=float)
    dv = d.to_numpy(dtype=float)
    pos = np.zeros(len(dv))
    finite = np.isfinite(dv)
    far = finite & (np.abs(dv) >= K)
    near = finite & (np.abs(dv) < K) & np.isfinite(sv)
    pos[far] = -np.sign(dv[far])
    pos[near] = np.sign(sv[near])
    return pd.Series(pos, index=d.index)


def inversion_position(dist: pd.Series, slope: pd.Series, K: float = 2.0) -> pd.Series:
    """The mode-inversion control: trend when far, fade when near (the rule flipped).

    If this scores as well as `dual_mode_position`, the near/far *assignment* is not the
    edge and the hypothesis is unsupported even where raw EV is positive.
    """
    d = pd.Series(dist).astype(float)
    sv = pd.Series(slope).astype(float).reindex(d.index).to_numpy(dtype=float)
    dv = d.to_numpy(dtype=float)
    pos = np.zeros(len(dv))
    finite = np.isfinite(dv)
    far = finite & (np.abs(dv) >= K) & np.isfinite(sv)
    near = finite & (np.abs(dv) < K)
    pos[far] = np.sign(sv[far])
    pos[near] = -np.sign(dv[near])
    return pd.Series(pos, index=d.index)


# ---------------------------------------------------------------- Stage 2 position grid
def _round_turn_label_cost(bars: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    """One round-turn cost in the LABEL's units (dollars per ATR), as a per-bar series.

    data.make_labels targets ATR units via data.label_scale, so the hurdle must be
    COST_ROUNDTURN / label_scale - the same conversion as make_signal(scale=...) and
    conditional_ev_curves. Keeping it per-bar matters: ATR drifts with volatility, so a
    single scalar (the old dollar/mean-price route) understates the hurdle ~1000x (the
    sample-median price/ATR; per-bar it spans ~80x to ~4500x) next to
    an ATR-unit EV. ATR warm-up NaNs inherit to the early bars; every mask that nets this
    cost already requires a non-NaN label, which implies a non-NaN scale."""
    return config.COST_ROUNDTURN * cost_mult / D.label_scale(bars)


def position_ev_grid(bars: pd.DataFrame, feats: pd.DataFrame, labels: pd.DataFrame,
                     Ks: tuple[float, ...] = DEFAULT_KS, hours=None,
                     horizons=None, cost_mult: float = 1.0, min_trades: int = 30,
                     count_trials: bool = True,
                     constructor=dual_mode_position) -> pd.DataFrame:
    """Net-of-cost EV of the dual-mode position over a bounded (K x horizon x entry-hour) grid.

    Entry is the label's own convention (signal on bar t -> open[t+1]), and the label is
    already NaN where a trade would cross the flat-at-close boundary, so the same-day mandate
    holds without re-implementing it here. ``count_trials`` increments ``config.TRIALS`` once
    per *scored* cell (a cell below ``min_trades`` is skipped and must not inflate the trial
    count, or the Deflated Sharpe is deflated against a fiction).

    The ``*_bps`` columns are 1e4 x label units (per-myriad-of-ATR, not price bps); the cell
    cost is the mean per-bar ATR-unit hurdle over the bars the cell actually trades.
    """
    hours = list(hours) if hours is not None else sorted(
        int(x) for x in pd.Series(bars["hour"]).dropna().unique())
    horizons = list(horizons) if horizons is not None else list(config.HORIZONS)
    cost = _round_turn_label_cost(bars, cost_mult)
    dist = feats[DIST_COL]
    slope = feats[SLOPE_COL]
    hour = pd.Series(bars["hour"])
    rows = []
    for K in Ks:
        pos = constructor(dist, slope, K)
        for h in horizons:
            if f"label_{h}" not in labels.columns:
                continue
            lab = labels[f"label_{h}"]
            prod = pos * lab
            for hr in hours:
                m = (hour == hr) & pos.notna() & lab.notna() & (pos != 0)
                n = int(m.sum())
                if n < min_trades:
                    continue
                gross = float(prod[m].mean()) * 1e4
                cost_bps = float(cost[m].mean()) * 1e4
                rows.append({"K_atr": float(K), "horizon": h, "entry_hour": int(hr),
                             "n_trades": n, "ev_gross_bps": gross,
                             "cost_bps": cost_bps, "ev_net_bps": gross - cost_bps,
                             "hit_rate": float((np.sign(pos[m]) == np.sign(lab[m])).mean())})
                if count_trials:
                    config.TRIALS += 1
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- frame loading
def load_frames():
    """(bars, feats, labels) aligned on the HKT index. Features are rebuilt from bars rather
    than read from features.parquet so the two new EMA250 columns are present even before a
    full cache rebuild; build_features is deterministic and covered by the leak tests, so this
    is the same frame the cache will hold once `build_cache.py --force` runs."""
    p = Path(config.CACHE_DIR)
    if (p / "bars.parquet").exists():
        bars = pd.read_parquet(p / "bars.parquet").set_index("datetime").sort_index()
        if (p / "labels.parquet").exists():
            labels = pd.read_parquet(p / "labels.parquet").set_index("datetime").sort_index()
        else:
            labels = D.make_labels(bars)
    else:
        bars = D.prepare()
        labels = D.make_labels(bars)
    feats = F.build_features(bars)
    return bars, feats, labels


# ------------------------------------------------------------------- Stage 1
BAND_EDGES = [-np.inf, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, np.inf]


def _band_labels():
    return [f"[{a:g},{b:g})" for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:])]


def ev_by_distance_band(bars, feats, labels, horizons=None, hours=None, min_n=200):
    """Mean forward return by signed distance-from-EMA250 band (bps). The hypothesis lives or
    dies on the sign pattern: `EV[dist<=-K] > 0`, `EV[dist>=+K] < 0` (fade tails) with the middle
    bands following `sign(dist)` (trend). Restricted to `hours` to slice the daily rhythm."""
    horizons = list(horizons) if horizons is not None else list(config.HORIZONS)
    dist = feats[DIST_COL]
    band = pd.cut(dist, BAND_EDGES, right=False, labels=_band_labels())
    hour = pd.Series(bars["hour"], index=dist.index)
    rows = []
    for h in horizons:
        col = f"label_{h}"
        if col not in labels.columns:
            continue
        df = pd.DataFrame({"band": band, "lab": labels[col], "hour": hour,
                           "dist": dist}).dropna()
        if hours is not None:
            df = df[df["hour"].isin(list(hours))]
        for b, g in df.groupby("band", observed=True):
            if len(g) < min_n:
                continue
            rows.append({"horizon": h, "dist_band": b, "n": len(g),
                         "mean_dist": round(float(g["dist"].mean()), 2),
                         "mean_fwd_bps": round(float(g["lab"].mean() * 1e4), 2),
                         "up_share": round(float((g["lab"] > 0).mean()), 3)})
    return pd.DataFrame(rows)


def conditional_ev_curves(bars, feats, labels, horizons=None, n_bins=30):
    """Scale-drift-robust companion to the fixed bands: EV by signal *percentile* via the
    framework's own `signals.conditional_ev`. The labels are ATR units (data.make_labels),
    so the cost hurdle is the dollar round-turn divided by the label's own normaliser
    (`data.label_scale`), not by price - the same `make_signal(scale=...)` convention. A
    price-converted cost would sit ~1000x below an ATR-unit EV (sample-median price/ATR)
    and look free to clear."""
    horizons = list(horizons) if horizons is not None else list(config.HORIZONS)
    dist = feats[DIST_COL]
    cost = (config.COST_ROUNDTURN / D.label_scale(bars)).rename(None)
    parts = []
    for h in horizons:
        col = f"label_{h}"
        if col not in labels.columns:
            continue
        tbl = S.conditional_ev(dist, labels[col], cost, n_bins=n_bins)
        if not tbl.empty:
            parts.append(tbl.reset_index().assign(horizon=h))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ------------------------------------------------------------------- controls
def walk_forward_sign_consistency(bars, feats, labels, K, horizon,
                                  constructor=dual_mode_position):
    """Share of purged walk-forward test folds whose out-of-sample EV keeps the full-sample
    sign. A single lucky window cannot hold across independent folds; a real regime does."""
    pos = constructor(feats[DIST_COL], feats[SLOPE_COL], K)
    prod = pos * labels[f"label_{horizon}"]
    if int(prod.notna().sum()) == 0:
        return np.nan, 0
    overall = np.sign(float(prod.mean()))   # mean skips NaN, series stays full-length for iloc
    agree = folds = 0
    for f in E.purged_walk_forward(bars["trading_day"]):
        seg = prod.iloc[f["test_pos"]].dropna()
        if len(seg) < 50:
            continue
        folds += 1
        if overall != 0 and np.sign(float(seg.mean())) == overall:
            agree += 1
    return (round(agree / folds, 3) if folds else np.nan), folds


def cell_controls(bars, feats, labels, K, horizon, entry_hour, cost_mult=1.0):
    """Everything the §5 verdict bar needs for one winning cell: day-rotation placebo, fold
    sign-consistency, the mode-inversion control at the same slice, and a trend-beta split.
    The inversion row is the one that can kill the claim: if flipping near/far performs as
    well, the near/far assignment is not the edge."""
    pos = dual_mode_position(feats[DIST_COL], feats[SLOPE_COL], K)
    inv = inversion_position(feats[DIST_COL], feats[SLOPE_COL], K)
    lab = labels[f"label_{horizon}"]
    hour = pd.Series(bars["hour"], index=pos.index)
    day = pd.Series(bars["trading_day"], index=pos.index)
    sel = (hour == entry_hour) & pos.notna() & lab.notna()
    p, y, d = pos[sel], lab[sel], day[sel]
    cost_bps = float(_round_turn_label_cost(bars, cost_mult)[sel].mean()) * 1e4
    placebo = E.placebo_ic(p, y, d)
    wsign, wfolds = walk_forward_sign_consistency(bars, feats, labels, K, horizon)
    inv_ev = float((inv[sel] * y).mean() * 1e4) - cost_bps if int(sel.sum()) else np.nan
    held = pos.shift(1).fillna(0.0)
    r = np.log(bars["close"]).diff().fillna(0.0)
    beta = E.trend_beta_decomposition(held * r, bars["close"], held=held)
    return {"n_trades": int(sel.sum()), "ev_net_bps": round(float((p * y).mean() * 1e4) - cost_bps, 2),
            "inversion_ev_net_bps": round(inv_ev, 2) if inv_ev == inv_ev else np.nan,
            "placebo_p95": placebo.get("placebo_p95_abs_ic"),
            "placebo_exceeds_p95": (abs(placebo.get("real_ic", 0.0)) >=
                                    (placebo.get("placebo_p95_abs_ic") or np.inf)),
            "fold_sign_consistency": wsign, "n_folds": wfolds, "beta": beta}


def deflated_strategy_sharpe(bars, feats, K=2.0):
    """Deflated Sharpe of the whole dual-mode stream (all hours) at the honest config.TRIALS.
    Only a per-bar return is built here for the statistic, not a PnL report (out of scope)."""
    pos = dual_mode_position(feats[DIST_COL], feats[SLOPE_COL], K)
    held = pos.shift(1).fillna(0.0)
    r = np.log(bars["close"]).diff().fillna(0.0)
    chg = held.diff().fillna(held.abs()).abs()
    pnl = held * r - chg * (config.COST_PER_SIDE / bars["close"])
    sd = float(pnl.std())
    if sd == 0:
        return {"sharpe_bar": np.nan, "dsr": np.nan, "n_trials": config.TRIALS}
    sr = float(pnl.mean()) / sd
    return {"sharpe_bar": round(sr, 4),
            "dsr": round(E.deflated_sharpe(sr, len(pnl), max(config.TRIALS, 1)), 4),
            "n_trials": config.TRIALS}


# ----------------------------------------------------------------------- driver
def run(Ks=DEFAULT_KS, cost_mult=1.0, quiet=False):
    bars, feats, labels = load_frames()
    out = {}
    out["band"] = ev_by_distance_band(bars, feats, labels)
    out["grid"] = position_ev_grid(bars, feats, labels, Ks=Ks, cost_mult=cost_mult)
    grid = out["grid"]
    if len(grid):
        best = grid.sort_values("ev_net_bps", ascending=False).iloc[0]
        out["best"] = best.to_dict()
        out["controls"] = cell_controls(bars, feats, labels, float(best["K_atr"]),
                                        str(best["horizon"]), int(best["entry_hour"]),
                                        cost_mult=cost_mult)
        out["dsr"] = deflated_strategy_sharpe(bars, feats, K=float(best["K_atr"]))
    if not quiet:
        _report(out)
    return out


def _report(out):
    pd.set_option("display.width", 120)
    pd.set_option("display.max_rows", 60)
    print("=" * 96)
    print("STAGE 1 - EV of forward return by signed distance-from-EMA250 band (bps)")
    print("        hypothesis shape: tails fade (+ then -), middle follows sign(dist)")
    print(out["band"].pivot_table(index="dist_band", columns="horizon",
                                  values="mean_fwd_bps", sort=False).to_string())
    grid = out["grid"]
    print("\n" + "=" * 96)
    print(f"STAGE 2 - dual-mode position EV, {len(grid)} scored cells, "
          f"config.TRIALS now = {config.TRIALS}")
    if not len(grid):
        print("  no cell cleared min_trades")
        return
    print("  top 12 by net EV:")
    print(grid.sort_values("ev_net_bps", ascending=False).head(12).to_string(index=False))
    if "best" in out:
        b = out["best"]
        print(f"\n  best cell: K={b['K_atr']} ATR, horizon={b['horizon']}, "
              f"entry_hour={b['entry_hour']}HKT, n={b['n_trades']}, "
              f"EV_net={b['ev_net_bps']:.2f} bps")
        c = out["controls"]
        print(f"  inversion control EV_net = {c['inversion_ev_net_bps']} bps "
              f"(if this ~= the hypothesis EV, the near/far split is not the edge)")
        print(f"  placebo: real IC exceeds day-rotation p95? {c['placebo_exceeds_p95']} "
              f"| fold sign-consistency {c['fold_sign_consistency']} over {c['n_folds']} folds")
        print(f"  deflated Sharpe (all hours, K={b['K_atr']}): {out['dsr']}")
        bt = c["beta"]
        if len(bt):
            print("  trend-beta decomposition:")
            print(bt.to_string(index=False))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--Ks", type=str, default="",
                    help="comma list overriding the near/far cut sweep, e.g. 1.5,2,2.5")
    a = ap.parse_args()
    ks = tuple(float(x) for x in a.Ks.split(",")) if a.Ks else DEFAULT_KS
    run(Ks=ks, cost_mult=a.cost_mult)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
