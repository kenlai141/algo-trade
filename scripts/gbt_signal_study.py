"""GBT prior-level signal study (XAUUSD M5) — model, purged walk-forward, gates.

Spec: docs/superpowers/specs/2026-12-06-gbt-prior-level-signal-design.md

Hypothesis (§0): prior highs/lows are decision-relevant, and the interaction of a level being
taken with its context (compression, session, range width) carries EV no single feature expresses.
A gradient-boosted tree is the tool precisely because it can write "yesterday's high was just taken
AND the range was compressed AND it is London" as one split. The score is a forecast; the trade is
the known 3xATR(300) bracket from the continuation study, so the decision rule stays interpretable
and comparable to every prior result.

This module owns all scoring. This first increment is the model and the fold assembly:
feature-column selection (never take the parquet frame wholesale), a leak-proof per-fold fit, and
the purged walk-forward that turns folds into one out-of-fold score. The bracket trigger and the
§4 gate battery land in the next increment.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config              # noqa: E402
from alpharesearch import data as D            # noqa: E402
from alpharesearch import evaluation as E     # noqa: E402
from alpharesearch import features as F       # noqa: E402
from alpharesearch import signals as S        # noqa: E402
from asia_break_continuation_study import (    # noqa: E402
    add_atr300, fold_sign_consistency, deflated_strategy_sharpe)

# Spec §1 universal risk unit: 1R = 3 x ATR(300), frozen at the entry bar. Kept identical to
# the continuation study so EV and R-multiples stay directly comparable across hypotheses.
ATR_N = 300
RISK_ATR_MULT = 3.0
PRIMARY_K = 2.0
BRACKET_COLS = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "target_px", "exit_i",
                "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]

# Spec §3 y: label horizons on the M5 grid. 120m is not in config.HORIZONS, so the study
# declares its own and hands it to data.make_labels explicitly.
LABEL_HORIZONS = {"30m": 6, "60m": 12, "120m": 24}
K_GRID = (2.0, 3.0)

# Boosting hyperparameters are fixed, not searched (spec §3: "defaults plus early_stopping").
# early_stopping draws its validation subset from the TRAIN array only, so the test block never
# enters the stopping criterion; l2/min_samples_leaf lean on the conservative side because the
# label is a noisy multi-bar forward return, not a clean target.
MODEL_PARAMS = dict(
    loss="squared_error", learning_rate=0.05, max_iter=200, max_depth=4,
    min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
    validation_fraction=0.15, n_iter_no_change=10)


def select_feature_columns(columns, *, kept=None, specs=None) -> list[str]:
    """Registry columns only, in SPECS order, optionally narrowed to stationarity-kept ones.

    The cached features frame carries a non-registry `datetime` (spec §5); taking it wholesale
    would feed a timestamp to the model. Selection is the guard."""
    order = {c: i for i, c in enumerate(specs if specs is not None else F.SPECS)}
    cols = [c for c in columns if c in order]
    if kept is not None:
        k = set(kept)
        cols = [c for c in cols if c in k]
    return sorted(set(cols), key=lambda c: order[c])


def make_target(bars: pd.DataFrame, horizon: str = "60m") -> pd.Series:
    """Forward open->open log return over the M5 grid, same-day truncated (data.make_labels)."""
    if horizon not in LABEL_HORIZONS:
        raise ValueError(f"horizon must be one of {sorted(LABEL_HORIZONS)}, got {horizon!r}")
    return D.make_labels(bars, LABEL_HORIZONS)[f"label_{horizon}"]


def fit_predict_fold(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame,
                    *, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """Fit on the train window only; return (test predictions, train-window reference).

    The reference is the model's prediction over the training rows and is used downstream to
    standardise the out-of-fold score on train statistics only (spec §3). Because the estimator
    is fit exclusively on X_train/y_train, the test block cannot influence either output.

    Rows whose label is non-finite are dropped from the fit: make_labels truncates at the
    trading-day end, so a fold's train window legitimately carries a handful of undefined
    targets, and HistGradientBoostingRegressor tolerates NaN in X but requires a finite y. The
    reference is still predicted over the full train index, so downstream z-scoring stays
    positionally aligned with the fold's train positions.
    """
    model = HistGradientBoostingRegressor(random_state=seed, **MODEL_PARAMS)
    Xtr = X_train.to_numpy(dtype="float64")
    ytr = np.asarray(y_train, dtype="float64")
    fit_mask = np.isfinite(ytr)
    model.fit(Xtr[fit_mask], ytr[fit_mask])
    test = pd.Series(model.predict(X_test.to_numpy(dtype="float64")), index=X_test.index)
    ref = pd.Series(model.predict(Xtr), index=X_train.index)
    return test, ref


def model_folds(bars: pd.DataFrame, X: pd.DataFrame, y: pd.Series, *, seed: int = 0,
                n_folds: int | None = None, min_train_days: int | None = None,
                purge: int | None = None, embargo: int | None = None):
    """Yield (fold, test_pred, train_ref) over purged walk-forward splits.

    X and y must be row-aligned to `bars` (positions from purged_walk_forward index them
    positionally). Fold parameters are forwarded so callers (and tests) can shrink the split;
    None defers to config defaults."""
    kw = {k: v for k, v in (("n_folds", n_folds), ("min_train_days", min_train_days),
                            ("purge", purge), ("embargo", embargo)) if v is not None}
    for f in E.purged_walk_forward(bars["trading_day"], **kw):
        tr, te = f["train_pos"], f["test_pos"]
        test, ref = fit_predict_fold(X.iloc[tr], y.iloc[tr], X.iloc[te], seed=seed)
        yield f, test, ref


def cross_predict(bars: pd.DataFrame, X: pd.DataFrame, y: pd.Series, *, seed: int = 0,
                  **fold_kw) -> pd.Series:
    """Assemble one out-of-fold score, each fold standardised on its own train window.

    A bar is scored only in folds where it was never trained on; bars outside every test window
    (the initial burn-in) stay NaN. The z-score scale comes from the train reference predictions,
    never the test rows, so no out-of-sample statistic touches the standardisation."""
    score = pd.Series(np.nan, index=bars.index, name="score")
    for f, test, ref in model_folds(bars, X, y, seed=seed, **fold_kw):
        mu = float(ref.mean())
        sd = float(ref.std())
        z = (test - mu) / sd if np.isfinite(sd) and sd > 0 else pd.Series(0.0, index=test.index)
        score.iloc[f["test_pos"]] = z.to_numpy()
    return score


# ---------------------------------------------------------------- bracket trigger
def _day_end_index(bars: pd.DataFrame) -> np.ndarray:
    """Positional index of the LAST bar of each bar's own trading day (forced-flat anchor)."""
    day = bars["trading_day"].to_numpy()
    last: dict = {}
    for i, d in enumerate(day):
        last[d] = i
    return np.array([last[d] for d in day], dtype=np.int64)


def entries_from_score(score: pd.Series, thr_hi: float, thr_lo: float) -> pd.DataFrame:
    """Mark every bar whose score breaches a hurdle: long above thr_hi, short below thr_lo.

    A non-finite hurdle is disabled (+/-inf means that side never fires), so a calibration
    that found no profitable cut yields no entries rather than an invented level."""
    arr = np.asarray(score, dtype=float)
    rows = []
    for i, v in enumerate(arr):
        if not np.isfinite(v):
            continue
        if np.isfinite(thr_hi) and v >= thr_hi:
            rows.append({"decision_i": i, "side": 1.0})
        elif np.isfinite(thr_lo) and v <= thr_lo:
            rows.append({"decision_i": i, "side": -1.0})
    return pd.DataFrame(rows, columns=["decision_i", "side"])


def bracket_trades(bars: pd.DataFrame, entries: pd.DataFrame, *, k: float,
                   cost_mult: float = 1.0) -> pd.DataFrame:
    """Resolve each entry to one fixed-bracket round trip under the universal risk rule.

    1R = 3 x ATR(300) frozen at the entry bar; stop = entry -/+ 1R, target = entry +/- k*1R;
    stop checked before target on every bar (a spanning bar books the loss); entry at
    open[t+1] of the decision bar and only within the same trading day; no entry inside
    FLAT_BUFFER_BARS of day end; an unresolved bracket flats at that day's close. Trades never
    overlap - the walker is busy until the live position exits. Geometry mirrors
    walk_continuation_trades except the exit cap, which is the trading-day end here."""
    b = bars
    n = len(b)
    o, h, l, c = (b[col].to_numpy(float) for col in ("open", "high", "low", "close"))
    atr = b["atr300"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    day = b["trading_day"].to_numpy()
    cps = config.COST_PER_SIDE * cost_mult
    dend = _day_end_index(b)

    trades = []
    busy = -1
    for r in entries.itertuples():
        di = int(r.decision_i)
        side = float(r.side)
        ei = di + 1
        if ei <= busy or ei >= n:
            continue
        if day[ei] != day[di]:
            continue
        if bfe[ei] < config.FLAT_BUFFER_BARS:
            continue
        if not np.isfinite(atr[ei]):
            continue
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
        hi = int(dend[ei])
        exit_i = exit_px = reason = None
        for j in range(ei, hi + 1):
            if side > 0:
                if l[j] <= stop:
                    exit_i, exit_px, reason = j, min(stop, o[j]), "stop"
                elif h[j] >= target:
                    exit_i, exit_px, reason = j, target, "target"
            else:
                if h[j] >= stop:
                    exit_i, exit_px, reason = j, max(stop, o[j]), "stop"
                elif l[j] <= target:
                    exit_i, exit_px, reason = j, target, "target"
            if exit_i is not None:
                break
        if exit_i is None:
            exit_i, exit_px, reason = hi, c[hi], "flat_close"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk
        trades.append({"brk_i": di, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "target_px": target, "exit_i": exit_i,
                       "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
        busy = exit_i
    return pd.DataFrame(trades, columns=BRACKET_COLS)


def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    """Headline row for one scored variant. Empty -> n_trades=0, NaNs elsewhere."""
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "median_hold_bars": np.nan, "flat_share": np.nan}
    tgt = trades["exit_reason"] == "target"
    flat = trades["exit_reason"] == "flat_close"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "median_hold_bars": float(trades["hold_bars"].median()),
            "flat_share": round(float(flat.mean()), 3)}


def calibrate_hurdles(score: pd.Series, label: pd.Series, cost: float, *,
                      day: pd.Series | None = None, calib_end: int | None = None,
                      seed: int = 0, **kw) -> tuple[float, float]:
    """(upper, lower) hurdles from curve_threshold on the calibration slice only (spec §3).

    calib_end keeps the traded segment unseen: the cut is fitted on bars strictly before it.
    A side with no profitable cut returns +/-inf so it can never fire, not a fabricated level."""
    s, y = score, label
    if calib_end is not None:
        s = s.iloc[:calib_end]
        y = y.iloc[:calib_end]
        if day is not None:
            day = day.iloc[:calib_end]
    th, _ = S.curve_threshold(s, y, cost, region="upper", sign=1.0, day=day, seed=seed, **kw)
    tl, _ = S.curve_threshold(s, y, cost, region="lower", sign=-1.0, day=day, seed=seed, **kw)
    th = float(th) if np.isfinite(th) else np.inf
    tl = float(tl) if np.isfinite(tl) else -np.inf
    return th, tl


def book(bars: pd.DataFrame, X: pd.DataFrame, y: pd.Series, *, k: float,
         cost_mult: float = 1.0, seed: int = 0, invert: bool = False,
         shuffle: bool = False, fold_kw: dict | None = None,
         ct_kw: dict | None = None, count: bool = False) -> pd.DataFrame:
    """Out-of-sample bracket trades: per fold, calibrate hurdles on the TRAIN slice, trade
    the TEST bars only. invert mirrors the side (mode-inversion control); shuffle retrains
    on permuted targets (leakage null). Each is a distinct control, never a re-fit on test."""
    fold_kw = fold_kw or {}
    ct_kw = dict(ct_kw or {})
    price = float(np.nanmean(bars["close"].to_numpy(float)))
    cost = 2.0 * config.COST_PER_SIDE * cost_mult / price          # round turn, log-return units
    if shuffle:
        y = pd.Series(np.random.default_rng(seed).permuted(y.to_numpy()), index=y.index)

    parts = []
    for f, test, ref in model_folds(bars, X, y, seed=seed, **fold_kw):
        mu = float(ref.mean())
        sd = float(ref.std()) or 1.0
        tz = (ref - mu) / sd
        tez = (test - mu) / sd
        tr_pos = f["train_pos"]
        th, tl = calibrate_hurdles(tz, y.iloc[tr_pos], cost,
                                   day=bars["trading_day"].iloc[tr_pos], seed=seed, **ct_kw)
        ents = entries_from_score(tez, th, tl)
        if invert:
            ents["side"] = -ents["side"]
        if len(ents):
            ents["decision_i"] = f["test_pos"][ents["decision_i"].to_numpy()]
        parts.append(bracket_trades(bars, ents, k=k, cost_mult=cost_mult))
    trades = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=BRACKET_COLS)
    if count:
        config.TRIALS += 1
    return trades


def _load_cache_frames() -> pd.DataFrame:
    p = Path(config.CACHE_DIR)
    return pd.read_parquet(p / "bars.parquet").set_index("datetime").sort_index()


def _feature_matrix(bars: pd.DataFrame) -> pd.DataFrame:
    """Stationary features aligned to bars, columns intersected with SPECS (spec §5: never take
    the parquet frame wholesale). Cache when present, else recompute and gate in-memory."""
    p = Path(config.CACHE_DIR)
    stat_path = p / "features_stationary.parquet"
    rep_path = p / "stationarity.parquet"
    if stat_path.exists():
        feats = pd.read_parquet(stat_path)
        if "datetime" in feats.columns:
            feats = feats.set_index("datetime")
        feats = feats.sort_index().reindex(bars.index)
    else:
        import alpharesearch.stationarity as ST
        raw = F.build_features(bars)
        rep = ST.stationarity_report(raw, D.make_labels(bars)[f"label_{config.PRIMARY_HORIZON}"],
                                     window=config.ZSCORE_WINDOW)
        feats = ST.apply_selected(raw, rep, window=config.ZSCORE_WINDOW)
    kept = None
    if rep_path.exists():
        rep = pd.read_parquet(rep_path)
        kept = set(rep.loc[rep["kept"], "feature"])
    cols = select_feature_columns(feats.columns, kept=kept)
    return feats[cols]


def run(bars: pd.DataFrame | None = None, X: pd.DataFrame | None = None,
        y: pd.Series | None = None, *, horizon: str = "60m", cost_mult: float = 1.0,
        seed: int = 0, fold_kw: dict | None = None,
        ct_kw: dict | None = None) -> dict:
    """The §4 battery as a verdict dict. Nothing is tuned out-of-sample; a clean null is a
    valid outcome and the verdict is derived from the numbers, never typed."""
    if bars is None:
        bars = _load_cache_frames()
    if "atr300" not in bars.columns:
        bars = add_atr300(bars)
    if X is None:
        X = _feature_matrix(bars)
    if y is None:
        y = make_target(bars, horizon)

    grid, trades_by_k = [], {}
    for k in K_GRID:
        tr = book(bars, X, y, k=k, cost_mult=cost_mult, seed=seed,
                  fold_kw=fold_kw, ct_kw=ct_kw, count=True)
        trades_by_k[k] = tr
        grid.append(summarize(tr, tag=f"primary/k{k:g}"))
    grid = pd.DataFrame(grid)
    ptr = trades_by_k[PRIMARY_K]

    inv = summarize(book(bars, X, y, k=PRIMARY_K, cost_mult=cost_mult, seed=seed, invert=True,
                         fold_kw=fold_kw, ct_kw=ct_kw), tag="inversion")
    null = summarize(book(bars, X, y, k=PRIMARY_K, cost_mult=cost_mult, seed=seed, shuffle=True,
                          fold_kw=fold_kw, ct_kw=ct_kw), tag="shuffled_null")
    s2 = summarize(book(bars, X, y, k=PRIMARY_K, cost_mult=cost_mult * config.COST_STRESS_MULT,
                        seed=seed, fold_kw=fold_kw, ct_kw=ct_kw), tag="stress2x")
    controls = pd.DataFrame([grid.iloc[0].to_dict(), inv, null])

    wfrac, wfolds = fold_sign_consistency(bars, ptr)
    dsr = deflated_strategy_sharpe(ptr)

    def _gt(a, bb):
        return (a == a) and (bb == bb) and (a > bb)

    ev1 = grid.iloc[0]["ev_net_bps"]
    passed = bool(
        grid.iloc[0]["n_trades"] > 0
        and ev1 == ev1 and ev1 > 0
        and (s2["ev_net_bps"] == s2["ev_net_bps"] and s2["ev_net_bps"] > 0)
        and _gt(ev1, inv["ev_net_bps"])
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5))
    verdict = {"supported": passed, "fold_sign_consistency": wfrac, "n_folds": wfolds,
               "dsr": dsr, "ev_stressed_bps": s2["ev_net_bps"], "n_trials": config.TRIALS,
               "mode_inversion_bps": inv["ev_net_bps"], "shuffled_null_bps": null["ev_net_bps"]}
    return {"grid": grid, "controls": controls, "trades": ptr, "verdict": verdict}


# ------------------------------------------------------- EMA250 confirmatory control
EMA250_COLS = ("ema250_slope", "dist_ema_250_atr")


def _ev_by_k(res: pd.DataFrame) -> dict:
    """{k: ev_net_bps} for the primary grid rows, keyed off the `primary/kN` tag."""
    out = {}
    for _, row in res["grid"].iterrows():
        tag = str(row["tag"])
        if "k" in tag:
            out[float(tag.split("k")[-1])] = float(row["ev_net_bps"])
    return out


def ema250_confirm(bars=None, X=None, y=None, *, horizon: str = "60m", cost_mult: float = 1.0,
                   seed: int = 0, fold_kw: dict | None = None,
                   ct_kw: dict | None = None) -> dict:
    """Spec §4.2 EMA250 control, recast as an ablation now the cache carries both features.

    The rebuilt features_stationary includes ema250_slope + dist_ema_250_atr and they survived
    the stationarity gate, so the default X ALREADY contains them - the control cannot "add"
    them to a set lacking them. It instead answers the same question the spec posed (does the
    EMA250 trend filter flip any setup?) by fitting the primary battery three ways and diffing:
      with_all   - full feature set (baseline, includes EMA250)
      without_pair - both EMA250 columns dropped
      without_dist - only dist_ema_250_atr dropped (the specific feature the question names)
    A setup is 'flipped' when its net-EV sign, or the overall supported verdict, changes
    relative to with_all. Nothing is tuned out-of-sample; each is a distinct scored variant.
    """
    if bars is None:
        bars = _load_cache_frames()
    if "atr300" not in bars.columns:
        bars = add_atr300(bars)
    if X is None:
        X = _feature_matrix(bars)
    if y is None:
        y = make_target(bars, horizon)
    present = [c for c in EMA250_COLS if c in X.columns]
    if not present:
        raise RuntimeError(
            f"EMA250 columns {list(EMA250_COLS)} absent from X - feature-cache is stale; "
            "rerun scripts/build_cache.py --force first")
    common = dict(bars=bars, y=y, horizon=horizon, cost_mult=cost_mult, seed=seed,
                  fold_kw=fold_kw, ct_kw=ct_kw)

    def _drop(cols):
        return run(X=X.drop(columns=[c for c in cols if c in X.columns]), **common)

    with_all = run(X=X, **common)
    without_pair = _drop(present)
    without_dist = _drop(["dist_ema_250_atr"])

    base_ev = _ev_by_k(with_all)
    report = {"present": present, "with_all": with_all,
              "without_pair": without_pair, "without_dist": without_dist, "flips": []}
    for name, res in (("without_pair", without_pair), ("without_dist", without_dist)):
        cmp_ev = _ev_by_k(res)
        for k, ev in base_ev.items():
            other = cmp_ev.get(k, float("nan"))
            flipped = bool(ev == ev and other == other and (ev > 0) != (other > 0))
            report["flips"].append({"config": name, "k": k, "ev_with_bps": ev,
                                    "ev_without_bps": other, "sign_flip": flipped})
    report["supported"] = {c["name"]: c for c in (
        {"name": "with_all", "v": with_all["verdict"]["supported"],
         "dsr": with_all["verdict"]["dsr"]["dsr"]},
        {"name": "without_pair", "v": without_pair["verdict"]["supported"],
         "dsr": without_pair["verdict"]["dsr"]["dsr"]},
        {"name": "without_dist", "v": without_dist["verdict"]["supported"],
         "dsr": without_dist["verdict"]["dsr"]["dsr"]})}
    return report


def _print_confirm(rep: dict) -> None:
    print("=== GBT EMA250 confirmatory control (ablation) ===")
    print(f"EMA250 cols present in X: {rep['present']}")
    w = rep["with_all"]["grid"]
    print("\nWITH EMA250 (baseline):")
    print(w.to_string(index=False))
    for nm in ("without_pair", "without_dist"):
        print(f"\n{nm.replace('_', ' ').upper()}:")
        print(rep[nm]["grid"].to_string(index=False))
    print("\nverdicts (supported / DSR):")
    for nm, d in rep["supported"].items():
        print(f"  {nm:14s} supported={d['v']}  dsr={d['dsr']:.3f}")
    print("\nsetup sign-flips vs baseline (per k):")
    any_flip = False
    for f in rep["flips"]:
        print(f"  {f['config']:14s} k={f['k']:g}: with {f['ev_with_bps']:+6.2f}bps -> "
              f"without {f['ev_without_bps']:+6.2f}bps  {'FLIP' if f['sign_flip'] else 'same'}")
        any_flip = any_flip or f["sign_flip"]
    print("\nRESULT:", "dist_ema_250_atr FLIPS at least one setup" if any_flip else
          "no setup flips on removing the EMA250 columns (trend filter is not decisive)")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="GBT prior-level signal study runner")
    ap.add_argument("--horizon", default="60m", choices=sorted(LABEL_HORIZONS))
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema250-confirm", action="store_true",
                    help="run the EMA250 confirmatory ablation (with vs without the trend filter)")
    a = ap.parse_args()
    if a.ema250_confirm:
        rep = ema250_confirm(horizon=a.horizon, cost_mult=a.cost_mult, seed=a.seed)
        _print_confirm(rep)
        return 0
    res = run(horizon=a.horizon, cost_mult=a.cost_mult, seed=a.seed)
    print(res["grid"].to_string(index=False))
    print(res["controls"].to_string(index=False))
    print("verdict:", res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
