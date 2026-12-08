"""Entry-time regression (XAUUSD M5): learn the best low-vol entry time per setup.

Spec: docs/superpowers/specs/2026-12-08-entry-timing-regression-design.md
Plan: docs/superpowers/plans/2026-12-08-entry-timing-regression.md

One shared harness parameterized by five setups (H10/H11/H12/gbt/ema250). The regression
TARGET is the best entry offset (bars after the setup), labelled ex-post as
argmax_e [reward-only MFE_R(e) - lam*volpct(e)] with 1R = 3*ATR(300), day-end capped.
Reward-only means NO stop anywhere: every number bounds upside and is NOT a tradeable P&L.

Mirrors scripts/asia_break_continuation_study.py / gbt_signal_study.py: returns DataFrames
(not just prints) so a generated notebook renders the exact objects this checker used. Reuses
the repo's event producers, feature matrix, purged walk-forward and DSR/fold helpers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config                          # noqa: E402
from alpharesearch import features as F                    # noqa: E402
from alpharesearch import market_structure as M           # noqa: E402
from asia_break_continuation_study import (               # noqa: E402
    add_atr300, fold_sign_consistency, deflated_strategy_sharpe)
from asia_breakout_fade_study import (                     # noqa: E402
    load_frames, add_prev_day_levels, add_ema100, find_breakouts)
from gbt_signal_study import _feature_matrix, _day_end_index  # noqa: E402
from ema250_regime_study import dual_mode_position          # noqa: E402

# ---- universal constants (spec §1) --------------------------------------------
ATR_N = 300
RISK_ATR_MULT = 3.0
VOLPCT_WINDOW = 300
VOLPCT_FAST_ATR = 14
LAM_GRID = (0.0, 0.5, 1.0)
PRIMARY_LAM = 0.5
K_GRID = (2.0, 3.0)
PRIMARY_K = 2.0
ER_HI = 0.5                 # H10 pre-registered efficiency-ratio crossing (fixed, not tuned)
H10_VOL_MAX = 0.40          # H10 low-vol condition
STUDIES = ("h10", "h11", "h12", "gbt", "ema250")
# Trend/displacement columns the h10/ema250 adapters read off `bars` but bars.parquet omits; these
# are materialised from the feature registry in _attach_setup_features (not hand-recomputed).
SETUP_FEATURE_COLS = ("efficiency_ratio_288", "dist_ema_250_atr", "ema250_slope")


# --------------------------------------------------------------------- volpct
def add_entry_volpct(bars: pd.DataFrame, *, fast: int = VOLPCT_FAST_ATR,
                     win: int = VOLPCT_WINDOW) -> pd.DataFrame:
    """Add atr300 (risk unit), and `volpct` = the TRAILING percentile rank of the fast ATR
    within its own last `win` values (pandas rolling.rank, pct=True). High volpct = expansion,
    low volpct = compression. Strictly trailing -> no future bar leaks into a bar's own
    percentile; the first win-1 values are NaN (warm-up)."""
    out = bars.copy()
    if "atr300" not in out.columns:
        out["atr300"] = M.atr(out, ATR_N)
    atrf = M.atr(out, fast)
    out["volpct"] = atrf.rolling(win, min_periods=win).rank(pct=True)
    return out


# --------------------------------------------------------------- entry-time label
def _day_start_index(bars):
    """Positional index of the FIRST bar of each bar's own trading day."""
    day = bars["trading_day"].to_numpy()
    first = {}
    for i, d in enumerate(day):
        if d not in first:
            first[d] = i
    return np.array([first[d] for d in day], dtype=np.int64)


def _suffix_extremes(high, low, day_start, day_end):
    """Vectorised running max of `high` / running min of `low` over exactly the slice
    [day_start..day_end], so reward-only MFE from entry e (no stop) is O(1) and never reads a bar
    past the day end."""
    smax_h = np.full(day_end + 1, np.nan)
    smin_l = np.full(day_end + 1, np.nan)
    hs = high[day_start:day_end + 1]
    ls = low[day_start:day_end + 1]
    smax_h[day_start:day_end + 1] = np.maximum.accumulate(hs[::-1])[::-1]
    smin_l[day_start:day_end + 1] = np.minimum.accumulate(ls[::-1])[::-1]
    return smax_h, smin_l


def label_best_entry(bars, events, *, lam, atr_col="atr300", vol_col="volpct"):
    """Add best_offset / oracle_mfe_r / oracle_volpct / best_entry per event (spec §2).

    Candidate entries e = setup_i+1 .. day_end with bar_from_end[e] >= FLAT_BUFFER_BARS and finite
    atr/vol/open. Reward-only MFE (in 1R = 3*atr[e] units) = (suffix_max_high[e]-open[e])/risk
    (long) or (open[e]-suffix_min_low[e])/risk (short), floored at 0. Objective J(e) =
    MFE_R(e) - lam*volpct[e]. best_entry = argmax J; ties broken EARLIEST bar (per plan Task 2 a
    later bar reaching the same high loses to the earliest -- offset is what we regress). Empty
    candidate set -> event dropped."""
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    atr = bars[atr_col].to_numpy(float)
    vol = bars[vol_col].to_numpy(float)
    bfe = bars["bar_from_end"].to_numpy()
    dend = _day_end_index(bars)
    dstrt = _day_start_index(bars)
    rows = []
    cache = {}
    for r in events.itertuples():
        si = int(r.setup_i)
        side = float(r.side)
        de = int(dend[si])
        if de not in cache:
            cache[de] = _suffix_extremes(h, l, int(dstrt[si]), de)
        smax_h, smin_l = cache[de]
        best = None  # (entry, J, mfe, vol)
        for e in range(si + 1, de + 1):
            if bfe[e] < config.FLAT_BUFFER_BARS:
                continue
            if not (np.isfinite(atr[e]) and np.isfinite(vol[e]) and np.isfinite(o[e])):
                continue
            risk = RISK_ATR_MULT * atr[e]
            if risk <= 0:
                continue
            raw = (smax_h[e] - o[e]) if side > 0 else (o[e] - smin_l[e])
            mfe = max(0.0, raw / risk)
            J = mfe - lam * vol[e]
            if best is None or J > best[1] + 1e-12:   # strict > keeps the EARLIEST argmax
                best = (e, J, mfe, vol[e])
        if best is None:
            continue
        e, J, mfe, v = best
        rows.append({"day": r.day, "setup_i": si, "side": side,
                     "strength": getattr(r, "strength", np.nan), "best_entry": e,
                     "best_offset": float(e - si), "oracle_mfe_r": mfe, "oracle_volpct": v})
    return pd.DataFrame(rows, columns=["day", "setup_i", "side", "strength", "best_entry",
                                       "best_offset", "oracle_mfe_r", "oracle_volpct"])


# --------------------------------------------------------------- setup adapters
def _dedup_first_run(events):
    """One event per (day, side): keep the EARLIEST setup_i in that day/side (the head of the
    crossing run). Overlapping setups make best_offset ambiguous, so runs collapse here."""
    if not len(events):
        return events[["day", "setup_i", "side", "strength"]]
    ev = events.sort_values(["day", "side", "setup_i"]).drop_duplicates(
        ["day", "side"], keep="first").reset_index(drop=True)
    return ev[["day", "setup_i", "side", "strength"]]


def _break_events(bars, *, session):
    """Prior-day-level break events. Reuses find_breakouts (whose `side` is the FADE side); flip
    to the continuation side, the tradable direction for both gbt and H11. Returns [day, setup_i,
    side, strength]."""
    bk = find_breakouts(bars, session=session)
    rows = [{"day": r.day, "setup_i": int(r.brk_i), "side": -float(r.side),
             "strength": 1.0} for r in bk.itertuples()]
    return _dedup_first_run(pd.DataFrame(
        rows, columns=["day", "setup_i", "side", "strength"]))


def adapter_gbt(bars):
    """Prior-level break, ANY session (the level event that motivated the GBT study). We use the
    raw break, NOT the GBT model's own output, so entry timing is not fed a second learned signal."""
    return _break_events(bars, session="all")


def adapter_h11(bars):
    """H11 prior-day-range break restricted to the Asia session (continuation)."""
    return _break_events(bars, session="asia")


def adapter_ema250(bars):
    """Bars where the dual-mode position first turns non-zero (run heads); side = position sign."""
    pos = dual_mode_position(bars["dist_ema_250_atr"], bars["ema250_slope"], K=2.0).to_numpy(float)
    day = bars["trading_day"].to_numpy()
    rows = []
    for i in range(1, len(pos)):
        if pos[i] != 0 and pos[i - 1] == 0:
            rows.append({"day": day[i], "setup_i": i, "side": float(np.sign(pos[i])),
                         "strength": 1.0})
    return _dedup_first_run(pd.DataFrame(
        rows, columns=["day", "setup_i", "side", "strength"]))


def adapter_h10(bars):
    """H10: first bar (per day/side) whose efficiency_ratio_288 crosses up through ER_HI while
    volpct < H10_VOL_MAX (low-vol trend onset). side = short-horizon trend sign."""
    er = bars["efficiency_ratio_288"].to_numpy(float)
    vol = bars["volpct"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    day = bars["trading_day"].to_numpy()
    side_t = np.sign(pd.Series(c).diff(config.HORIZONS["60m"]).to_numpy())
    rows = []
    for i in range(290, len(c)):
        crossed = (np.isfinite(er[i - 1]) and er[i - 1] < ER_HI
                   and np.isfinite(er[i]) and er[i] >= ER_HI)   # true cross-up through ER_HI
        if crossed and np.isfinite(vol[i]) and vol[i] < H10_VOL_MAX and side_t[i] != 0:
            rows.append({"day": day[i], "setup_i": i, "side": float(side_t[i]),
                         "strength": float(er[i])})
    return _dedup_first_run(pd.DataFrame(
        rows, columns=["day", "setup_i", "side", "strength"]))


def adapter_h12(bars):
    """H12 see-saw (discrete rule, spec §7d): first ny_am bar per day; fade the Asia-session move
    -> side = -sign(Asia last-close minus Asia first-close). Asia is NOT adjacent to NY in the
    session map (London sits between), so anchor on the day's own Asia extremes, not the bar
    before NY. One event per day."""
    day = bars["trading_day"].to_numpy()
    sess = bars["session"].astype(str).to_numpy()
    c = bars["close"].to_numpy(float)
    first_asia, last_asia = {}, {}
    for i in range(len(c)):
        if sess[i] == "asia":
            first_asia.setdefault(day[i], c[i])
            last_asia[day[i]] = c[i]
    rows = []
    for i in range(1, len(c)):
        if sess[i] == "ny_am" and sess[i - 1] != "ny_am" and day[i] in first_asia:
            s = -np.sign(last_asia[day[i]] - first_asia[day[i]])
            if s != 0:
                rows.append({"day": day[i], "setup_i": i, "side": float(s), "strength": 1.0})
    ev = pd.DataFrame(rows, columns=["day", "setup_i", "side", "strength"])
    return ev.drop_duplicates("day", keep="first").reset_index(drop=True) if len(ev) else ev


ADAPTERS = {"gbt": adapter_gbt, "h11": adapter_h11, "ema250": adapter_ema250,
            "h10": adapter_h10, "h12": adapter_h12}


# --------------------------------------------------------- leak-safe matrix
CONTEXT_COLS = ["ctx_volpct", "ctx_hour", "ctx_bars_from_open", "ctx_side", "ctx_strength"]


def build_matrix(bars, feats, events):
    """X rows = events; features read at the SETUP bar position only (row si, plus context from
    bars.iloc[si]) -> NO lookahead. y = best_offset. pos = setup bar position (fold membership).

    feats is any frame aligned to bars (row i = bar i); only its registry columns (in F.SPECS) are
    taken, and each row is indexed positionally at si, so a value can only ever reflect data <= si.
    """
    day = bars["trading_day"]
    bfo = day.groupby(day.values).cumcount().to_numpy()
    fcols = [c for c in feats.columns if c in set(F.SPECS)]
    base = feats[fcols].reindex(bars.index).to_numpy(float)
    vol = bars["volpct"].to_numpy(float)
    hr = bars["hour"].to_numpy(float)
    rows, ys, pos = [], [], []
    for r in events.itertuples():
        si = int(r.setup_i)
        strength = getattr(r, "strength", 0.0)
        strength = float(strength) if strength == strength else 0.0
        ctx = np.array([vol[si], hr[si], bfo[si], float(r.side), strength], dtype=float)
        rows.append(np.concatenate([base[si], ctx]))
        ys.append(float(r.best_offset))
        pos.append(si)
    X = pd.DataFrame(rows, columns=fcols + CONTEXT_COLS)
    X["setup_i"] = pos
    y = pd.Series(ys, name="best_offset")
    return X, y, np.asarray(pos, dtype=int)


# ----------------------------------------------------- purged walk-forward model

def _event_folds(ev_day, n_folds, min_train_days, purge=0, embargo=0):
    """Expanding walk-forward split on EVENT trading-days, disjoint by construction. This is a
    purpose-built splitter (not evaluation.purged_walk_forward) because that helper enforces a
    >=1000-train / >=200-test BAR floor that never fires on sparse per-event rows. `purge` drops
    train days before the boundary and `embargo` skips test days after it, both counted in DAYS
    here (the natural atomic unit for events)."""
    days = np.unique(np.asarray(ev_day))
    n = len(days)
    usable = n - min_train_days
    if usable < 1:
        return
    fold_len = max(1, usable // n_folds)
    for f in range(n_folds):
        tr_end = min(min_train_days + f * fold_len, n - 1)
        te_end = min(min_train_days + (f + 1) * fold_len, n)
        if f == n_folds - 1:
            te_end = n
        tr_stop = max(0, tr_end - purge)
        te_start = min(n, tr_end + embargo)
        if te_end <= te_start:
            continue
        train_days = days[:tr_stop]
        test_days = days[te_start:te_end]
        if len(test_days) == 0:
            continue
        tr_mask = np.isin(ev_day, train_days) if len(train_days) else np.zeros(len(ev_day), bool)
        te_mask = np.isin(ev_day, test_days)
        yield {"fold": f, "train_pos": np.where(tr_mask)[0], "test_pos": np.where(te_mask)[0],
               "train_days": list(train_days), "test_days": list(test_days),
               "n_test": int(te_mask.sum())}


def _make_models(seed):
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               Ridge(alpha=1.0)),
        "hgb": HistGradientBoostingRegressor(random_state=seed, max_depth=4, learning_rate=0.05,
                                             max_iter=150, min_samples_leaf=50,
                                             l2_regularization=1.0),
    }


def walk_forward_models(ev_day, X, y, *, seed=0, n_folds=None, min_train_days=None,
                        purge=None, embargo=None):
    """Return (pred_offset Series aligned to events, list of fold dicts). Ridge + HistGradientBoosting
    are each fit only on train events and averaged into one out-of-sample offset stream. Events in
    no test window (the burn-in) stay NaN. Both models are counted as trials by run()."""
    n_folds = config.N_FOLDS if n_folds is None else n_folds
    min_train_days = config.MIN_TRAIN_DAYS if min_train_days is None else min_train_days
    purge = 0 if purge is None else purge
    embargo = 0 if embargo is None else embargo
    feats = X.drop(columns=["setup_i"])
    pred = pd.Series(np.nan, index=feats.index, dtype=float)
    done = []
    for f in _event_folds(np.asarray(ev_day), n_folds, min_train_days, purge, embargo):
        tr, te = f["train_pos"], f["test_pos"]
        if len(tr) < 5 or len(te) < 1:
            continue
        Xtr, ytr, Xte = feats.iloc[tr], y.iloc[tr], feats.iloc[te]
        keep = [cc for cc in Xtr.columns if np.isfinite(Xtr[cc].to_numpy(float)).any()]
        Xtr, Xte = Xtr[keep], Xte[keep]
        preds, errs = [], []
        for mname, mdl in _make_models(seed).items():
            try:
                mdl.fit(Xtr, ytr)
                preds.append(pd.Series(mdl.predict(Xte), index=Xte.index, dtype=float))
            except (ValueError, np.linalg.LinAlgError) as exc:  # a data fault, NOT a null result
                errs.append(f"{mname}: {exc!r}")
        if not preds:
            raise RuntimeError(f"entry-timing fold {f['fold']} fit failed for every model: {errs}")
        comb = sum(preds) / len(preds)
        pred.loc[comb.index] = comb.to_numpy()
        done.append({"fold": f["fold"], "train_days": f["train_days"],
                     "test_days": f["test_days"], "n_test": int(len(te)),
                     "n_models_fit": len(preds), "model_errors": errs})
    return pred, done


# ------------------------------------------- Task 6: reward-only (no-stop) comparator walker
def reward_only_trades(bars, events, offsets, *, k, cost_mult=1.0):
    """Walk each event as a REWARD-ONLY trade: enter at open[setup_i + round(offset)] (clipped to
    the legal window setup_i+1..day_end), then hold with NO STOP until the first touch of a k*1R
    target (1R = RISK_ATR_MULT*atr300[entry]); else exit flat at the day-end close. This is the
    upside-ceiling comparator for the entry-timing study — it deliberately ignores every adverse
    excursion a real bracket would stop out of, so ret_net/r_multiple are NOT tradeable P&L.

    offsets is an array aligned to events (post-dedup position). Returns one row per TRADEABLE event
    with columns shaped so fold_sign_consistency (entry_i, ret_net) and deflated_strategy_sharpe
    (ret_net) work directly: [setup_i, entry_i, side, entry_px, exit_i, exit_px, exit_reason,
    hold_bars, mfe_r, entry_volpct, ret_net, r_multiple]. Non-tradeable events (illegal entry,
    non-finite atr/open, or risk<=0) are dropped."""
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    atr = bars["atr300"].to_numpy(float)
    vol = bars["volpct"].to_numpy(float)
    bfe = bars["bar_from_end"].to_numpy()
    dend = _day_end_index(bars)
    cps = config.COST_PER_SIDE * cost_mult
    evl = events.reset_index(drop=True)
    rows = []
    for n, r in enumerate(evl.itertuples()):
        si = int(r.setup_i)
        side = float(r.side)
        de = int(dend[si])
        off = float(offsets[n])
        if not np.isfinite(off):               # burn-in events have no predicted entry -> non-tradeable
            continue
        e = si + int(round(off))
        e = max(si + 1, min(e, de))
        if e > de or bfe[e] < config.FLAT_BUFFER_BARS or not np.isfinite(atr[e]) \
                or not np.isfinite(o[e]):
            continue
        risk = RISK_ATR_MULT * atr[e]
        if risk <= 0:
            continue
        fill = o[e]
        target = fill + side * k * risk
        exit_i = exit_px = reason = None
        for j in range(e, de + 1):                       # NO stop: only the favourable touch counts
            hit = h[j] >= target if side > 0 else l[j] <= target
            if hit:
                exit_i, exit_px, reason = j, target, "target"
                break
        if exit_i is None:
            exit_i, exit_px, reason = de, c[de], "flat_close"
        mx = float(np.max(h[e:de + 1])) if side > 0 else float(np.min(l[e:de + 1]))
        mfe_r = max(0.0, ((mx - fill) if side > 0 else (fill - mx)) / risk)
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        rows.append({"setup_i": si, "entry_i": e, "side": side, "entry_px": fill,
                     "exit_i": exit_i, "exit_px": float(exit_px), "exit_reason": reason,
                     "hold_bars": exit_i - e, "mfe_r": mfe_r, "entry_volpct": float(vol[e]),
                     "ret_net": gross - cost,
                     "r_multiple": (side * (exit_px - fill) - 2 * cps) / risk})
    return pd.DataFrame(rows, columns=["setup_i", "entry_i", "side", "entry_px", "exit_i",
                                       "exit_px", "exit_reason", "hold_bars", "mfe_r",
                                       "entry_volpct", "ret_net", "r_multiple"])


# ------------------------------------------------- Task 7: comparators table
def _sum_row(tr, name):
    """One summary row for a reward-only trade set (all numbers upside-only, NOT tradeable P&L).
    reach_2R/3R are the fraction of events whose reward-only MFE reached >=2R/>=3R; ev_net_bps is
    the mean log-return net of round-turn cost, in basis points; mean_entry_volpct tests whether a
    strategy entered at LOWER volatility than the placebo (a timing-quality signal)."""
    if not len(tr):
        return {"comparator": name, "n": 0, "mean_MFE_R": np.nan, "reach_2R": np.nan,
                "reach_3R": np.nan, "ev_net_bps": np.nan, "mean_entry_volpct": np.nan}
    return {"comparator": name, "n": int(len(tr)),
            "mean_MFE_R": round(float(tr["mfe_r"].mean()), 3),
            "reach_2R": round(float((tr["mfe_r"] >= 2.0).mean()), 3),
            "reach_3R": round(float((tr["mfe_r"] >= 3.0).mean()), 3),
            "ev_net_bps": round(float(tr["ret_net"].mean()) * 1e4, 2),
            "mean_entry_volpct": round(float(tr["entry_volpct"].mean()), 3)}


def comparators(bars, events, pred_offset, *, k=PRIMARY_K, cost_mult=1.0, seed=0):
    """Four entry-timing comparators on the SAME labeled events, all walked reward-only (no stop,
    day-end capped) at the given target multiple k:
      * predicted   - the model's out-of-sample offset; run() supplies fixed offset 1 for the
                      burn-in events that got no OOS prediction, so all four comparators are walked
                      on the SAME event population (a conservative blend that pulls predicted toward
                      fixed, never the reverse);
      * fixed_naive - always enter at setup+1 (the no-skill baseline a trader would default to);
      * oracle      - the ex-post argmax offset (upper bound, uses future info -> not tradeable);
      * random      - uniform integer in each event's legal window (seeded placebo).
    The study's null hypothesis (spec §0) is predicted ~= fixed_naive ~= random; oracle is shown
    only to bound how much timing headroom even exists."""
    ev = events.reset_index(drop=True)
    dend = _day_end_index(bars)
    out = [
        _sum_row(reward_only_trades(bars, ev, np.asarray(pred_offset, float)[:len(ev)],
                                     k=k, cost_mult=cost_mult), "predicted"),
        _sum_row(reward_only_trades(bars, ev, np.ones(len(ev)), k=k, cost_mult=cost_mult),
                 "fixed_naive"),
        _sum_row(reward_only_trades(bars, ev, ev["best_offset"].to_numpy(float), k=k,
                                     cost_mult=cost_mult), "oracle"),
    ]
    rng = np.random.default_rng(seed)
    rnd = np.array([rng.integers(1, max(2, int(dend[int(s)]) - int(s))) for s in ev["setup_i"]],
                   dtype=float)
    out.append(_sum_row(reward_only_trades(bars, ev, rnd, k=k, cost_mult=cost_mult), "random"))
    return pd.DataFrame(out)


# ------------------------------------------------- Task 8: orchestration + verdict
def _attach_setup_features(bars):
    """The h10 and ema250 adapters read trend/displacement columns (efficiency_ratio_288,
    dist_ema_250_atr, ema250_slope) straight off `bars`, but bars.parquet stores only OHLC + session
    ordinals. Compute them from the canonical feature registry (F.build_features) and attach -- the
    same move ema250_regime_study.load_frames makes. Only MISSING columns are built, so a caller that
    already supplies them (e.g. a test fixture) is left untouched and never re-runs the engine."""
    out = bars.copy()
    missing = [c for c in SETUP_FEATURE_COLS if c not in out.columns]
    if missing:
        feats = F.build_features(out)
        for col in missing:
            out[col] = feats[col].reindex(out.index).to_numpy(float)
    return out


def _load_bars():
    """Real-cache bars decorated with the risk/level features and the adapter trend columns. Kept
    separate from run() so tests can inject a synthetic frame via the bars= kwarg."""
    return _attach_setup_features(add_atr300(add_ema100(add_prev_day_levels(load_frames()))))


def _label_diag(labeled):
    """Label-population diagnostics: how many events survived, the spread of the best offset, and
    (crucially) the Spearman of offset vs the entry volpct — a near-zero corr foreshadows the
    expected null (spec §7a: the ex-post argmax is close to unpredictable)."""
    if not len(labeled):
        return pd.DataFrame()
    corr = (labeled["best_offset"].corr(labeled["oracle_volpct"], method="spearman")
            if len(labeled) > 2 else np.nan)
    return pd.DataFrame([{"n_events": int(len(labeled)),
                          "mean_best_offset": round(float(labeled["best_offset"].mean()), 2),
                          "median_best_offset": float(labeled["best_offset"].median()),
                          "corr_offset_volpct": round(float(corr), 3) if corr == corr else np.nan,
                          "mean_oracle_mfe_r": round(float(labeled["oracle_mfe_r"].mean()), 3)}])


def _model_metrics(y, pred, folds):
    """Out-of-sample regression quality on the events that actually got a prediction (burn-in NaN
    rows excluded): MAE and Spearman of predicted vs labelled offset, plus fold/model-fail counts
    so a consistently-failing model is visible rather than silently averaged away."""
    m = pred.dropna()
    n_fails = int(sum(len(f.get("model_errors", [])) for f in folds))
    if len(m) < 3:
        return pd.DataFrame([{"n_scored": int(len(m)), "mae": np.nan, "spearman": np.nan,
                              "n_folds": len(folds), "model_fails": n_fails}])
    idx = m.index
    return pd.DataFrame([{"n_scored": int(len(idx)),
                          "mae": round(float((y[idx] - m).abs().mean()), 3),
                          "spearman": round(float(spearmanr(m, y[idx]).statistic), 3),
                          "n_folds": len(folds), "model_fails": n_fails}])


def _verdict(comp, dsr, wfrac, n_folds, lam, trials):
    """Derive `supported` from the five repo gates (spec §5). A strict AND of many conditions, so on
    a random walk it is False -- the pre-registered, publishable NULL (spec §0). NaN-safe: every
    comparison fails on NaN, and row-membership uses `is not None` (never a Series truth test)."""
    def row(name):
        m = comp[comp["comparator"] == name]
        return m.iloc[0] if len(m) else None

    def gt(a, b):                                   # strict, NaN-safe greater-than
        return (a == a) and (b == b) and (a > b)
    p, fx, rd = row("predicted"), row("fixed_naive"), row("random")
    dsr_v = dsr.get("dsr", np.nan) if isinstance(dsr, dict) else np.nan
    fx_ev = fx["ev_net_bps"] if fx is not None else np.nan
    rd_ev = rd["ev_net_bps"] if rd is not None else np.nan
    rd_vol = rd["mean_entry_volpct"] if rd is not None else np.nan
    supported = bool(
        p is not None and p["n"] >= 20
        and gt(p["ev_net_bps"], fx_ev)              # beats the no-skill fixed entry
        and gt(p["ev_net_bps"], rd_ev)              # beats the random placebo
        and gt(p["ev_net_bps"], 0.0)                # positive net EV
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr_v == dsr_v and dsr_v > 0.5)        # deflated Sharpe gate
        and rd is not None and gt(rd_vol, p["mean_entry_volpct"]))   # enters at LOWER volatility
    return {"supported": supported, "lam": lam, "fold_sign_consistency": wfrac,
            "n_folds": n_folds, "dsr": dsr, "n_trials": trials}


def run(study, lam=PRIMARY_LAM, cost_mult=1.0, *, bars=None, fold_kw=None, seed=0):
    """Full per-study experiment (spec §5). Label -> leak-safe matrix -> purged walk-forward ->
    four comparators -> fold-DSR gates -> derived verdict. Null-framed: supported is COMPUTED, and
    a clean null (learned timing ~= fixed ~= random) is the expected, publishable outcome.

    TRIALS accounting (spec §7e): +1 for the label objective (this lam arm), +2 for the Ridge and
    HGB heads -- both scored even though their OOS predictions are averaged into one stream. The
    cost-stress pass (2x cost) is a robustness gate, not a new trial."""
    if bars is None:
        bars = _load_bars()
    bars = add_entry_volpct(bars)
    events = ADAPTERS[study](bars)
    labeled = label_best_entry(bars, events, lam=lam)
    config.TRIALS += 1                       # the label objective (lam arm) is a scored variant
    if len(labeled) < 20:
        return {"study": study, "lam": lam, "label_diag": _label_diag(labeled),
                "model_metrics": pd.DataFrame(), "comparators": pd.DataFrame(),
                "trades": pd.DataFrame(),
                "verdict": {"supported": False, "reason": "insufficient events (<20)",
                            "n_events": int(len(labeled)), "lam": lam}}
    feats = _feature_matrix(bars)
    X, y, pos = build_matrix(bars, feats, labeled)
    pred, folds = walk_forward_models(bars["trading_day"].to_numpy()[pos], X, y,
                                      seed=seed, **(fold_kw or {}))
    pred_off = pred.fillna(1.0).to_numpy(float)          # burn-in -> fixed entry offset 1
    comp = comparators(bars, labeled, pred_off, k=PRIMARY_K, cost_mult=cost_mult, seed=seed)
    p_trades = reward_only_trades(bars, labeled, pred_off, k=PRIMARY_K, cost_mult=cost_mult)
    p_tr_stress = reward_only_trades(bars, labeled, pred_off, k=PRIMARY_K,
                                     cost_mult=cost_mult * config.COST_STRESS_MULT)
    config.TRIALS += 2                        # count ridge + hgb BEFORE DSR so it deflates honestly
    wfrac, n_folds = fold_sign_consistency(bars, p_trades)
    dsr = deflated_strategy_sharpe(p_trades)
    dsr["ev_stressed_bps"] = (round(float(p_tr_stress["ret_net"].mean()) * 1e4, 2)
                              if len(p_tr_stress) else np.nan)
    v = _verdict(comp, dsr, wfrac, n_folds, lam, config.TRIALS)
    stress = dsr.get("ev_stressed_bps", np.nan)
    if not (stress == stress and stress > 0):          # cost-stress gate (spec §5 gate 2)
        v["supported"] = False
    v["model_fails"] = int(sum(len(f.get("model_errors", [])) for f in folds))
    return {"study": study, "lam": lam, "label_diag": _label_diag(labeled),
            "model_metrics": _model_metrics(y, pred, folds), "comparators": comp,
            "trades": p_trades, "verdict": v}


# ------------------------------------------------- Task 9: CLI + report printer
def _build_parser():
    """argparse front-end. `--study` runs one setup, `--all` runs all five; both share `--lam`
    (label penalty) and `--cost-mult`. Neither flag -> all studies (a safe default for a report)."""
    import argparse
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--study", choices=STUDIES, help="single setup to score")
    ap.add_argument("--all", action="store_true", help="run all five setups")
    ap.add_argument("--lam", type=float, default=PRIMARY_LAM, help="vol-penalty on the label objective")
    ap.add_argument("--cost-mult", type=float, default=1.0, help="round-turn cost multiplier")
    return ap


def _report(outs):
    """Print each study's label diagnostics, OOS model metrics and the four-comparator table, then
    the derived verdict. The header restates the reward-only caveat so a printed report can never be
    mistaken for tradeable P&L."""
    pd.set_option("display.width", 130)
    for o in outs:
        print("=" * 100)
        print(f"ENTRY-TIME REGRESSION: {o['study']}  lam={o['lam']:g}  "
              f"(reward-only, NO stop -- upside ceiling, not P&L)")
        print("=" * 100)
        for sec in ("label_diag", "model_metrics", "comparators"):
            df = o.get(sec)
            if df is not None and len(df):
                print(f"\n[{sec}]")
                print(df.to_string(index=False))
        print(f"\nVERDICT: supported = {o['verdict'].get('supported')}  {o['verdict']}")


def main(argv=None):
    a = _build_parser().parse_args(argv)
    names = STUDIES if a.all or not a.study else (a.study,)
    _report([run(s, lam=a.lam, cost_mult=a.cost_mult) for s in names])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
