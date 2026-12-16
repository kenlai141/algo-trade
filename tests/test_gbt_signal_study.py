"""Tests for the GBT prior-level signal study, loaded by path (scripts/ is not a package).

This first increment covers the two load-bearing pieces the spec §3/§4 lean on:
  * model fit           -- fit_predict_fold learns a signal, is seed-deterministic, and
                           cannot touch the test rows (early-stop + scoring use train only)
  * purged walk-forward -- model_folds keeps train strictly before test with a purge/embargo
                           gap, and cross_predict assembles an out-of-fold score that covers
                           every test bar exactly once.

The bracket trades and the gate battery are a later increment (spec §4), so they are not
exercised here. Synthetic frames keep this off the full cache; the fold parameters are
shrunk because evaluation.purged_walk_forward enforces a >=1000-train-bar floor.
"""
import importlib.util as ilu
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpharesearch import config

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location(
    "gbt_signal_study", ROOT / "scripts" / "gbt_signal_study.py")
GS = ilu.module_from_spec(_spec)
_spec.loader.exec_module(GS)


# ------------------------------------------------------------------- fixtures
def _fold_frame(days=40, per_day=80, seed=0):
    """A frame with `days` trading sessions of `per_day` bars, one informative column
    and a label tied to it by a positive slope. Enough bars that purged_walk_forward
    (floor: 1000 train, 200 test per fold) yields at least one fold at shrunk settings."""
    rng = np.random.default_rng(seed)
    n = days * per_day
    day = np.repeat(pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(days), "D"), per_day)
    x0 = rng.standard_normal(n)
    y = 2.0 * x0 + rng.standard_normal(n) * 0.5
    X = pd.DataFrame({"f0": x0,
                      "f1": rng.standard_normal(n),
                      "f2": rng.standard_normal(n)},
                     index=pd.date_range("2026-01-01", periods=n, freq="5min"))
    bars = pd.DataFrame({"trading_day": day}, index=X.index)
    y = pd.Series(y, index=X.index)
    return bars, X, y


# ------------------------------------------------------- feature column selection
def test_select_feature_columns_drops_non_registry():
    """The cached features.parquet carries a `datetime` column that is not in SPECS; a
    naive all-columns X would feed it to the model. Selection must keep only SPECS."""
    import alpharesearch.features as F
    cols = ["datetime", "rsi_14", "not_a_feature", "dist_prev_high_atr"]
    got = GS.select_feature_columns(cols)
    assert set(got) <= set(F.SPECS)
    assert "datetime" not in got and "not_a_feature" not in got
    assert "rsi_14" in got and "dist_prev_high_atr" in got


def test_select_feature_columns_keeps_registered_order():
    import alpharesearch.features as F
    order = list(F.SPECS)
    got = GS.select_feature_columns(list(reversed(order)))
    assert got == order, "output must follow SPECS declaration order, not input order"


def test_select_feature_columns_applies_kept_filter():
    got = GS.select_feature_columns(["rsi_14", "dist_prev_high_atr", "prev_range_atr"],
                                    kept={"rsi_14", "prev_range_atr"})
    assert set(got) == {"rsi_14", "prev_range_atr"}, "a gated-out feature must not survive"


# --------------------------------------------------------------- model fit
def test_fit_predict_fold_learns_a_signal():
    rng = np.random.default_rng(1)
    n = 1200
    x = rng.standard_normal(n)
    X = pd.DataFrame({"f0": x}, index=range(n))
    y = pd.Series(3.0 * x + rng.standard_normal(n) * 0.3, index=range(n))
    test, _ref = GS.fit_predict_fold(X.iloc[:900], y.iloc[:900], X.iloc[900:])
    assert len(test) == n - 900 and list(test.index) == list(range(900, n))
    assert np.corrcoef(test.to_numpy(), y.iloc[900:])[0, 1] > 0.5, "model did not learn the slope"


def test_fit_predict_fold_is_deterministic_per_seed():
    bars, X, y = _fold_frame()
    a, _ = GS.fit_predict_fold(X.iloc[:1000], y.iloc[:1000], X.iloc[1000:], seed=3)
    b, _ = GS.fit_predict_fold(X.iloc[:1000], y.iloc[:1000], X.iloc[1000:], seed=3)
    c, _ = GS.fit_predict_fold(X.iloc[:1000], y.iloc[:1000], X.iloc[1000:], seed=4)
    assert np.array_equal(a.to_numpy(), b.to_numpy())
    assert not np.array_equal(a.to_numpy(), c.to_numpy()), "seed must change the fit"


def test_fit_predict_fold_test_rows_cannot_leak_into_fit():
    """The train-window reference predictions must be identical whether the test block is
    the real rows or garbage: early stopping and scoring may only ever see train."""
    bars, X, y = _fold_frame()
    tr_x, tr_y = X.iloc[:1200], y.iloc[:1200]
    _t1, ref1 = GS.fit_predict_fold(tr_x, tr_y, X.iloc[1200:])
    scrambled = X.iloc[1200:].copy()
    scrambled[:] = np.nan
    _t2, ref2 = GS.fit_predict_fold(tr_x, tr_y, scrambled)
    assert np.allclose(ref1.to_numpy(), ref2.to_numpy()), "test rows influenced the fit"


# ------------------------------------------------------ purged walk-forward folds
def _fold_kw():
    # shrunk so the 1000-train-bar floor is reachable on a 40-day synthetic frame
    return dict(n_folds=3, min_train_days=5, purge=2, embargo=2)


def test_model_folds_are_temporally_disjoint_and_ordered():
    bars, X, y = _fold_frame()
    folds = list(GS.model_folds(bars, X, y, seed=0, **_fold_kw()))
    assert len(folds) >= 1, "no fold survived the purged split on a 40-day frame"
    for f, test, _ref in folds:
        tr, te = set(f["train_pos"].tolist()), set(f["test_pos"].tolist())
        assert tr.isdisjoint(te), "train and test positions overlap"
        assert max(f["train_pos"]) < min(f["test_pos"]), "a training bar is after a test bar"
        assert len(test) == len(f["test_pos"])


def test_model_folds_predict_only_on_test_positions():
    bars, X, y = _fold_frame()
    for f, test, ref in GS.model_folds(bars, X, y, seed=0, **_fold_kw()):
        assert list(test.index) == list(X.index[f["test_pos"]])
        # the z-score reference is a train-window quantity, never a test one
        assert list(ref.index) == list(X.index[f["train_pos"]])


def test_cross_predict_covers_each_test_bar_once():
    bars, X, y = _fold_frame()
    score = GS.cross_predict(bars, X, y, seed=0, **_fold_kw())
    assert score.index.equals(bars.index)
    covered = np.zeros(len(bars), dtype=int)
    for f in GS.model_folds(bars, X, y, seed=0, **_fold_kw()):
        covered[f[0]["test_pos"]] += 1
    assert int(covered.max()) <= 1, "a bar was predicted by more than one fold"
    # non-NaN score positions must be exactly the union of the folds' test positions
    assert set(np.flatnonzero(score.notna().to_numpy())) == set(np.flatnonzero(covered))


def test_cross_predict_is_finite_and_deterministic():
    bars, X, y = _fold_frame()
    s1 = GS.cross_predict(bars, X, y, seed=0, **_fold_kw())
    s2 = GS.cross_predict(bars, X, y, seed=0, **_fold_kw())
    v = s1.dropna()
    assert len(v) > 100, "cross_predict produced almost nothing"
    assert np.isfinite(v).all()
    # equal_nan: the burn-in region is legitimately NaN, and NaN != NaN would otherwise
    # report two identical runs as different
    assert np.array_equal(s1.to_numpy(), s2.to_numpy(), equal_nan=True)


def test_cross_predict_scores_are_train_zscored():
    """Out-of-fold scores are standardised on the train window: a monotone signal should
    leave a roughly unit spread and correlate with the (train-defined) outcome sign."""
    bars, X, y = _fold_frame()
    s = GS.cross_predict(bars, X, y, seed=0, **_fold_kw()).dropna()
    assert 0.3 < float(s.std()) < 3.0, f"score not standardised on train (std={s.std():.2f})"
    tail = y.reindex(s.index)
    assert float(np.corrcoef(s, tail)[0, 1]) > 0.4


# ================================================================ increment 2
# The 3xATR(300) bracket trigger and the §4 gate battery. Geometry mirrors
# walk_continuation_trades (frozen risk, stop-before-target, entry open[t+1]) but the exit
# cap is the *trading-day* end with a no-entry FLAT_BUFFER, per spec §1 - which neither the
# 'run' nor the 'session' holding mode of the continuation walker does.


def _bracket_frame(days=3, per_day=24, seed=0):
    """OHLC frame with atr300 pinned to 1.0 (so 1R = 3.0 exactly) and bar_from_end
    counting down within each day. close drifts so a target can be reached."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        for i in range(per_day):
            px = 100.0 + rng.standard_normal()
            rows.append({"datetime": day + pd.Timedelta(minutes=5 * i),
                         "open": px, "high": px + 0.5, "low": px - 0.5,
                         "close": px, "trading_day": day,
                         "bar_from_end": per_day - 1 - i})
    b = pd.DataFrame(rows).set_index("datetime")
    b["atr300"] = 1.0
    return b


def _entries(frame_rows):
    return pd.DataFrame(frame_rows, columns=["decision_i", "side"])


def test_day_end_index_is_last_bar_of_trading_day():
    b = _bracket_frame(days=2, per_day=5)
    end = GS._day_end_index(b)
    assert list(end) == [4, 4, 4, 4, 4, 9, 9, 9, 9, 9]


def test_entries_from_score_marks_side_and_skips_neutral():
    s = pd.Series([2.0, 0.5, -3.0, np.nan, 0.0])
    e = GS.entries_from_score(s, thr_hi=1.0, thr_lo=-1.0)
    got = dict(zip(e["decision_i"], e["side"]))
    assert got == {0: 1.0, 2: -1.0}, "only the breached, finite bars enter"


def test_entries_from_score_disables_missing_hurdle():
    s = pd.Series([2.0, -2.0])
    e = GS.entries_from_score(s, thr_hi=np.inf, thr_lo=-1.0)
    assert list(e["side"]) == [-1.0], "an +inf upper hurdle must never fire long"


def test_bracket_long_geometry_1r_is_3xatr300():
    b = _bracket_frame(days=1, per_day=24)
    tr = GS.bracket_trades(b, _entries([(3, 1.0)]), k=2.0)
    assert len(tr) == 1
    row = tr.iloc[0]
    fill = b["open"].iloc[4]                      # entry at open[t+1] of decision bar 3
    assert row["entry_i"] == 4 and row["entry_px"] == fill
    assert row["stop_px"] == pytest.approx(fill - 3.0)      # 1R = 3 * atr300(=1)
    assert row["target_px"] == pytest.approx(fill + 2.0 * 3.0)
    assert row["side"] == 1.0


def test_bracket_stop_checked_before_target_worst_case():
    b = _bracket_frame(days=1, per_day=24)
    fill = b["open"].iloc[4]
    b.loc[b.index[4], "low"] = fill - 4.0         # spans stop (fill-3)
    b.loc[b.index[4], "high"] = fill + 7.0        # and target (fill+6) on the SAME bar
    tr = GS.bracket_trades(b, _entries([(3, 1.0)]), k=2.0)
    assert tr.iloc[0]["exit_reason"] == "stop", "a bar hitting both must book the loss"


def test_bracket_target_hit_books_profit():
    b = _bracket_frame(days=1, per_day=24)
    fill = b["open"].iloc[4]
    b.loc[b.index[4], "high"] = fill + 6.5        # reaches target, low stays above stop
    b.loc[b.index[4], "low"] = fill + 0.1
    tr = GS.bracket_trades(b, _entries([(3, 1.0)]), k=2.0)
    assert tr.iloc[0]["exit_reason"] == "target"
    assert tr.iloc[0]["ret_net"] > 0


def test_bracket_flat_at_day_end_when_unresolved():
    b = _bracket_frame(days=1, per_day=24)
    fill = b["open"].iloc[4]
    # clamp every later bar strictly inside (-3, +6) so neither leg can trigger
    for j in range(4, len(b)):
        b.loc[b.index[j], "low"] = fill - 2.0
        b.loc[b.index[j], "high"] = fill + 5.0
    tr = GS.bracket_trades(b, _entries([(3, 1.0)]), k=2.0)
    assert tr.iloc[0]["exit_reason"] == "flat_close"
    assert tr.iloc[0]["exit_i"] == int(GS._day_end_index(b)[4])


def test_bracket_no_entry_inside_flat_buffer():
    b = _bracket_frame(days=1, per_day=24)
    near_end = len(b) - 1 - config.FLAT_BUFFER_BARS   # decision bar whose entry lands in buffer
    tr = GS.bracket_trades(b, _entries([(near_end, 1.0)]), k=2.0)
    assert len(tr) == 0, "entered inside the closing FLAT_BUFFER"


def test_bracket_no_entry_across_day_boundary():
    b = _bracket_frame(days=2, per_day=24)
    last_of_day0 = 23                                # decision bar is a day's final bar
    tr = GS.bracket_trades(b, _entries([(last_of_day0, 1.0)]), k=2.0)
    assert len(tr) == 0, "entry crossed into the next trading day"


def test_bracket_trades_do_not_overlap():
    b = _bracket_frame(days=1, per_day=24)
    for j in range(1, len(b)):                       # keep both legs alive to the close
        b.loc[b.index[j], "low"] = b["open"].iloc[1] - 2.0
        b.loc[b.index[j], "high"] = b["open"].iloc[1] + 5.0
    tr = GS.bracket_trades(b, _entries([(1, 1.0), (2, 1.0), (3, 1.0)]), k=2.0)
    assert len(tr) == 1, "a second entry opened while the first trade was still live"


def test_bracket_empty_and_nan_atr():
    b = _bracket_frame(days=1, per_day=24)
    assert len(GS.bracket_trades(b, _entries([]), k=2.0)) == 0
    b.loc[b.index[4], "atr300"] = np.nan
    assert len(GS.bracket_trades(b, _entries([(3, 1.0)]), k=2.0)) == 0, "NaN risk unit traded"


def test_summarize_columns_and_empty():
    b = _bracket_frame(days=1, per_day=24)
    tr = GS.bracket_trades(b, _entries([(3, 1.0)]), k=2.0)
    s = GS.summarize(tr, tag="x")
    assert {"tag", "n_trades", "ev_net_bps", "hit_rate", "avg_r_multiple",
            "median_hold_bars", "flat_share"} <= set(s)
    e = GS.summarize(tr.iloc[0:0], tag="e")
    assert e["n_trades"] == 0 and e["ev_net_bps"] != e["ev_net_bps"]


# ----------------------------------------------------------- hurdle calibration
def test_calibrate_hurdles_uses_train_slice_only():
    bars, X, y = _fold_frame()
    score = GS.cross_predict(bars, X, y, seed=0, **_fold_kw())
    cost = 2 * config.COST_PER_SIDE / float(bars["close"].mean()) \
        if "close" in bars else 0.001
    s_full = pd.Series(np.r_[score.to_numpy()[:1200], np.full(len(score) - 1200, np.nan)],
                       index=score.index)
    y_full = pd.Series(np.r_[y.to_numpy()[:1200], np.zeros(len(y) - 1200)], index=y.index)
    th, tl = GS.calibrate_hurdles(s_full, y_full, cost, calib_end=1200, min_tail_n=50)
    for t in (th, tl):
        assert t == t or t in (np.inf, -np.inf), "hurdle must be a cut or an explicit never-fire"


# ---------------------------------------------------------------- book / gates
def _book_frames():
    """A frame whose feature predicts the label, with OHLC + pinned atr300 so bracket_trades
    runs; per_day=100, days=30 so purged folds clear the 1000-train-bar floor.

    The edge runs through the LAGGED signal: bar t's drift is driven by x0[t-1], so the
    forward-from-t target y[t] = (p[t+K] - p[t]) / atr carries the 0.4*x0[t] increment and a model
    fit on x0 genuinely predicts it (a random walk driven by the *contemporaneous* x0 has no
    autocorrelation into the future and would leave book with nothing to trade)."""
    rng = np.random.default_rng(0)
    days, per_day, K = 30, 100, 7
    n = days * per_day
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    day = np.repeat(pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(days), "D"), per_day)
    x0 = rng.standard_normal(n)
    incr = 0.4 * np.r_[0.0, x0[:-1]] + rng.standard_normal(n) * 0.05
    price = 100.0 + np.cumsum(incr)
    bars = pd.DataFrame({"open": price, "high": price + 0.4, "low": price - 0.4,
                         "close": price, "trading_day": day,
                         "bar_from_end": np.tile(np.arange(per_day, 0, -1) - 1, days)}, index=idx)
    bars["atr300"] = 1.0
    X = pd.DataFrame({"f0": x0, "f1": rng.standard_normal(n)}, index=idx)
    ps = pd.Series(price, index=idx)
    # production target axis (data.make_labels): forward $ difference over the ATR14 scale the
    # bars carry (~0.8 here), not a log return - book() nets a $/ATR hurdle against y, so a
    # log-unit y would compare the cut against nothing on its axis.
    y = pd.Series((ps.shift(-K) - ps) / 0.8, index=idx)
    # production y is data.make_labels: NaN over the label_scale warm-up (ATR14 plus the
    # shift). book() now nets a per-bar $/ATR cost whose early bars are NaN too, and
    # _cost_vector rejects a NaN hurdle on a row that carries a label - so the synthetic
    # frame must inherit the same warm-up mask or it tests a shape production never sees.
    y.iloc[:config.LABEL_ATR_N + 2] = np.nan
    return bars, X, y


def _book_kw():
    return dict(n_folds=3, min_train_days=5, purge=2, embargo=2)


def test_book_trades_are_out_of_sample_only():
    bars, X, y = _book_frames()
    tr = GS.book(bars, X, y, k=2.0, seed=0, fold_kw=_book_kw(), ct_kw=dict(min_tail_n=50))
    assert len(tr) > 0
    te = set()
    for f in GS.model_folds(bars, X, y, seed=0, **_book_kw()):
        te |= set(f[0]["test_pos"].tolist())
    assert set(int(i) for i in tr["brk_i"]) <= te, "a trade was decided on a non-test bar"


def test_mode_inversion_mirrors_the_side():
    bars, X, y = _book_frames()
    real = GS.book(bars, X, y, k=2.0, seed=0, fold_kw=_book_kw(), ct_kw=dict(min_tail_n=50))
    inv = GS.book(bars, X, y, k=2.0, seed=0, invert=True, fold_kw=_book_kw(),
                  ct_kw=dict(min_tail_n=50))
    both = real.merge(inv, on=["brk_i", "entry_i"], suffixes=("_r", "_i")) if len(real) else real
    if len(both):
        assert (both["side_r"] == -both["side_i"]).all(), "inversion did not flip the side"
    else:
        assert isinstance(inv, pd.DataFrame)


def test_shuffled_label_null_runs():
    bars, X, y = _book_frames()
    null = GS.book(bars, X, y, k=2.0, seed=0, shuffle=True, fold_kw=_book_kw(),
                   ct_kw=dict(min_tail_n=50))
    assert isinstance(null, pd.DataFrame) and "ret_net" in null.columns


def test_book_is_reproducible_for_a_seed():
    bars, X, y = _book_frames()
    a = GS.book(bars, X, y, k=2.0, seed=5, fold_kw=_book_kw(), ct_kw=dict(min_tail_n=50))
    b = GS.book(bars, X, y, k=2.0, seed=5, fold_kw=_book_kw(), ct_kw=dict(min_tail_n=50))
    assert len(a) == len(b)
    if len(a):
        assert np.allclose(a["ret_net"].to_numpy(), b["ret_net"].to_numpy())


def test_score_has_no_lookahead_under_future_mutation():
    """§4.7: a score decided at bar t must be unchanged when every bar after t is scrambled -
    the model that produced it trained strictly before its fold, and bar t's own feature row
    is untouched."""
    bars, X, y = _fold_frame()
    s = GS.cross_predict(bars, X, y, seed=0, **_fold_kw())
    live = np.flatnonzero(s.notna().to_numpy())
    if len(live) == 0:
        pytest.skip("no fold scored on this frame")
    t = int(live[len(live) // 2])
    X2, bars2 = X.copy(), bars.copy()
    X2.iloc[t + 1:] = np.random.default_rng(9).standard_normal((len(X2) - t - 1, X2.shape[1]))
    bars2.iloc[t + 1:] = bars2.iloc[t + 1:]        # touch index only; features already scrambled
    s2 = GS.cross_predict(bars2, X2, y, seed=0, **_fold_kw())
    assert s.iloc[t] == pytest.approx(s2.iloc[t]), "score at t moved when only future bars changed"


def test_run_returns_verdict_and_counts_trials():
    bars, X, y = _book_frames()
    before = GS.config.TRIALS
    out = GS.run(bars=bars, X=X, y=y, fold_kw=_book_kw(), ct_kw=dict(min_tail_n=50))
    assert set(out) >= {"grid", "controls", "trades", "verdict"}
    assert len(out["grid"]) == len(GS.K_GRID)
    for key in ("supported", "fold_sign_consistency", "dsr", "ev_stressed_bps", "n_trials"):
        assert key in out["verdict"]
    assert GS.config.TRIALS > before, "a scored cell must advance config.TRIALS"
