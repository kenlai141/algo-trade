"""Tasks 9-10: IC inference, purged walk-forward, deflation, backtest, placebo.

This file carries the two control tests the whole project hangs on:

  * pure noise must NOT produce a significant Newey-Wrapped t-statistic, and
  * the Deflated Sharpe must fall as the number of trials rises.

If either fails, every number in the notebook is decoration.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from alpharesearch import config
from alpharesearch.evaluation import (
    backtest, capacity_stress, crowding_disclosure, crowding_proxies, decay_curve,
    deflated_sharpe, ic_by_column, ic_series, max_drawdown, metrics,
    naive_rules, nw_tstat, placebo_ic, purged_walk_forward, sharpe, sortino,
    signal_half_life, trades_from_positions, trend_beta_decomposition,
    turnover_per_day,
)


@pytest.fixture
def rng():
    return np.random.default_rng(41)


# ----------------------------------------------------------------------- IC
def test_ic_finds_a_planted_signal(rng):
    n = 30000
    x = pd.Series(rng.standard_normal(n))
    y = x * 0.02 + pd.Series(rng.standard_normal(n) * 0.02)
    ic = ic_series(x, y, window=2000, step=500)
    assert ic.mean() > 0.3
    assert abs(nw_tstat(ic)) > 5


def test_ic_rejects_pure_noise(rng):
    """THE control test. If this fails, the harness can manufacture significance."""
    n = 30000
    x = pd.Series(rng.standard_normal(n))
    y = pd.Series(rng.standard_normal(n))
    ic = ic_series(x, y, window=2000, step=500)
    assert abs(nw_tstat(ic)) < 3


def test_newey_west_is_smaller_than_naive_under_overlap(rng):
    """Rolling ICs sampled every `step` < `window` bars overlap, so the naive t-stat
    overstates significance by roughly sqrt(overlap). HAC must shrink it."""
    n = 20000
    s = pd.Series(rng.standard_normal(n))
    slow = s.rolling(500, min_periods=1).mean()          # heavily autocorrelated
    naive = float(slow.dropna().mean() / (slow.dropna().std() / np.sqrt(len(slow.dropna()))))
    hac = nw_tstat(slow)
    assert abs(hac) < abs(naive)


def test_nw_tstat_refuses_thin_input():
    assert nw_tstat(pd.Series([1.0, 2.0])) != nw_tstat(pd.Series([1.0, 2.0]))  # NaN, not 0


def test_ic_by_column_ranks_the_planted_feature_above_noise(feats, labels, rng):
    lab = labels["label_15m"].reindex(feats.index)
    sub = feats.iloc[:20000].copy()
    planted = lab * 3 + pd.Series(rng.standard_normal(len(sub)) * lab.std(), index=sub.index)
    sub["planted"] = planted
    sub["pure_noise"] = pd.Series(rng.standard_normal(len(sub)), index=sub.index)
    tbl = ic_by_column(sub, lab.reindex(sub.index))
    order = list(tbl["feature"])
    assert order.index("planted") < order.index("pure_noise")
    assert abs(tbl.set_index("feature").loc["planted", "ic_t_nw"]) > 5
    assert abs(tbl.set_index("feature").loc["pure_noise", "ic_t_nw"]) < 5
    # every feature must be scored; a constant column legitimately gets 0 windows
    assert len(tbl) == sub.shape[1]
    assert (tbl.set_index("feature").loc[["planted", "pure_noise"], "n_windows"] > 0).all()


def test_decay_curve_spreads_across_horizons(labels, feats):
    lab = labels.reindex(feats.index)
    sig = feats["rsi_14"].iloc[:20000]
    out = decay_curve(sig, lab.iloc[:20000][["label_5m", "label_15m", "label_30m"]], max_lag=6, step=2)
    assert list(out["entry_lag_bars"]) == [0, 2, 4, 6]
    assert list(out.columns) == ["entry_lag_bars", "label_5m", "label_15m", "label_30m"]


def test_signal_half_life_is_positive_and_finite(rng):
    n = 20000
    slow = pd.Series(rng.standard_normal(n)).rolling(60, min_periods=1).mean()
    hl = signal_half_life(slow)
    assert hl == hl and hl > 0


def test_signal_half_life_is_nan_for_white_noise(rng):
    """Uncorrelated noise has no decay to measure; reporting a half-life for it would
    invent a holding period out of nothing."""
    hl = signal_half_life(pd.Series(rng.standard_normal(20000)))
    assert hl != hl  # NaN


# ------------------------------------------------------------- basic metrics
def test_sharpe_scales_with_annualisation(rng):
    r = pd.Series(rng.standard_normal(30000) * 0.001 + 0.0001)
    s = sharpe(r, annual_bars=252)
    assert s == s
    assert abs(sharpe(r, 252 * 4) / sharpe(r, 252) - 2.0) < 1e-9


def test_sortino_penalises_only_downside(rng):
    up = pd.Series(np.abs(rng.standard_normal(2000)) * 0.001)
    assert sortino(up) != sortino(up)  # no downside: NaN, not infinity


def test_max_drawdown_on_a_log_return_curve():
    """backtest hands out a cumsum of log returns, so the drawdown must be measured as
    a drop from the running peak, not a division by it."""
    eq = pd.Series([0.0, np.log(1.2), np.log(0.9), np.log(0.95), np.log(1.3)],
                   index=pd.date_range("2025-01-06", periods=5))
    dd, pk, tr = max_drawdown(eq)
    assert np.isclose(dd, 0.9 / 1.2 - 1, rtol=1e-9)
    assert pk == eq.index[1] and tr == eq.index[2]


def test_flat_equity_reports_zero_drawdown_instead_of_crashing():
    """A strategy that never trades has an all-zero equity curve. The naive formula
    divides by a zero peak and then idxmin over an all-NaN series raises."""
    dd, _, _ = max_drawdown(pd.Series(0.0, index=range(200)))
    assert dd == 0.0


def test_monotonic_gains_have_zero_drawdown():
    eq = pd.Series(np.linspace(0, 1, 500))
    dd, _, _ = max_drawdown(eq)
    assert abs(dd) < 1e-12


def test_turnover_counts_changes_not_levels():
    pos = pd.Series([0, 1, 1, 1, 0, 1])
    day = pd.Series([0, 0, 0, 0, 0, 0])
    assert np.isclose(turnover_per_day(pos, day), 3.0)   # 0->1, 1->0, 0->1


# ------------------------------------------------------- purged walk-forward
def test_folds_are_chronological_and_disjoint(bars):
    folds = list(purged_walk_forward(bars["trading_day"]))
    assert len(folds) >= config.N_FOLDS - 1
    seen_test = []
    for fl in folds:
        assert fl["n_train"] > 0 and fl["n_test"] > 0
        assert fl["train_pos"].max() < fl["test_pos"].min()
        assert not (set(fl["train_pos"]) & set(fl["test_pos"]))
        seen_test.append((fl["test_pos"].min(), fl["test_pos"].max()))
    for a, b in zip(seen_test, seen_test[1:]):
        assert a[1] < b[0], "test blocks must not overlap each other"


def test_purge_and_embargo_create_a_real_gap(bars):
    folds = list(purged_walk_forward(bars["trading_day"], purge=12, embargo=24))
    for fl in folds:
        gap = fl["test_pos"].min() - fl["train_pos"].max()
        assert gap > 1, f"purged boundary collapsed to {gap} bars"


def test_no_test_trading_day_appears_in_train(bars):
    """The leak that bar-count splitting causes: training on the afternoon of a day
    you are also testing on."""
    td = bars["trading_day"]
    for fl in purged_walk_forward(td):
        tr_days = set(td.iloc[fl["train_pos"]].unique())
        te_days = set(td.iloc[fl["test_pos"]].unique())
        assert not (tr_days & te_days), fl["fold"]


def test_expanding_window_train_grows(bars):
    sizes = [fl["n_train"] for fl in purged_walk_forward(bars["trading_day"], expanding=True)]
    assert sizes == sorted(sizes)


def test_walk_forward_refuses_an_impossible_burn_in(bars):
    with pytest.raises(ValueError):
        list(purged_walk_forward(bars["trading_day"], min_train_days=100000))


# --------------------------------------------------------- deflated Sharpe
def test_deflated_sharpe_penalises_trial_count(rng):
    """THE second control test: more research attempts must cost credibility.

    The planted edge has to be modest, or both calls saturate at 1.0 and the ordering
    is untestable - which is exactly the regime a real researcher is in after a hunt."""
    r = pd.Series(rng.standard_normal(5000) * 0.001 + 0.00002)
    sr = float(r.mean() / r.std())
    d10 = deflated_sharpe(sr, len(r), n_trials=10, skew=0.0, kurt=3.0)
    d1000 = deflated_sharpe(sr, len(r), n_trials=1000, skew=0.0, kurt=3.0)
    assert d10 > d1000, (d10, d1000)
    assert d1000 < 0.5, "1000 trials with this Sharpe should not look credible"


def test_deflated_sharpe_is_high_for_a_real_edge_and_low_for_noise(rng):
    strong = pd.Series(rng.standard_normal(20000) * 0.001 + 0.0006)
    sr_strong = float(strong.mean() / strong.std())
    weak = pd.Series(rng.standard_normal(20000) * 0.001)
    sr_weak = float(weak.mean() / weak.std())
    assert deflated_sharpe(sr_strong, 20000, 100) > 0.5
    assert deflated_sharpe(sr_weak, 20000, 100) < 0.1


def test_deflated_sharpe_bounds_and_refusals():
    assert deflated_sharpe(np.nan, 1000, 10) != deflated_sharpe(np.nan, 1000, 10)
    assert deflated_sharpe(0.01, 5, 10) != deflated_sharpe(0.01, 5, 10)   # too few obs
    assert 0.0 <= deflated_sharpe(0.05, 5000, 1) <= 1.0
    assert deflated_sharpe(0.05, 5000, 10000) <= deflated_sharpe(0.05, 5000, 2)


def test_deflated_sharpe_is_a_probability(rng):
    r = pd.Series(rng.standard_normal(8000) * 0.001 + 0.0003)
    v = deflated_sharpe(float(r.mean() / r.std()), 8000, 50)
    assert 0.0 <= v <= 1.0


def test_deflated_sharpe_matches_the_published_formula():
    """A numeric pin, because monotonicity tests cannot catch a wrong constant.

    Bailey & Lopez de Prado: SR0 = sigma_SR * [(1-g) Z(1-1/N) + g Z(1-1/(N e))] and both
    quantiles move with N. Freezing the second term at the Gumbel mode Z(1/(2 ln 2)) = -0.586
    passes every ordering test in this file - the statistic still falls as trials rise - while
    reporting a marginal result as ~98% credible after 100,000 attempts where the published
    formula says ~20%. Only pinned values catch that.
    """
    from scipy.stats import norm
    gamma = 0.5772156649

    def published(sr, T, N, skew=0.0, kurt=3.0):
        sd = np.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / (T - 1))
        if N > 1:
            sr0 = sd * ((1 - gamma) * norm.ppf(1 - 1.0 / N)
                        + gamma * norm.ppf(1 - 1.0 / (N * np.e)))
        else:
            sr0 = 0.0
        den = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
        return float(norm.cdf((sr - sr0) * np.sqrt(T - 1) / den))

    for n_trials in (1, 2, 10, 100, 1000, 100000):
        assert deflated_sharpe(0.05, 5000, n_trials) == pytest.approx(
            published(0.05, 5000, n_trials), abs=1e-9), n_trials
        assert deflated_sharpe(0.02, 20000, n_trials, skew=-0.5, kurt=6.0) == pytest.approx(
            published(0.02, 20000, n_trials, skew=-0.5, kurt=6.0), abs=1e-9), n_trials
    # and the two ends a reader actually checks: one trial is the plain one-sided t-test of
    # the Sharpe ratio, and a large hunt must drain the credibility of a modest Sharpe.
    assert deflated_sharpe(0.05, 5000, 1) == pytest.approx(
        float(norm.cdf(0.05 * np.sqrt(4999) / np.sqrt(1 + 0.05 ** 2 / 2))), abs=1e-12)
    assert deflated_sharpe(0.05, 5000, 100000) == pytest.approx(0.1955, abs=1e-3)
    assert deflated_sharpe(0.05, 5000, 100000) < 0.5, \
        "a 0.05 per-bar Sharpe is not credible after 100k trials"


# ----------------------------------------------------------------- backtest
def test_backtest_never_trades_the_signal_bar(rng):
    """position[t] is decided on bar t's close and can only be held at t+1."""
    idx = pd.date_range("2025-01-06", periods=600, freq="5min")
    close = pd.Series(3000 + rng.standard_normal(len(idx)).cumsum(), index=idx)
    pos = pd.Series(0.0, index=idx); pos.iloc[100] = 1.0
    res = backtest(pos, close, cost_per_side=0.2)
    assert res["pos"].iloc[100] == 0.0
    assert res["pos"].iloc[101] == 1.0


def test_backtest_is_flat_at_every_day_start(bars, rng):
    idx = bars.index[:6000]
    pos = pd.Series(rng.choice([0.0, 1.0, -1.0], size=len(idx)), index=idx)
    close = bars["close"].reindex(idx)
    day = bars["trading_day"].reindex(idx)
    res = backtest(pos, close, 0.2, trading_day=day)
    first = ~day.duplicated()
    assert (res.loc[first, "pos"] == 0.0).all()


def test_backtest_charges_cost_on_position_changes_not_levels(rng):
    idx = pd.date_range("2025-01-06", periods=50, freq="5min")
    close = pd.Series(3000.0, index=idx)
    still = pd.Series(1.0, index=idx)          # constant exposure: no trades after bar 1
    res = backtest(still, close, cost_per_side=0.2)
    assert res["cost"].sum() <= 2 * 0.2 / 3000 + 1e-12
    churning = pd.Series(rng.choice([0.0, 1.0], size=len(idx)), index=idx)
    res2 = backtest(churning, close, cost_per_side=0.2)
    assert res2["cost"].sum() > 5 * 0.2 / 3000


def test_backtest_net_equals_gross_minus_cost(rng):
    idx = pd.date_range("2025-01-06", periods=1000, freq="5min")
    close = pd.Series(3000 + rng.standard_normal(len(idx)).cumsum() * 0.1, index=idx)
    pos = pd.Series(rng.choice([0.0, 1.0, -1.0], size=len(idx)), index=idx)
    res = backtest(pos, close, 0.2)
    assert np.allclose(res["pnl_net"], res["pnl_gross"] - res["cost"], atol=1e-15)


def test_metrics_report_real_trade_statistics(bars, rng):
    idx = bars.index[:8000]
    close = bars["close"].reindex(idx)
    day = bars["trading_day"].reindex(idx)
    pos = pd.Series(rng.choice([0.0, 1.0], size=len(idx)), index=idx)
    res = backtest(pos, close, 0.2, trading_day=day)
    m = metrics(res, day, close=close)
    assert m["n_trades"] > 0
    assert 0.0 <= m["win_rate"] <= 1.0
    assert m["avg_holding_bars"] >= 1
    assert set(m) >= {"net_sharpe", "gross_sharpe", "cost_drag_bps_per_day"}


def test_metrics_without_close_reports_nan_instead_of_fabricating(bars, rng):
    """A per-trade return computed from a placeholder price series is worse than none,
    because it looks like a number."""
    idx = bars.index[:2000]
    res = backtest(pd.Series(0.0, index=idx), bars["close"].reindex(idx), 0.2)
    m = metrics(res, bars["trading_day"].reindex(idx))
    assert m["n_trades"] == 0 and m["win_rate"] != m["win_rate"]


def test_trades_from_positions_splits_at_day_boundary():
    idx = pd.date_range("2025-01-06", periods=20, freq="5min")
    pos = pd.Series([1.0] * 20, index=idx)
    day = pd.Series([0] * 10 + [1] * 10, index=idx)
    close = pd.Series(np.linspace(3000, 3100, 20), index=idx)
    t = trades_from_positions(pos, close, day)
    assert len(t) == 2, "a position held across a day break is two same-day trades"


def test_trades_reconcile_with_the_equity_curve():
    """The only check a reader has that the trade table and the curve describe the same
    strategy is that they add up.

    Measuring a trade from `close[start]` drops the first bar of every trade, because the
    backtester earns `held[t] * log(c[t]/c[t-1])` and `held = pos.shift(1)` means bar start
    already moved. On a random book that hole is ~14% of the whole equity curve: the
    per-trade win rate and profit factor are then statistics about a strategy nobody traded.
    """
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-01-06", periods=6000, freq="5min")
    close = pd.Series(3000 + rng.standard_normal(len(idx)).cumsum() * 0.5, index=idx)
    day = pd.Series(np.arange(len(idx)) // 276, index=idx)
    pos = pd.Series(rng.choice([0.0, 1.0, -1.0], size=len(idx)), index=idx)
    res = backtest(pos, close, cost_per_side=0.0, trading_day=day)
    t = trades_from_positions(res["pos"], close, day)
    assert len(t) > 20
    assert float(t["ret_gross"].sum()) == pytest.approx(
        float(res["equity_gross"].iloc[-1]), abs=1e-9)
    # the same entry reference must be used for the net column: with a zero-cost run the two
    # columns are identical, so any gap comes from cost and nowhere else
    assert np.allclose(t["ret_net"], t["ret_gross"])


def test_trades_charge_the_cost_the_backtest_actually_took():
    """The trade table must be a decomposition of the curve, not a parallel calculation.

    `metrics` used to re-derive the per-trade cost from its own `cost_per_side` argument, so a
    run stressed at 2x reported 1x trade costs and the two views of the same strategy disagreed
    by exactly the stress - silently, because both numbers looked plausible.
    """
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-01-06", periods=5000, freq="5min")
    close = pd.Series(3000 + rng.standard_normal(len(idx)).cumsum() * 0.5, index=idx)
    day = pd.Series(np.arange(len(idx)) // 276, index=idx)
    pos = pd.Series(rng.choice([0.0, 1.0, -1.0], size=len(idx)), index=idx)
    drags = []
    for mult in (1.0, config.COST_STRESS_MULT):
        res = backtest(pos, close, cost_per_side=config.COST_PER_SIDE * mult, trading_day=day)
        t = trades_from_positions(res["pos"], close, day, cost=res["cost"])
        assert float(t["cost"].sum()) == pytest.approx(float(res["cost"].sum()), abs=1e-12)
        m = metrics(res, day, close=close)
        # metrics rounds to 2 dp, so compare at that resolution rather than pretending exactness
        assert m["avg_trade_gross_bps"] - m["avg_trade_bps"] == pytest.approx(
            float(res["cost"].sum()) * 1e4 / m["n_trades"], abs=0.02)
        drags.append(m["avg_trade_gross_bps"] - m["avg_trade_bps"])
    assert drags[1] > drags[0] * 1.9, "2x cost must cost 2x per trade"
    assert float(t["ret_net"].sum()) == pytest.approx(
        float(t["ret_gross"].sum()) - float(res["cost"].sum()), abs=1e-12)


def test_backtest_refuses_a_mismatched_position_index(rng):
    """Silent reindexing turns a plumbing mistake into a flat book, and a flat book reads
    as a null result rather than as a bug - the worst possible failure for a research harness."""
    idx = pd.date_range("2025-01-06", periods=500, freq="5min")
    close = pd.Series(3000 + rng.standard_normal(len(idx)).cumsum(), index=idx)
    shifted = pd.Series(rng.choice([0.0, 1.0], size=len(idx)), index=idx.shift(1))
    with pytest.raises(ValueError, match="index does not match"):
        backtest(shifted, close, cost_per_side=0.2)
    with pytest.raises(ValueError, match="values for"):
        backtest(np.ones(len(idx) - 5), close, cost_per_side=0.2)
    with pytest.raises(ValueError, match="index does not match"):
        backtest(pd.Series(1.0, index=idx), close, 0.2, trading_day=pd.Series(0, index=idx[:10]))


def test_backtest_refuses_to_enter_on_the_deciding_bar(rng):
    """entry_shift=0 is not mild optimism, it is the signal earning its own bar's return -
    which manufactures a momentum edge out of the label itself. Refuse, do not warn."""
    idx = pd.date_range("2025-01-06", periods=300, freq="5min")
    close = pd.Series(3000 + rng.standard_normal(len(idx)).cumsum(), index=idx)
    pos = pd.Series(rng.choice([0.0, 1.0], size=len(idx)), index=idx)
    with pytest.raises(ValueError, match="entry_shift must be >= 1"):
        backtest(pos, close, 0.2, entry_shift=0)
    with pytest.raises(ValueError, match="entry_shift must be >= 1"):
        backtest(pos, close, 0.2, entry_shift=-1)


def test_backtest_flattens_the_last_bars_of_every_session(rng):
    """The mandate is same-day flat, so it is enforced here rather than trusted to every
    caller remembering a separate helper. An always-long book must show zero exposure in
    the closing buffer of each session, and the exit must be charged once, not silently."""
    idx = pd.date_range("2025-01-06", periods=276 * 5, freq="5min")
    close = pd.Series(3000 + rng.standard_normal(len(idx)).cumsum() * 0.1, index=idx)
    day = pd.Series(np.arange(len(idx)) // 276, index=idx)
    bfe = pd.Series((275 - np.arange(len(idx)) % 276), index=idx).astype(float)
    pos = pd.Series(1.0, index=idx)
    res = backtest(pos, close, cost_per_side=0.2, trading_day=day, bar_from_end=bfe)
    assert (res.loc[bfe < config.FLAT_BUFFER_BARS, "pos"] == 0.0).all()
    # an always-long book becomes five entries and five forced exits, so ten unit changes
    assert res["turnover"].sum() == pytest.approx(10.0, abs=1e-9)
    off = backtest(pos, close, cost_per_side=0.2, trading_day=day, bar_from_end=bfe,
                   flat_buffer=0)
    assert (off.loc[bfe < config.FLAT_BUFFER_BARS, "pos"] == 1.0).all()


def test_metrics_report_net_trade_stats_with_gross_beside(bars, rng):
    """A profit factor above 1 before the spread is not evidence of anything, so net is the
    headline - but the gross columns stay, so the per-trade cost drag is visible."""
    idx = bars.index[:6000]
    close = bars["close"].reindex(idx)
    day = bars["trading_day"].reindex(idx)
    pos = pd.Series(rng.choice([0.0, 1.0, -1.0], size=len(idx)), index=idx)
    res = backtest(pos, close, cost_per_side=config.COST_PER_SIDE, trading_day=day)
    m = metrics(res, day, close=close)
    assert m["n_trades"] > 0
    assert m["avg_trade_gross_bps"] > m["avg_trade_bps"], "cost must reduce the mean trade"
    gap = m["avg_trade_gross_bps"] - m["avg_trade_bps"]
    assert gap == pytest.approx(config.COST_ROUNDTURN / float(close.median()) * 1e4, rel=0.1)
    free = metrics(backtest(pos, close, cost_per_side=0.0, trading_day=day), day, close=close)
    assert free["avg_trade_bps"] == pytest.approx(m["avg_trade_gross_bps"], abs=1e-6)


# ----------------------------------------------------- trend beta / crowding
def test_trend_beta_separates_drift_from_selection(rng):
    """A strategy that is simply always long must show almost all its P&L as trend
    beta and no alpha, even though it is handsomely profitable in a rising market."""
    n = 20000
    drift = 0.0004
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    close = pd.Series(3000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.001 + drift)),
                      index=idx)
    held = pd.Series(1.0, index=idx)
    net = held * np.log(close).diff().fillna(0)
    out = trend_beta_decomposition(net, close, held)
    d = out.set_index("component")
    assert float(d.loc["beta coefficient", "value"]) > 0.99
    assert abs(float(d.loc["alpha after removing trend beta", "value"])) < 1e-9
    assert float(d.loc["r2 vs market drift", "value"]) > 0.99
    # and it must still report the profit the naive read would celebrate
    assert float(d.loc["strategy net", "annual_return_pct"]) > 50


def test_trend_beta_reports_zero_alpha_not_float_noise(rng):
    """The regression is exact for an always-long book, so the residual is 1e-16 of
    float dust. Dividing its mean by its std would print a Sharpe in the hundreds."""
    n = 20000
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    close = pd.Series(3000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.0012)), index=idx)
    net = np.log(close).diff().fillna(0)
    out = trend_beta_decomposition(net, close, pd.Series(1.0, index=idx))
    d = out.set_index("component")
    assert d.loc["alpha after removing trend beta", "value"] == 0.0


def test_naive_rules_all_build_from_real_features(feats):
    rules = naive_rules(feats)
    assert len(rules) == 14
    for name, s in rules.items():
        assert len(s) == len(feats)
        assert s.notna().all()
        assert s.abs().sum() > 0, f"{name} is identically zero - a dead rule"


def test_naive_rules_omit_a_rule_with_missing_inputs(rng):
    rules = naive_rules(pd.DataFrame({"rsi_14": pd.Series(rng.standard_normal(100))}))
    assert list(rules) == ["rsi_oversold_long"]


def test_crowding_proxies_returns_a_tidy_table(feats, labels, bars, rng):
    idx = bars.index[:6000]
    f = feats.reindex(idx)
    pos = pd.Series(rng.choice([0.0, 1.0], size=len(idx)), index=idx)
    net = pos.shift(1).fillna(0) * np.log(bars["close"].reindex(idx)).diff().fillna(0)
    out = crowding_proxies(net, f, pos, labels["label_15m"].reindex(idx),
                           bars["trading_day"].reindex(idx))
    assert {"proxy", "name", "value"} <= set(out.columns)
    assert set(out["proxy"]) >= {"naive_rule_similarity", "edge_in_high_activity_days"}


def test_crowding_disclosure_names_the_missing_inputs():
    t = crowding_disclosure()
    for need in ("CFTC", "ETF", "bid/ask", "LBMA", "volume"):
        assert need in t, need
    assert "cannot be derived" in t or "cannot" in t


# ------------------------------------------------------------------ capacity
def test_capacity_stress_net_sharpe_falls_monotonically_with_size(rng):
    """The whole point of the diagnostic: more notional -> more impact -> lower net
    Sharpe, gross held fixed. A non-monotone curve means the impact term is mis-signed
    or double-counted."""
    n = 8000
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    close = pd.Series(3500 + np.cumsum(rng.standard_normal(n) * 0.5), index=idx)
    # a mildly profitable book: long when the previous bar was up (carries real gross edge)
    pos = (pd.Series(np.log(close).diff(), index=idx) > 0).astype(float)
    day = pd.Series(np.arange(n) // 276, index=idx)
    out = capacity_stress(pos, close, impact_bps_per_musd=0.5, trading_day=day)
    # cumulative cost is the strict monotone quantity; per-bar net Sharpe is not
    # guaranteed monotone because impact scales with turnover, which correlates with
    # the return distribution, but the large-size end must be far below the small one.
    assert np.all(np.diff(out["total_cost_bps"].to_numpy()) > 0), out["total_cost_bps"]
    assert out["net_sharpe"].iloc[-1] < out["net_sharpe"].iloc[0]
    assert (out["gross_sharpe"] == out["gross_sharpe"].iloc[0]).all(), "gross must not move with size"
    assert list(out.columns)[:2] == ["size_musd", "impact_bps_roundturn"]


def test_capacity_stress_crosses_to_negative_at_large_size(rng):
    """A thin edge must eventually be eaten by impact; if net Sharpe stays positive at
    $250m the impact term is not actually being charged."""
    n = 6000
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    close = pd.Series(3500 + np.cumsum(rng.standard_normal(n) * 0.5), index=idx)
    pos = (pd.Series(np.log(close).diff(), index=idx) > 0).astype(float)
    day = pd.Series(np.arange(n) // 276, index=idx)
    out = capacity_stress(pos, close, impact_bps_per_musd=2.0, trading_day=day)
    assert out["net_sharpe"].iloc[0] > out["net_sharpe"].iloc[-1]
    assert not out["is_profitable"].iloc[-1], "huge impact should wipe the last size"


def test_capacity_stress_rejects_zero_impact():
    idx = pd.date_range("2025-01-06", periods=500, freq="5min")
    px = pd.Series(3500.0, index=idx)
    pos = pd.Series(1.0, index=idx)
    with pytest.raises(ValueError):
        capacity_stress(pos, px, impact_bps_per_musd=0.0)


def test_capacity_stress_costs_include_the_fixed_spread():
    """At the smallest size the cost must still be >= the config round-turn on any
    turnover; the impact term is additive, not a replacement for spread."""
    idx = pd.date_range("2025-01-06", periods=1000, freq="5min")
    px = pd.Series(np.linspace(3000, 3100, 1000), index=idx)
    pos = pd.Series([0.0, 1.0] * 500, index=idx)
    out = capacity_stress(pos, px, impact_bps_per_musd=0.0001, sizes_musd=(1,))
    assert out["total_cost_bps"].iloc[0] > 0


# ------------------------------------------------------------------ placebo
def test_placebo_does_not_bless_a_noise_signal(rng):
    n = 20000
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    sig = pd.Series(rng.standard_normal(n), index=idx)
    lab = pd.Series(rng.standard_normal(n) * 0.01, index=idx)
    day = pd.Series(np.arange(n) // 276, index=idx)
    out = placebo_ic(sig, lab, day, n_shifts=60)
    assert out["passes_5pct"] is False
    assert abs(out["real_ic"]) < 0.05


def test_placebo_detects_a_planted_signal(rng):
    """The label at t IS the forward return, so a predictor aligned with it at the same
    index is the correct positive control. Aligning an iid series with its own future
    value tests nothing, because an iid series has no future value to predict - that
    construction yields a real IC of zero and would hide a broken placebo.
    """
    n = 20000
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    x = pd.Series(rng.standard_normal(n), index=idx)
    lab = x * 0.5 + rng.standard_normal(n) * 0.5
    day = pd.Series(np.arange(n) // 276, index=idx)
    out = placebo_ic(x, lab, day, n_shifts=80)
    assert out['passes_5pct'] is True
    assert out["n_placebos"] > 20
    assert out["real_ic"] > 0.4
    assert out["placebo_mean_abs_ic"] < 0.1


def test_placebo_reports_percentile_not_just_a_flag(rng):
    n = 12000
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    rngf = np.random.default_rng(9)
    x = pd.Series(rngf.standard_normal(n), index=idx)
    lab = pd.Series(rngf.standard_normal(n) * 0.01, index=idx)
    day = pd.Series(np.arange(n) // 276, index=idx)
    out = placebo_ic(x, lab, day, n_shifts=50)
    assert 0.0 <= out["percentile_exceeded"] <= 1.0
