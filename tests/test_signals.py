"""Task 8: normalisation, threshold calibration, hysteresis, sizing.

The threshold is the part a naive pipeline invents. Here it is derived from the
conditional EV curve with a bootstrap CI, so `curve_threshold` must be able to return
NaN - a feature with no profitable cut is a finding, and if the function always
returned a number the report would be trading noise.
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
from alpharesearch.signals import (
    apply_intraday_flat, combine_by_ic, combine_ic_weighted, combine_orthogonal,
    conditional_ev, cost_in_returns, curve_threshold, hysteresis_band,
    hysteresis_band_dual, make_signal, normalise, rank_norm, score_direction,
    two_sided_band, vol_target, winsorize_causal, zscore_causal,
)


@pytest.fixture
def rng():
    return np.random.default_rng(31)


@pytest.fixture
def series(rng):
    return pd.Series(rng.standard_normal(6000),
                     index=pd.date_range("2025-01-06", periods=6000, freq="5min"))


# ------------------------------------------------------------ normalisation
def test_zscore_is_causal_and_bounded(series):
    z = zscore_causal(series, 500)
    assert z.abs().max() <= 6
    tail = z.dropna().iloc[-2000:]
    assert abs(tail.mean()) < 0.15
    assert 0.7 < tail.std() < 1.3


def test_zscore_does_not_change_when_the_future_changes(series, rng):
    cut = 3000
    mutated = series.copy()
    mutated.iloc[cut:] = rng.standard_normal(len(mutated) - cut) * 50
    a = zscore_causal(series, 500).iloc[:cut - 500]
    b = zscore_causal(mutated, 500).iloc[:cut - 500]
    assert np.allclose(a.dropna(), b.dropna(), atol=1e-12)


def test_rank_norm_is_bounded_and_uniform(series):
    r = rank_norm(series, 800).dropna()
    assert r.min() >= -1 and r.max() <= 1
    assert abs(r.mean()) < 0.05
    assert abs(np.histogram(r, bins=10)[0].max() / np.histogram(r, bins=10)[0].min() - 1) < 0.6


def test_winsorize_clips_without_reordering(series):
    w = winsorize_causal(series, 1000)
    kept = w.dropna()
    assert kept.abs().max() < series.abs().max()
    # interior ordering must survive; only the tails move
    interior = series.dropna().abs() < 1.0
    assert np.allclose(w[interior].dropna(), series[interior].dropna(), atol=1e-12)


def test_normalise_dispatch_and_reject(series):
    assert normalise(series, "raw").equals(series)
    with pytest.raises(ValueError):
        normalise(series, "nope")


def test_normalise_raw_returns_a_copy(series):
    """`raw` is a legitimate transform choice, so it must not hand back the caller's object:
    a later in-place edit of the feature frame would then silently rewrite a score whose
    threshold had already been calibrated against it."""
    out = normalise(series, "raw")
    out.iloc[:50] = 999.0
    assert (series.iloc[:50] != 999.0).all()
    assert out is not series


# --------------------------------------------------------- conditional EV
def test_conditional_ev_is_monotone_for_a_real_signal(rng):
    n = 20000
    sig = pd.Series(rng.standard_normal(n))
    lab = sig * 0.01 + rng.standard_normal(n) * 0.01
    tbl = conditional_ev(sig, lab, cost=0.0, n_bins=20)
    assert not tbl.empty
    assert tbl["ev_gross_bps"].iloc[-1] > tbl["ev_gross_bps"].iloc[0]
    assert tbl["tail_n"].iloc[-1] <= tbl["tail_n"].iloc[0]
    assert tbl["n"].sum() == n


def test_conditional_ev_net_curve_subtracts_cost(rng):
    n = 6000
    sig = pd.Series(rng.standard_normal(n))
    lab = sig * 0.002 + rng.standard_normal(n) * 0.01
    gross = conditional_ev(sig, lab, cost=0.0)
    net = conditional_ev(sig, lab, cost=0.001)
    assert np.allclose(net["ev_net_bps"], gross["ev_gross_bps"] - 10.0, atol=1e-6)


def test_conditional_ev_returns_empty_on_thin_input():
    sig = pd.Series(np.arange(50, dtype=float))
    assert conditional_ev(sig, sig * 0.1, 0.001, n_bins=50).empty


def test_conditional_ev_reports_coverage_both_sides(rng):
    """Coverage is what tells the reader that a profitable-looking cut is really just
    'be long most of the time'. Each side must be the share of bars in its own region."""
    n = 20000
    sig = pd.Series(rng.standard_normal(n))
    lab = sig * 0.01 + rng.standard_normal(n) * 0.01
    tbl = conditional_ev(sig, lab, cost=0.0, n_bins=20)
    assert tbl["coverage"].iloc[0] == pytest.approx(1.0, abs=0.05)
    assert tbl["coverage"].iloc[-1] < 0.1
    assert tbl["coverage"].is_monotonic_decreasing
    assert tbl["head_coverage"].iloc[0] < 0.1
    assert tbl["head_coverage"].iloc[-1] == pytest.approx(1.0, abs=0.05)
    assert tbl["head_coverage"].is_monotonic_increasing
    # a bar is in both regions only when it sits in the cut's own bin
    assert np.allclose(tbl["coverage"] + tbl["head_coverage"],
                       1 + tbl["n"] / tbl["n"].sum(), atol=1e-12)


def test_conditional_ev_head_curve_is_the_sign_flip_of_the_tail(rng):
    """Shorting the lower tail of a positively predictive score must show up as a
    negative head EV, or the short side of the calibration is testing nothing."""
    n = 30000
    sig = pd.Series(rng.standard_normal(n))
    lab = sig * 0.02 + rng.standard_normal(n) * 0.01
    tbl = conditional_ev(sig, lab, cost=0.0, n_bins=20)
    assert tbl["head_ev_gross_bps"].iloc[0] < 0 < tbl["tail_ev_gross_bps"].iloc[-1]
    # a fade score mirrors it exactly
    fade = conditional_ev(sig, -lab, cost=0.0, n_bins=20)
    assert np.allclose(fade["tail_ev_gross_bps"], -tbl["tail_ev_gross_bps"])
    assert np.allclose(fade["head_ev_gross_bps"], -tbl["head_ev_gross_bps"])


def test_conditional_ev_charges_each_bar_its_own_cost(rng):
    """A fixed USD spread over a sample where price doubles is a *falling* return hurdle.
    Reducing it to one median scalar over-charges the early sample and lets late-sample noise
    through, so the per-bar series has to survive into the curve."""
    n = 20000
    idx = pd.date_range("2025-01-06", periods=n, freq="5min")
    sig = pd.Series(rng.standard_normal(n), index=idx)
    lab = pd.Series(rng.standard_normal(n) * 0.01, index=idx)
    # cost tied to the score itself, so the expensive bars are a specific region
    cost = pd.Series(0.0002 + 0.0004 * (sig > 1.5), index=idx)
    tbl = conditional_ev(sig, lab, cost=cost, n_bins=20)
    assert tbl["cost_bps"].nunique() > 1, "per-bar cost must not collapse to a constant"
    assert np.allclose(tbl["ev_net_bps"], tbl["ev_gross_bps"] - tbl["cost_bps"], atol=1e-9)
    # the tail region is the expensive one here, so it must be charged more than a scalar
    tail = conditional_ev(sig, lab, cost=float(cost.median()), n_bins=20)
    assert tbl["tail_ev_net_bps"].iloc[-1] < tail["tail_ev_net_bps"].iloc[-1]
    # a constant series and the equivalent scalar must agree exactly
    a = conditional_ev(sig, lab, cost=0.001, n_bins=20)
    b = conditional_ev(sig, lab, cost=pd.Series(0.001, index=idx), n_bins=20)
    assert np.allclose(a["ev_net_bps"], b["ev_net_bps"], atol=1e-12)


# ------------------------------------------------------------- direction
def test_score_direction_reads_both_polarities(rng):
    n = 30000
    x = pd.Series(rng.standard_normal(n))
    assert score_direction(x, x * 0.01 + rng.standard_normal(n) * 0.01) == 1
    assert score_direction(x, -x * 0.01 + rng.standard_normal(n) * 0.01) == -1
    assert score_direction(x, pd.Series(rng.standard_normal(n) * 0.01)) == 0
    # a monotone transform must not change the polarity, which is why rank is used
    assert score_direction(np.exp(x), x * 0.01 + rng.standard_normal(n) * 0.01) == 1


def test_score_direction_refuses_thin_input():
    assert score_direction(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 3.0])) == 0


# ------------------------------------------------------------- thresholding
def test_curve_threshold_finds_a_cut_for_a_genuine_edge(rng):
    """The cut is the loosest one whose region net EV clears zero with a bootstrap CI.
    With the coverage bound at a half it must sit at or above the score's centre, and the
    region it defines must actually be net-profitable."""
    n = 40000
    sig = pd.Series(rng.standard_normal(n))
    lab = sig * 0.02 + rng.standard_normal(n) * 0.01     # strong, clearly tradeable
    cost = 0.0005
    thr, tbl = curve_threshold(sig, lab, cost, 50, 400, "upper", 1)
    assert thr == thr, "a real edge must yield a threshold"
    assert tbl["selected"].sum() == 1
    sel = tbl[tbl["selected"]].iloc[0]
    assert 0 < sel["coverage"] <= 0.5
    assert sel["tail_ev_net_bps"] > 0
    assert lab[np.asarray(sig) >= thr].mean() - cost > 0
    # every *admissible* cut looser than the selected one must have failed
    looser = tbl[(tbl["sig_mid"] < thr) & (tbl["coverage"] <= 0.5)]
    assert (looser["tail_ev_net_bps"] <= 0).all()


def test_curve_threshold_tightens_as_the_cost_hurdle_rises(rng):
    """A cut is an economic statement, so a bigger hurdle must push it further into the
    tail - never loosen it. This is the check that the search follows the curve instead
    of returning a default."""
    n = 60000
    sig = pd.Series(rng.standard_normal(n))
    lab = pd.Series(np.where(sig > 2.2, 0.02, 0.0) + rng.standard_normal(n) * 0.01)
    prev_thr, prev_cov = -np.inf, 1.1
    for cost in (0.0005, 0.001, 0.002):
        thr, tbl = curve_threshold(sig, lab, cost, 100, 300, "upper", 1)
        assert thr == thr, f"a 20 bps-per-bar edge must survive a {cost} cost"
        assert thr >= prev_thr, (cost, thr, prev_thr)
        cov = float(tbl[tbl["selected"]]["coverage"].iloc[0])
        assert cov <= prev_cov, (cost, cov, prev_cov)
        prev_thr, prev_cov = thr, cov
    assert prev_thr > 1.0 and prev_cov < 0.2, "at 20 bps only the extreme tail should pay"


def test_curve_threshold_trades_a_fade_score_in_the_right_direction(rng):
    """The bug this blocks: with only an upper-tail long search, every negatively
    predictive feature (RSI, %B, VWAP distance) returns NaN and never trades at all,
    so the whole mean-reversion family silently disappears from the study."""
    n = 40000
    sig = pd.Series(rng.standard_normal(n))
    lab = -sig * 0.02 + rng.standard_normal(n) * 0.01    # fade: high score -> low return
    long_thr, _ = curve_threshold(sig, lab, 0.0005, 50, 400, "upper", 1)
    short_thr, tbl = curve_threshold(sig, lab, 0.0005, 50, 400, "upper", -1)
    assert long_thr != long_thr, "going long the top of a fade score must not pay"
    assert short_thr == short_thr
    assert short_thr > 0
    assert -lab[np.asarray(sig) >= short_thr].mean() - 0.0005 > 0
    # and the lower region pays going long, which is the other half of the fade
    lo_thr, lo_tbl = curve_threshold(sig, lab, 0.0005, 50, 400, "lower", 1)
    assert lo_thr == lo_thr and lo_thr < 0
    assert lab[np.asarray(sig) <= lo_thr].mean() - 0.0005 > 0
    assert lo_tbl[lo_tbl["selected"]]["head_coverage"].iloc[0] <= 0.5


def test_curve_threshold_returns_nan_for_pure_noise(rng):
    """The refusal test. With no relationship and a cost hurdle, no threshold may be
    reported as if it were calibrated."""
    n = 40000
    sig = pd.Series(rng.standard_normal(n))
    lab = pd.Series(rng.standard_normal(n) * 0.01)
    for region, sign in (("upper", 1), ("upper", -1), ("lower", 1), ("lower", -1)):
        thr, _ = curve_threshold(sig, lab, 0.002, 50, 400, region, sign)
        assert thr != thr, (region, sign)


def test_curve_threshold_rejects_a_bad_region_or_sign(rng):
    n = 4000
    s = pd.Series(rng.standard_normal(n))
    with pytest.raises(ValueError):
        curve_threshold(s, s * 0.01, 0.001, region="middle")
    with pytest.raises(ValueError):
        curve_threshold(s, s * 0.01, 0.001, sign=0)


def test_curve_threshold_is_nan_on_thin_input():
    s = pd.Series(np.arange(60, dtype=float))
    thr, tbl = curve_threshold(s, s * 0.1, 0.001)
    assert thr != thr and tbl.empty


def test_curve_threshold_records_the_cuts_it_rejected(rng):
    """The chosen threshold is a decision, and a decision nobody can retrace is not evidence.
    `ci95_lo_bps` must show the looser cuts that were tested and failed, and must leave the
    tighter ones untested rather than pretending they were considered."""
    n = 40000
    sig = pd.Series(rng.standard_normal(n))
    lab = sig * 0.02 + rng.standard_normal(n) * 0.01
    thr, tbl = curve_threshold(sig, lab, 0.002, 50, 400, "upper", 1, n_boot=400, seed=3)
    assert thr == thr
    sel_idx = tbl.index[tbl["selected"]][0]
    searched = tbl["ci95_lo_bps"].notna()
    assert searched.any()
    # every searched cut is looser than or equal to the winner, and the winner is the last one
    assert tbl.index[searched].max() == sel_idx
    assert (tbl.index[searched] <= sel_idx).all()
    assert float(tbl.loc[sel_idx, "ci95_lo_bps"]) > 0
    looser = tbl.index[searched][tbl.index[searched] < sel_idx]
    assert (tbl.loc[looser, "ci95_lo_bps"] <= 0).all()
    # tighter cuts were never reached, so they carry no verdict rather than a fabricated one
    assert tbl.loc[tbl.index > sel_idx, "ci95_lo_bps"].isna().all()


def test_curve_threshold_widens_the_interval_for_overlapping_labels(rng):
    """A 15-minute label is shared by three consecutive bars, and the day is shared by all of
    them. Resampling rows treats 24,000 bars as 24,000 independent draws when the information
    is really in 2,000 sessions, so the 95% bound sits far too close to the mean and a flat
    edge reads as significant. With a block-constant label the clustered bound must be several
    times further from the mean than the iid one.
    """
    blk, nb = 12, 2000
    eff = pd.Series(rng.standard_normal(nb))
    lab = pd.Series(np.repeat(eff.to_numpy(), blk) * 0.004)   # exactly block-constant
    sig = pd.Series(np.repeat(eff.to_numpy(), blk) * 0.8
                    + rng.standard_normal(nb * blk))
    iid_thr, iid = curve_threshold(sig, lab, 0.0, 50, 400, "upper", 1,
                                   block=1, n_boot=2000, seed=7)
    clu_thr, clu = curve_threshold(sig, lab, 0.0, 50, 400, "upper", 1,
                                   block=blk, n_boot=2000, seed=7)
    shared = iid["ci95_lo_bps"].notna() & clu["ci95_lo_bps"].notna()
    assert shared.any()
    b = iid.index[shared][0]
    mean = float(iid.loc[b, "tail_ev_net_bps"])
    gap_iid = mean - float(iid.loc[b, "ci95_lo_bps"])
    gap_clu = mean - float(clu.loc[b, "ci95_lo_bps"])
    assert gap_clu > 2.0 * gap_iid, (gap_iid, gap_clu)
    assert clu_thr == clu_thr or iid_thr == iid_thr


def test_curve_threshold_refuses_a_region_with_too_few_clusters(rng):
    """Five sessions of evidence is not a confidence interval. When the region spans fewer
    clusters than that it must report no cut, with a NaN bound rather than a wide one."""
    per, ndays = 400, 3
    n = per * ndays
    eff = pd.Series(rng.standard_normal(ndays))
    lab = pd.Series(np.repeat(eff.to_numpy(), per) * 0.02)
    sig = pd.Series(np.repeat(eff.to_numpy(), per) + rng.standard_normal(n) * 0.3)
    day = pd.Series(np.repeat(np.arange(ndays), per))
    thr, tbl = curve_threshold(sig, lab, 0.0, 20, 100, "upper", 1, day=day, n_boot=200)
    assert thr != thr, "three clusters cannot certify a cut"
    assert tbl["ci95_lo_bps"].isna().all()
    assert not tbl["selected"].any()


# ------------------------------------------------------------- band ordering
def test_two_sided_band_is_ordered_and_does_not_invert(rng):
    """The exit must sit strictly inside the entry on both sides. `exit = 0.5 * thr`
    looked tidy and inverted for any negative cut, so a cut near zero - routine once
    coverage is bounded at a half - must still produce a sane band."""
    tbl = pd.DataFrame({"sig_mid": np.linspace(-2.0, 2.0, 41)})
    for thr_hi, thr_lo in ((0.08, -0.02), (1.5, -1.5), (0.1, -0.1), (-0.05, -0.15)):
        enter_hi, exit_hi, enter_lo, exit_lo = two_sided_band(thr_hi, thr_lo, tbl, bins=4)
        assert enter_hi > exit_hi, (thr_hi, thr_lo, "long band inverted")
        assert enter_lo < exit_lo, (thr_hi, thr_lo, "short band inverted")
        assert exit_hi < enter_hi and exit_lo > enter_lo


def test_two_sided_band_refuses_overlapping_regions(rng):
    """Two profitable regions that cover the same bars contradict each other; there is no
    band to build, and inventing one would produce a machine that flips every bar."""
    tbl = pd.DataFrame({"sig_mid": np.linspace(-2.0, 2.0, 41)})
    for hi, lo in ((0.5, 0.5), (0.0, 1.0), (-1.0, 1.5)):
        assert all(v != v for v in two_sided_band(hi, lo, tbl)), (hi, lo)


def test_two_sided_band_disables_a_side_that_found_nothing(rng):
    """A missing cut must disable that side, not substitute a made-up level."""
    tbl = pd.DataFrame({"sig_mid": np.linspace(-2.0, 2.0, 41)})
    enter_hi, exit_hi, enter_lo, exit_lo = two_sided_band(np.nan, -1.0, tbl, bins=4)
    assert enter_hi == np.inf and exit_hi == np.inf, "long side must never fire"
    assert enter_lo == -1.0 and exit_lo > enter_lo
    enter_hi, _, enter_lo, _ = two_sided_band(1.0, np.nan, tbl, bins=4)
    assert enter_hi == 1.0 and enter_lo == -np.inf, "short side must never fire"
    assert all(v != v for v in two_sided_band(np.nan, np.nan, tbl))


def test_two_sided_band_widens_the_neutral_zone_with_bins(rng):
    tbl = pd.DataFrame({"sig_mid": np.linspace(-2.0, 2.0, 41)})
    narrow = two_sided_band(1.0, -1.0, tbl, bins=1)
    wide = two_sided_band(1.0, -1.0, tbl, bins=8)
    assert wide[1] < narrow[1] and wide[3] > narrow[3]


def test_two_sided_band_handles_a_single_bin_table():
    enter_hi, exit_hi, enter_lo, exit_lo = two_sided_band(1.4, -1.4, pd.DataFrame({"sig_mid": [1.4]}))
    assert enter_hi > exit_hi and enter_lo < exit_lo
    assert np.isfinite([enter_hi, exit_hi, enter_lo, exit_lo]).all()


def test_two_sided_band_needs_a_table():
    assert all(v != v for v in two_sided_band(1.0, -1.0, pd.DataFrame()))
    assert all(v != v for v in two_sided_band(1.0, -1.0, None))


def test_two_sided_band_caps_the_margin_at_half_the_cut_gap(rng):
    """`bins` describes the score distribution, not how far apart the two regions landed, so
    an uncapped margin can exceed the gap and push each exit past the other side's entry. That
    deletes the neutral zone and reproduces the flip-every-bar failure the band exists to
    prevent, so the cap has to bind rather than merely be available."""
    tbl = pd.DataFrame({"sig_mid": np.linspace(-2.0, 2.0, 41)})    # bin width 0.1
    hi, lo = 0.3, -0.3
    for bins in (8, 40, 400):
        enter_hi, exit_hi, enter_lo, exit_lo = two_sided_band(hi, lo, tbl, bins=bins)
        used = enter_hi - exit_hi
        assert used <= 0.5 * (hi - lo) + 1e-12, (bins, used)
        assert exit_hi >= enter_lo, (bins, exit_hi, enter_lo)
        assert exit_lo <= enter_hi
    # below the cap the margin still grows with bins, so the cap is not just disabling it
    narrow = two_sided_band(hi, lo, tbl, bins=1)
    mid = two_sided_band(hi, lo, tbl, bins=2)
    assert narrow[1] > mid[1] and narrow[3] < mid[3]


# ------------------------------------------------------------- hysteresis
def test_hysteresis_band_reduces_flips_versus_a_single_cut(rng):
    idx = pd.date_range("2025-01-06", periods=20000, freq="5min")
    sig = pd.Series(rng.standard_normal(len(idx)).cumsum() / 50, index=idx)
    enter, exit_ = 1.0, 0.3
    hyst = hysteresis_band(sig, enter, exit_, "long")
    naive = (sig > enter).astype(float)
    assert hyst.diff().abs().sum() < naive.diff().abs().sum() * 0.7
    assert set(hyst.unique()) <= {0.0, 1.0}


def test_hysteresis_band_requires_enter_before_exit(rng):
    idx = pd.date_range("2025-01-06", periods=500, freq="5min")
    sig = pd.Series([0.0] * 100 + [2.0] * 100 + [0.5] * 100 + [0.0] * 200, index=idx)
    pos = hysteresis_band(sig, 1.0, 0.3, "long")
    assert pos.iloc[150] == 1.0        # entered
    assert pos.iloc[250] == 1.0        # still holding at 0.5 (above exit)
    assert pos.iloc[400] == 0.0        # flat once below exit


def test_dual_band_respects_the_neutral_zone(rng):
    idx = pd.date_range("2025-01-06", periods=1000, freq="5min")
    sig = pd.Series(rng.standard_normal(len(idx)) * 2, index=idx)
    pos = hysteresis_band_dual(sig, 1.5, 0.75, -1.5, -0.75)
    assert set(np.unique(pos)) <= {-1.0, 0.0, 1.0}
    # a long opened at +1.5 must not flip straight to short at -0.5
    run = (pos != pos.shift()).cumsum()
    for _, g in pos.groupby(run):
        assert set(g.unique()) == {g.iloc[0]}


# ----------------------------------------------------------------- combine
def test_ic_weights_are_sign_preserving_and_normalised(rng):
    ic = pd.Series({"a": 0.05, "b": -0.02, "c": 0.0})
    w = combine_ic_weighted(ic)
    assert np.isclose(w.abs().sum(), 1.0)
    assert np.sign(w["a"]) > 0 and np.sign(w["b"]) < 0
    assert np.allclose(combine_ic_weighted(pd.Series({"a": 0.0})), 0.0)


def test_orthogonalise_makes_successive_features_uncorrelated(rng):
    n = 5000
    a = pd.Series(rng.standard_normal(n))
    b = a * 0.9 + pd.Series(rng.standard_normal(n)) * 0.1
    c = a * 0.5 + b * 0.3 + pd.Series(rng.standard_normal(n)) * 0.5
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    o = combine_orthogonal(df, ["a", "b", "c"])
    assert abs(np.corrcoef(o["a"], o["b"])[0, 1]) < 1e-8
    assert abs(np.corrcoef(o["a"], o["c"])[0, 1]) < 1e-8
    # a's orthogonal component is untouched, b's is mostly removed
    assert abs(np.corrcoef(o["b"], c)[0, 1]) < abs(np.corrcoef(b, c)[0, 1])


def test_combine_by_ic_schemes_run(rng):
    n = 8000
    x = pd.Series(rng.standard_normal(n))
    lab = x * 0.01 + rng.standard_normal(n) * 0.01
    # both columns positively informative: an EQUAL weighting would cancel if one were
    # the negation of the other, so the sign check below would be testing the wrong thing
    df = pd.DataFrame({"f1": x + rng.standard_normal(n) * 0.2,
                       "f2": x + rng.standard_normal(n) * 0.4})
    for scheme in ("ic_weighted", "equal", "orthogonal"):
        score = combine_by_ic(df, lab, ["f1", "f2"], scheme)
        assert len(score) == n, scheme
        assert np.corrcoef(score.fillna(0), lab)[0, 1] > 0, scheme


def test_combine_by_ic_orients_every_scheme_by_the_sign_of_the_ic(rng):
    """One feature trends, one fades. Combining them as-is is the fastest way to make a pair
    of real hypotheses look like nothing: `equal` averages f1 and f2 into near-zero, and
    `orthogonal` Gram-Schmidt without a sign adds the residual of the *wrong* polarity, which
    cancels the leading feature instead of complementing it.

    Measured on this construction: sign-oriented gives 0.80 correlation with the label under
    all three schemes, unsigned gives 0.004 for `equal` and 0.002 for `orthogonal`.
    """
    n = 20000
    x = pd.Series(rng.standard_normal(n))
    y = pd.Series(rng.standard_normal(n))
    lab = pd.Series(0.01 * x - 0.01 * y + rng.standard_normal(n) * 0.01)
    df = pd.DataFrame({"f1": x + rng.standard_normal(n) * 0.2,
                       "f2": y + rng.standard_normal(n) * 0.2})
    for scheme in ("ic_weighted", "equal", "orthogonal"):
        score = combine_by_ic(df, lab, ["f1", "f2"], scheme)
        rho = float(np.corrcoef(score.fillna(0), lab)[0, 1])
        assert rho > 0.5, (scheme, rho)
    # the naive unsigned average must be the thing that fails, or the test proves nothing
    naive = float(np.corrcoef((df["f1"] + df["f2"]) / 2, lab)[0, 1])
    assert abs(naive) < 0.05, naive


# ------------------------------------------------------------------ sizing
def test_vol_target_hits_the_target_and_respects_the_cap(rng):
    n = 6000
    pos = pd.Series(rng.choice([1.0, -1.0], size=n))     # always fully invested
    # two deterministic volatility halves, so which constraint binds is exact
    rv = pd.Series(np.where(np.arange(n) < n // 2, 0.0002, 0.005))
    sized = vol_target(pos, rv, target=0.0005, cap=1.0)
    assert sized.abs().max() <= 1.0 + 1e-12
    # quiet half: target/rv = 2.5, so the cap binds; loud half: 0.1, so the target binds
    assert np.isclose(sized.abs().iloc[: n // 2], 1.0).all()
    assert np.isclose(sized.abs().iloc[n // 2:], 0.1, atol=1e-12).all()
    quiet = sized.abs().iloc[:n // 2].mean()
    loud = sized.abs().iloc[n // 2:].mean()
    assert quiet > loud, "sizing must de-lever when realized vol rises"
    # realized risk should be far more even than raw position risk
    ret = pd.Series(rng.standard_normal(n) * 0.001)
    ret.iloc[n // 2:] *= 10.0
    assert (sized * ret).rolling(500).std().std() < (pos * ret).rolling(500).std().std()


def test_vol_target_survives_zero_volatility():
    """target/0 is infinite, and an infinite position is a blown account. Must be NaN
    or capped, never a huge number."""
    pos = pd.Series([1.0, 1.0, 0.0])
    out = vol_target(pos, pd.Series([0.0, 0.0, 0.0]))
    assert np.isfinite(out.dropna()).all()
    m = out.abs().dropna()
    assert m.empty or m.max() <= 1.0


def test_apply_intraday_flat_empties_the_end_of_every_day():
    day = pd.Series([0] * 100 + [1] * 100)
    bar_from_end = pd.Series(list(range(100, 0, -1)) * 2)
    pos = pd.Series(1.0, index=day.index)
    flat = apply_intraday_flat(pos, bar_from_end, flat_buffer=6)
    assert (flat[bar_from_end < 6] == 0.0).all()
    assert (flat[bar_from_end >= 6] == 1.0).all()


def test_cost_in_returns_shrinks_as_price_rises():
    """Price roughly doubles across this sample. A flat USD cost is therefore a
    *shrinking* return, and a scalar cost would overstate the late-sample hurdle."""
    price = pd.Series([2600.0, 3500.0, 5300.0])
    c = cost_in_returns(price)
    assert c.is_monotonic_decreasing
    assert np.allclose(c, config.COST_ROUNDTURN / price)
    assert np.isclose(cost_in_returns(price, 2.0), 2 * c).all()


# ------------------------------------------------------------- end to end
def test_make_signal_returns_score_thresholds_direction_and_position(feats, labels, small):
    # price only covers `small`, so the feature frame has to be sliced to it: a longer frame
    # used to calibrate on bars whose cost hurdle was never known
    f = feats.reindex(small.index)
    lab = labels["label_15m"].reindex(f.index)
    out = make_signal(f, lab, small["close"], "rsi_14", transform="z")
    assert list(out.columns) == ["raw_score", "threshold", "threshold_lo", "direction", "position"]
    assert set(out["position"].unique()) <= {-1.0, 0.0, 1.0}
    assert set(out["direction"].unique()) <= {-1.0, 0.0, 1.0}
    assert out.index.equals(f.index)


def test_make_signal_refuses_a_price_that_stops_short_of_the_score(feats, labels, small):
    """The silent version of this bug is the one that used to happen: `float(cost.median())`
    papered over a price series covering 5,000 of the sample's bars, and every uncovered bar
    was calibrated against a hurdle it never faced."""
    lab = labels["label_15m"].reindex(feats.index)
    long_lab = lab.reindex(small.index.union(feats.index)).ffill()
    with pytest.raises(ValueError, match="does not cover"):
        make_signal(feats, long_lab, small["close"], "rsi_14")


def test_make_signal_scale_nets_cost_in_label_units(rng, small):
    """ATR-unit labels must be netted against a dollar-per-ATR hurdle, not the legacy
    price-converted one: $0.38 over a $3,000 price is ~1e-4 of a label whose whole scale
    is ATR, so the search would treat the cost as free and cut far too loose."""
    idx = small.index[:40000]
    lab = pd.Series(rng.standard_normal(len(idx)) * 0.01, index=idx)
    score = pd.Series(lab * 30 + rng.standard_normal(len(idx)) * 0.01, index=idx)
    f = pd.DataFrame({"planted": score})
    price = small["close"].reindex(idx)
    # legacy path: the price-converted hurdle is negligible against the planted edge
    traded = make_signal(f, lab, price, "planted", transform="raw")
    assert traded["position"].abs().sum() > 0
    # unit scale: the raw $0.38 round-turn IS the hurdle in label units, far above any
    # O(0.01) EV tail, so no cut may survive
    flat = make_signal(f, lab, price, "planted", transform="raw",
                       scale=pd.Series(1.0, index=idx))
    assert np.isnan(flat["threshold"].iloc[0]) and np.isnan(flat["threshold_lo"].iloc[0])
    assert flat["position"].abs().sum() == 0.0


def test_make_signal_trades_a_negatively_predictive_feature(rng, small):
    """The regression this blocks: a fade feature used to calibrate to no long cut, and
    the mirrored short was never tested, so the position series came back all zero and the
    whole mean-reversion family silently dropped out of the study."""
    idx = small.index[:40000]
    lab = pd.Series(rng.standard_normal(len(idx)) * 0.01, index=idx)
    score = pd.Series(-lab * 30 + rng.standard_normal(len(idx)) * 0.01, index=idx)
    f = pd.DataFrame({"fade": score})
    out = make_signal(f, lab, small["close"].reindex(idx), "fade", transform="raw")
    assert out["direction"].iloc[0] == -1.0
    assert out["position"].abs().sum() > 0, "a real fade edge must produce trades"
    held = out["position"] != 0
    # the sign must be applied to the region, not ignored: long the bottom, short the top
    long_side = score[held & (out["position"] > 0)]
    short_side = score[held & (out["position"] < 0)]
    assert len(long_side) and len(short_side), "both sides of the fade should have fired"
    assert long_side.mean() < short_side.mean()


def test_make_signal_position_is_zero_when_no_threshold_survives(feats, rng, small):
    """A feature built from pure noise must produce no positions, not a fabricated one."""
    f = feats[["rsi_14"]].reindex(small.index).copy()
    n = len(f)
    f["noise"] = pd.Series(rng.standard_normal(n), index=f.index)
    lab = pd.Series(rng.standard_normal(n) * 0.01, index=f.index)
    out = make_signal(f, lab, small["close"], "noise", transform="z")
    assert out["position"].abs().sum() == 0.0
    assert out["direction"].iloc[0] == 0.0
    assert out["threshold"].isna().all()


def test_make_signal_gate_suppresses_out_of_regime(feats, labels, small):
    from alpharesearch.regime import vol_regime
    f = feats.reindex(small.index)
    lab = labels["label_15m"].reindex(f.index)
    r = vol_regime(small["close"]).reindex(f.index)
    ungated = make_signal(f, lab, small["close"], "rsi_14")
    gated = make_signal(f, lab, small["close"], "rsi_14",
                        gate=r, gate_values=("vol_high",))
    assert gated["raw_score"][r != "vol_high"].isna().all()
    assert gated["position"].abs().sum() <= ungated["position"].abs().sum()


def test_make_signal_can_calibrate_inside_a_training_window(rng, small):
    """A threshold, a direction and a bootstrap verdict are fitted quantities. If they are
    fitted on the same labels the backtest then trades, the out-of-sample result is not
    out-of-sample - which is the single thing this whole harness is meant to measure.

    The construction is a sign reversal halfway through: a whole-sample polarity estimate is
    zero, so without a seam the feature is untradeable and the researcher sees a null. With a
    seam, the first half's edge is estimated honestly and positions are still returned for the
    full index, including the unseen second half.
    """
    idx = small.index[:40000]
    mid = idx[len(idx) // 2]
    score = pd.Series(rng.standard_normal(len(idx)), index=idx)
    half = np.arange(len(idx)) < len(idx) // 2
    lab = pd.Series(np.where(half, 0.02, -0.02) * score.to_numpy()
                    + rng.standard_normal(len(idx)) * 0.01, index=idx)
    f = pd.DataFrame({"flip": score})
    price = small["close"].reindex(idx)

    blind = make_signal(f, lab, price, "flip", transform="raw")
    assert blind["direction"].iloc[0] == 0.0, "a reversal averages to no polarity at all"
    assert blind["position"].abs().sum() == 0.0

    seam = make_signal(f, lab, price, "flip", transform="raw", calib_end=mid)
    assert seam.index.equals(idx), "the seam must not truncate the returned position path"
    assert seam["direction"].iloc[0] == 1.0, "the training half is unambiguously positive"
    assert (seam["threshold"] == seam["threshold"].iloc[0]).all()
    # the invariant: calibrating with a seam is identical to handing over only the train slice
    train = make_signal(f, lab.loc[:mid], price, "flip", transform="raw")
    assert seam["threshold"].iloc[0] == train["threshold"].iloc[0]
    assert seam["threshold_lo"].iloc[0] == train["threshold_lo"].iloc[0]
    # and it must differ from what fitting on everything would have picked, or the seam is
    # decorative - here everything finds nothing, so any number would do
    assert seam["position"].abs().sum() > 0
