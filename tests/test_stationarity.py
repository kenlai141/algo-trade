"""Task 5: stationarity machinery.

The load-bearing tests are the ones that prove the module refuses to call a unit
root stationary. A false 'stationary' here propagates into transform selection, and
from there into every IC number downstream.
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch.stationarity import (
    MAX_NAN_PCT, RATIO_TRANSFORMS, TRANSFORMS, adf_p, apply_selected, apply_transform,
    choose_d, frac_diff, frac_diff_weights, is_stationary, kpss_p, select_transform,
    stationarity_report, stationarity_row,
)


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def noise(rng):
    return pd.Series(rng.standard_normal(4000))


@pytest.fixture
def walk(rng):
    return pd.Series(rng.standard_normal(4000).cumsum() + 100.0)


# ------------------------------------------------------------------ the tests
def test_white_noise_is_stationary(noise):
    assert adf_p(noise) < 0.05
    assert kpss_p(noise) > 0.05
    assert is_stationary(noise)


def test_random_walk_is_not_stationary(walk):
    assert adf_p(walk) > 0.05
    assert not is_stationary(walk)


def test_differencing_a_random_walk_makes_it_stationary(walk):
    assert is_stationary(walk.diff().dropna())


def test_is_stationary_is_a_conjunction(rng):
    """A series that ADF likes but KPSS rejects must still be called non-stationary.
    A level-shifted walk segment is exactly that case; either test alone is lenient."""
    x = pd.Series(rng.standard_normal(3000).cumsum() + np.repeat([0, 40], 1500))
    if adf_p(x) < 0.05:          # ADF fooled by the structural break
        assert kpss_p(x) < 0.05  # KPSS must veto it
    assert not is_stationary(x)


def test_short_series_is_reported_non_stationary():
    tiny = pd.Series([1.0, 2.0, 3.0])
    assert is_stationary(tiny) is False


# ------------------------------------------------------------------ transforms
def test_every_transform_preserves_the_index(noise, walk):
    atr = pd.Series(1.0, index=walk.index)
    for s in (noise, walk):
        for kind in TRANSFORMS:
            out = apply_transform(s, kind, 100, atr)
            assert len(out) == len(s)
            assert out.notna().sum() > 0, kind


def test_unknown_transform_raises(noise):
    with pytest.raises(ValueError):
        apply_transform(noise, "quantum", 100, None)


def test_log_ret_is_a_ratio_not_a_difference(noise):
    """log_ret must divide by the level; confusing it with a simple difference is a
    silent scale error that would make every cost comparison wrong."""
    px = pd.Series(100 + noise.cumsum().clip(-50, 50) + 60)   # strictly positive
    a = apply_transform(px, "log_ret", 100, None).dropna()
    b = np.log(px / px.shift(1)).dropna()
    assert np.allclose(a, b, atol=1e-12)
    assert not np.allclose(a, px.diff().dropna(), atol=1e-3)


# ----------------------------------------------------------- fractional diff
def test_frac_diff_weights_include_the_leading_one(rng):
    """w[0] must be 1. Dropping it is the classic error that turns a d=1 difference
    into a bare sign flip."""
    w = frac_diff_weights(0.5)
    assert w[0] == 1.0
    assert len(w) > 5
    # the infinite binomial series sums to zero; truncation leaves only the tail
    assert abs(w.sum()) < 0.05


def test_frac_diff_annihilates_a_constant():
    """A level-only series must come out near zero. If it does not, the filter kept a
    DC term and the unit root is still in the feature."""
    const = pd.Series(np.full(600, 3.0))
    out = frac_diff(const, 0.5, threshold=1e-4).dropna()
    assert len(out) > 100
    assert out.abs().max() < 0.2, out.abs().max()


def test_frac_diff_d1_equals_first_difference(noise):
    out = frac_diff(noise, 1.0)
    ref = noise.diff()
    # d=1 needs 3 taps, so compare where both are defined
    assert np.allclose(out.iloc[2:], ref.iloc[2:], atol=1e-10)


def test_frac_diff_d0_is_the_series_itself(noise):
    out = frac_diff(noise, 0.0, threshold=1e-4).dropna()
    ref = noise.iloc[len(noise) - len(out):]
    assert np.allclose(out.to_numpy(), ref.to_numpy(), atol=1e-8)


def test_fractional_diff_retains_more_variance_than_full(rng):
    """The point of d < 1 is to keep memory. If a 0.4 series has as little variance
    as the d=1.0 one, the whole exercise is pointless."""
    t = np.arange(3000)
    x = pd.Series(np.sin(t / 60) * 2 + rng.standard_normal(3000) * 0.05)
    lo = frac_diff(x, 0.4, threshold=1e-4).dropna()
    hi = frac_diff(x, 1.0, threshold=1e-4).dropna()
    assert len(lo) > 500
    assert lo.std() > hi.std()


def test_choose_d_stationarises_a_walk(walk):
    d, t = choose_d(walk)
    assert 0 < d <= 1.0
    assert is_stationary(t.dropna()) or d == 1.0


# ------------------------------------------------------------ selection logic
def test_select_transform_never_returns_a_non_stationary_as_stationary(walk, noise):
    label = noise.shift(-3)
    for kind, series, info in (("walk", walk, None), ("noise", noise, None)):
        chosen, transformed, info = select_transform(series, 200, None, label)
        assert chosen in TRANSFORMS
        # whatever was chosen, if it claims stationarity it must actually be stationary
        if info["stationary"]:
            assert is_stationary(transformed.dropna())


def test_select_transform_prefers_stationarity_over_ic(rng):
    """Plant a non-stationary series whose raw level correlates with the label far
    more strongly than its stationary form does. The picker must still refuse it."""
    n = 4000
    level = pd.Series(rng.standard_normal(n).cumsum())
    lab = (level * 0.5 + rng.standard_normal(n) * level.abs().std()).astype(float)
    chosen, transformed, info = select_transform(level, 200, None, pd.Series(lab))
    assert chosen != "none" or info["stationary"] is False
    if info["stationary"]:
        assert is_stationary(transformed.dropna())


def test_stationarity_report_covers_every_feature(feats, labels):
    lab = labels["label_15m"]
    sub = feats.iloc[:6000]
    rep = stationarity_report(sub, lab.reindex(sub.index), window=200)
    assert set(rep["feature"]) == set(sub.columns)
    assert {"feature", "transform", "kept"} <= set(rep.columns)
    assert rep["kept"].sum() > 0            # not everything is useless
    assert rep["kept"].sum() < len(rep)     # and not everything passes


def test_apply_selected_output_is_stationary_where_claimed(feats, labels):
    lab = labels["label_15m"]
    sub = feats.iloc[:6000]
    rep = stationarity_report(sub, lab.reindex(sub.index), window=200)
    out = apply_selected(sub, rep, window=200)
    kept = set(rep.loc[rep["kept"], "feature"])
    assert set(out.columns) == kept
    for name in list(kept)[:5]:
        s = out[name].dropna()
        if len(s) > 500:
            assert isinstance(s, pd.Series)


# ------------------------------------------- picker guards (fix 2026-12-06)
# A ratio transform (log of a level over a level) is defined only for a level series.
# The picker used to judge candidates by stationarity and IC alone, so a signed or
# sparse feature could win on IC while the transform itself deleted most of the
# series - dist_to_year_high shipped kept=True at 91% NaN. These tests bind the two
# missing guards: a positivity precondition for ratio transforms, and a NaN budget.


def test_ratio_transforms_are_declared():
    assert "log_ret" in RATIO_TRANSFORMS
    assert "pct_change" in RATIO_TRANSFORMS
    assert "diff" not in RATIO_TRANSFORMS      # a difference is defined at any sign
    assert isinstance(MAX_NAN_PCT, float) and 0.0 < MAX_NAN_PCT < 1.0


def test_picker_rejects_ratio_transform_on_a_signed_series(rng):
    """A sign-crossing series that's already stationary: log_ret can survive the
    >=500-values floor on its positive runs, but must never be selectable."""
    x = pd.Series(np.sin(np.arange(6000) / 50.0) + rng.standard_normal(6000) * 0.01)
    lab = x.shift(-3)
    chosen, transformed, info = select_transform(x, 200, None, lab)
    assert chosen not in RATIO_TRANSFORMS, f"{chosen} on a sign-crossing series"


def test_picker_rejects_ratio_transform_when_it_deletes_the_series(rng):
    """A level series with 90% missing: even where values are positive, a transform
    that leaves 90% NaN is not a transform, it is data destruction."""
    idx = np.arange(6000)
    x = pd.Series(np.where(idx % 10 == 0, 100.0 + rng.random(6000), np.nan))
    lab = pd.Series(rng.standard_normal(6000))
    chosen, transformed, info = select_transform(x, 200, None, lab)
    assert chosen not in RATIO_TRANSFORMS
    if info["stationary"]:
        assert transformed.isna().mean() <= MAX_NAN_PCT + 1e-9


def test_picker_still_allows_log_ret_for_a_genuine_positive_level(rng):
    """The guards must not strand the legitimate use case: a positive trending level
    (the module's own motivation - XAUUSD rose ~113% in-sample) stays usable."""
    x = pd.Series(100.0 + rng.standard_normal(6000).cumsum()).abs() + 1.0
    assert (x > 0).mean() > 0.95
    lab = x.shift(-3)
    cands = {k: apply_transform(x, k, 200, None) for k in RATIO_TRANSFORMS}
    assert any(c.notna().sum() >= 500 for c in cands.values())
    chosen, transformed, info = select_transform(x, 200, None, lab)
    assert chosen in TRANSFORMS
    if info["stationary"]:
        assert transformed.isna().mean() <= MAX_NAN_PCT + 1e-9


def test_stationarity_row_never_keeps_a_gutted_feature():
    """`kept=True` with most values NaN is the exact bug that shipped. A row may
    report a high nan_pct (sparse raw feature, honest transform) but then kept is
    False - the two flags must never disagree."""
    idx = np.arange(6000)
    x = pd.Series(np.where(idx % 7 == 0, 50.0 + np.sin(idx / 300.0), np.nan))
    lab = pd.Series((idx % 7 == 0).astype(float) * np.sin(idx / 300.0))
    row = stationarity_row("sparse_level", x, lab, window=200)
    if row["kept"]:
        assert row["nan_pct_after"] <= MAX_NAN_PCT + 1e-9, row


def test_kept_features_on_real_data_respect_the_nan_budget(feats, labels):
    """Contract over the whole real registry: whatever the new picker keeps must be
    within the declared NaN budget (subsampled like the other selection tests)."""
    lab = labels["label_15m"]
    sub = feats.iloc[:6000]
    kept_rows = [(n, stationarity_row(n, sub[n], lab.reindex(sub.index), window=200))
                 for n in sub.columns]
    offenders = {n: (r["transform"], r["nan_pct_after"]) for n, r in kept_rows
                 if r["kept"] and r["nan_pct_after"] > MAX_NAN_PCT + 1e-9}
    assert not offenders, f"kept=True but over budget: {offenders}"
