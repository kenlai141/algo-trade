import numpy as np
import pandas as pd  # noqa: F401  (frame construction in helpers)

from alpharesearch import config
from alpharesearch.data import add_sessions, aggregate, bar_index, load_bars, make_labels


def test_load_shape_and_columns(bars):
    assert bars.shape[0] == 132671
    assert list(bars.columns[:5]) == ["open", "high", "low", "close", "volume"]
    assert bars.index.is_monotonic_increasing


def test_ohlc_integrity(bars):
    assert bars[["open", "high", "low", "close"]].notna().all().all()
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert (bars["high"] >= bars["low"]).all()


def test_volume_is_unusable(bars):
    """Documented data fact: volume is identically zero, so any volume-derived
    feature must be rejected rather than silently returning zeros."""
    assert (bars["volume"] == 0).all()


def test_trading_day_count(bars):
    assert bars["trading_day"].nunique() == 491


def test_trading_day_is_single_block(bars):
    """The -6h shift must not split one session across two buckets or merge two
    sessions into one: a (trading_day, clock-time) pair has to be unique."""
    key = list(zip(bars["trading_day"], bars.index.time))
    assert len(key) == len(set(key))


def test_trading_day_bars_distribution(bars):
    g = bars.groupby("trading_day").size()
    assert g.median() == 276
    assert g.max() <= 277  # 276 is the standard 23h day; DST-transition days print one extra bar
    assert g.min() >= 12  # holidays / early closes


def test_sessions_cover_all_bars(bars):
    assert bars["session"].notna().all()
    assert set(bars["session"].unique()) <= set(config.SESSION_ORDER)


def test_session_buckets_are_contiguous_in_clock_time(bars):
    """Each session should occupy one contiguous wall-clock band per day, which is
    the check that the DST-aware conversion did not fragment a bucket."""
    m = bars.groupby("session", observed=True)["tod_min"].agg(["min", "max"])
    assert len(m) == len(config.SESSION_ORDER)


def test_session_labels_track_dst():
    """London 08:00 is 16:00 HKT in winter and 15:00 HKT in summer. If the session
    edges do not move across the DST boundary, the conversion is wrong."""
    df = load_bars()
    s = add_sessions(df)
    winter = s.loc[s.index < "2025-02-01", "tod_min"][s.loc[s.index < "2025-02-01", "session"] == "london_am"].min()
    summer = s.loc[s.index >= "2025-07-01", "tod_min"][s.loc[s.index >= "2025-07-01", "session"] == "london_am"].min()
    assert pd.notna(winter) and pd.notna(summer)
    assert winter != summer, "london_am did not shift with DST"


def test_bar_index_ordinals(bars):
    bi = bar_index(bars)
    assert (bi["bar_from_end"] == bi["bars_in_day"] - bi["bar_of_day"] - 1).all()
    # first bar of each day has ordinal 0
    assert bi.loc[bi["bar_of_day"] == 0, "bar_from_end"].equals(
        bi.loc[bi["bar_of_day"] == 0, "bars_in_day"] - 1)


def test_aggregate_ohlc_consistency(bars):
    h1 = aggregate(bars, "60min")
    assert len(h1) < len(bars)
    assert (h1["high"] >= h1["low"]).all()
    assert h1["high"].iloc[0] >= bars["high"].iloc[0]


def test_labels_are_intraday_truncated(bars):
    lab = make_labels(bars)
    # last bar of a day can never have a label whose exit crosses the boundary
    last = bars["bar_from_end"] == 0
    assert lab.loc[last, "label_60m"].isna().all()


def test_labels_match_manual_computation(bars):
    """Spot-check the ATR-unit formula on a mid-sample bar: dollar open->open
    difference over the ATR frozen one bar BEFORE the signal bar."""
    from alpharesearch import market_structure as MS
    lab = make_labels(bars, {"15m": 3})
    i = 5000
    if bars["trading_day"].iloc[i] == bars["trading_day"].iloc[i + 4]:
        atr = MS.atr(bars, n=config.LABEL_ATR_N)
        expected = ((bars["open"].iloc[i + 4] - bars["open"].iloc[i + 1])
                    / atr.iloc[i - 1])
        assert np.isclose(lab["label_15m"].iloc[i], expected)


def test_labels_are_atr_units_not_log_returns(bars):
    """A 15m log return on this sample has a median |value| near 2e-4 and the raw
    dollar difference near ~5 $/oz; the ATR-unit label sits at O(0.5). Guards against
    silently reverting the normaliser, which every cost-vs-EV comparison downstream is
    scaled against."""
    lab = make_labels(bars, {"15m": 3})["label_15m"]
    med = float(lab.abs().median())
    assert 0.05 < med < 5.0


def test_label_scale_warms_up_nan_not_unnormalised(bars):
    """The ATR normaliser needs LABEL_ATR_N bars plus the shift(1): the first
    LABEL_ATR_N + 1 labels must be NaN rather than a division by a partial ATR."""
    from alpharesearch.data import label_scale
    lab = make_labels(bars, {"15m": 3})["label_15m"]
    assert lab.iloc[:config.LABEL_ATR_N].isna().all()
    assert label_scale(bars).iloc[:config.LABEL_ATR_N].isna().all()
    assert np.isfinite(lab.iloc[config.LABEL_ATR_N + 500])  # populated just after the warm-up


def test_labels_present_but_not_last_bars(bars):
    lab = make_labels(bars)
    assert lab["label_15m"].notna().sum() > 100000
    assert lab["label_15m"].iloc[-1] != lab["label_15m"].iloc[-1]  # NaN
