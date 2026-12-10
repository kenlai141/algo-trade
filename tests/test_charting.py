import numpy as np
import pandas as pd

from alpharesearch.charting import candle_data, UP, DOWN


def _bars():
    idx = pd.date_range("2025-03-03 06:00", periods=2, freq="5min")
    return pd.DataFrame({"open": [100.0, 102.0], "high": [101.0, 103.0],
                         "low": [99.0, 101.0], "close": [100.5, 101.5],
                         "volume": [0.0, 0.0]}, index=idx)


def test_candle_data_shapes_and_direction():
    d = candle_data(_bars())
    assert (d["top"][0], d["bottom"][0]) == (100.5, 100.0)   # up bar
    assert (d["top"][1], d["bottom"][1]) == (102.0, 101.5)   # down bar
    assert list(d["color"]) == [UP, DOWN]
    # right edge is one bar width (5 min) past the timestamp
    assert d["right"][0] - d["left"][0] == np.timedelta64(5 * 60 * 10**6, "ns")
    assert d["stamp"][0].startswith("2025-03-03 06:00")


def test_candle_data_empty():
    empty = _bars().iloc[:0]
    d = candle_data(empty)
    assert len(d["open"]) == 0
