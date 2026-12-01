import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpharesearch import market_structure as ms

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ss():
    spec = importlib.util.spec_from_file_location(
        "sr_spotcheck", str(ROOT / "scripts" / "sr_spotcheck.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_zone_events_group_ordering_and_one_fresh_per_zone(ss, small):
    z = ms.swing_zones(small, k=3)
    ev = ss.zone_events(small, z)
    assert not ev.empty
    assert set(ev["group"]) <= {"fresh", "mitigated", "broken"}
    for zid, g in ev.groupby("zone_id"):
        assert (g["group"] == "fresh").sum() <= 1
        assert g["touch_pos"].is_monotonic_increasing
        fresh = g[g["group"] == "fresh"]
        if len(fresh):
            assert fresh["touch_pos"].iloc[0] == g["touch_pos"].min()


def test_zone_events_follow_is_side_signed_and_bounded(ss, small):
    z = ms.swing_zones(small, k=3)
    ev = ss.zone_events(small, z)
    sub = ev.dropna(subset=["follow3"])
    assert (np.sign(sub["follow3"]) == np.sign(sub["fwd3"]) * np.sign(sub["side"])).all()
    # a tradable event's forward window must stay clear of the day's flat buffer
    spans_first, spans_last = ss.day_spans(small)
    last_of = {d: l for d, l in zip(range(len(spans_first)), spans_last)}
    day_last = (pd.Series(np.arange(len(small)))
                .groupby(small["trading_day"].to_numpy()).transform("max").to_numpy())
    from alpharesearch import config
    for r in sub.itertuples():
        assert r.touch_pos + 3 <= day_last[r.touch_pos] - config.FLAT_BUFFER_BARS


def test_zone_control_returns_group_means_and_paired_table(ss, small):
    z = ms.swing_zones(small, k=3)
    ev, gm, pr = ss.zone_control(small, z, quiet=True)
    assert set(gm.columns) >= {"kind", "group", "n", "mean_follow3", "t_vs0"}
    assert (gm["n"] >= 10).all()
    if len(pr):
        assert set(pr.columns) >= {"kind", "contrast", "n_pairs", "diff", "t"}
        assert (pr["contrast"] == "fresh - mitigated").all()


def test_zone_control_fresh_group_exists(ss, small):
    z = ms.swing_zones(small, k=3)
    ev, gm, pr = ss.zone_control(small, z, quiet=True)
    assert "fresh" in set(gm["group"]) or (ev["group"] == "fresh").sum() >= 10
