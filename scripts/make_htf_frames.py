"""Resample the 2-year XAUUSD M5 root into higher-timeframe frames for the level studies.

The reverse-then-sweep hypothesis lives at HIGHER timeframe key levels: the "liquidity" being
swept is the stop cluster resting beyond an H1/H4/daily swing or a prior-day/weekly extreme,
not a 1-minute bar's tick. counter_color_study.py runs on whatever frame --path points at, so
this just materialises those frames (same CSV schema as the M5 root: datetime,open,high,low,
close,volume) into data/htf/ for it to consume.

    .venv/Scripts/python.exe scripts/make_htf_frames.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import data as D  # noqa: E402

SRC = ROOT / "XAUUSD_M5_HKT.csv"
OUT_DIR = ROOT / "data" / "htf"
RULES = {"M15": "15min", "H1": "1h", "H4": "4h", "D1": "1D"}


def main() -> None:
    m5 = D.load_bars(str(SRC))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, rule in RULES.items():
        agg = D.aggregate(m5, rule)
        agg.index.name = "datetime"
        out = OUT_DIR / f"XAUUSD_{label}_HKT.csv"
        agg.to_csv(out)
        print(f"{label:>4}: {len(agg):>7,} bars   {agg.index[0]} .. {agg.index[-1]}  -> {out}")


if __name__ == "__main__":
    main()
