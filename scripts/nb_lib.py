"""Cell builders for the XAUUSD alpha research report, and the gate that assembles them.

The notebook is generated rather than hand-edited for two reasons. A .ipynb is JSON with
execution output interleaved, so a hand-edit produces diffs nobody can review; and the
report's value is that each markdown claim traces to a specific computed table, which is
only checkable if the prose and the code that produces it sit next to each other in a file
a person can read.

`check()` is the reason this is worth doing. A code cell in a builder script is a string: no
linter sees it, no import checker sees it, and pytest never runs it. A typo surfaces twenty
minutes into `nbconvert --execute`, after the expensive cells have already run. Compiling
every cell at assembly time turns that into an immediate failure with the cell number and the
syntax error, before a kernel is started.
"""

import nbformat as nbf


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip("\n"))


def code(source: str):
    return nbf.v4.new_code_cell(source.strip("\n"))


def setup_cells() -> list:
    """One import surface for the whole report.

    Sections must not re-import or re-load their own inputs: a cell that quietly rebuilds
    `bars` with a different filter is the reason two sections of a report can disagree and
    both look internally correct.
    """
    return [
        md("""# XAUUSD Intraday Alpha Research

**Question:** does a cost-aware, strictly intraday (open-and-close-same-day, 5-15 minute
bars) statistical edge exist in spot gold, and is it large enough to justify a paper-trading
stage?

**Posture:** this is a falsification exercise, not a demonstration. Every number is reported
net of cost, out-of-sample where the design allows it, and against a trend-beta control -
gold rose roughly 113% across this sample, so a long-biased momentum signal would produce an
impressive Sharpe by accident. A section that cannot reject the null says so.

Read §1 for the verdict, §5 for how the numbers were produced, and §24 for what this design
cannot see.
"""),
        code('''import pathlib
import sys

ROOT = pathlib.Path("..").resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpharesearch import config
from alpharesearch import data as D
from alpharesearch import evaluation as E
from alpharesearch import feature_stability as FS
from alpharesearch import features as F
from alpharesearch import market_structure as MS
from alpharesearch import regime as R
from alpharesearch import signals as S
from alpharesearch import stationarity as ST

CACHE = pathlib.Path(config.CACHE_DIR)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:,.4g}")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.25})
print(f"alpharesearch from {pathlib.Path(config.__file__).parent}")
print(f"cache dir {CACHE}  exists={CACHE.is_dir()}")'''),
        code('''# The cache is the single source of truth for every section. Verifying it here rather
# than trusting it: a parquet built against a different CSV or a different cost assumption
# is a different experiment, and reading it silently is how a stale conclusion survives a
# parameter change. build_cache.verify() owns that logic, so the notebook calls it instead
# of reimplementing the hash comparison and drifting from it.
import importlib.util as _ilu
import json as _json

_spec = _ilu.spec_from_file_location("build_cache", ROOT / "scripts" / "build_cache.py")
_bc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_bc)
assert _bc.verify() == 0, "cache is stale or incomplete - run scripts/build_cache.py first"

_man = _json.loads((CACHE / "manifest.json").read_text())
print(f"built {_man['created_utc']} in {_man['elapsed_s']}s | "
      f"{_man['rows']:,} bars | {_man['trading_days']} trading days | "
      f"{len(_man['features_kept'])}/{len(_man['features_in'])} features survived the "
      f"stationarity gate")
print(f"cost model (COMEX MGC, {config.CONTRACT_OZ:.0f} oz, tick ${config.TICK_VALUE_USD:.2f}): "
      f"${config.COST_PER_SIDE_CONTRACT:.2f}/side, ${config.COST_ROUNDTURN_CONTRACT:.2f} round turn "
      f"(${config.COST_ROUNDTURN:.2f}/oz)")'''),
        code('''def load(name):
    """Load a cached frame, restoring the timestamp index where one exists."""
    df = pd.read_parquet(CACHE / f"{name}.parquet")
    if "datetime" in df.columns:
        df = df.set_index("datetime").sort_index()
    return df

bars = load("bars")
feat = load("features")
gated = load("features_stationary")
labels = load("labels")
regimes = load("regimes")
stat = load("stationarity")
if "feature" in stat.columns:
    stat = stat.set_index("feature")

print(f"bars    {bars.shape}  {bars.index.min()} -> {bars.index.max()}")
print(f"feat    {feat.shape}  {feat.isna().mean().mean():.1%} mean NaN")
print(f"gated   {gated.shape}  (stationarity survivors, each on its selected transform)")
print(f"labels  {labels.shape}  {list(labels.columns)}")
print(f"regimes {regimes.shape}  {list(regimes.columns)}")

LABEL = labels[f"label_{config.PRIMARY_HORIZON}"]
TRADING_DAY = bars["trading_day"]
CLOSE = bars["close"]
# Recompute the fold split from the same function build_cache used, so each fold carries both
# the positional train/test arrays the signal cells index with AND the day labels the design
# cells display. The manifest stores day metadata only, not positions, so reading FOLDS from
# it alone would leave every .iloc[f["train"]] cell without a key. Same defaults, same split.
FOLDS = [{"fold": f["fold"], "train": f["train_pos"], "test": f["test_pos"],
          "train_days": f["train_days"], "test_days": f["test_days"],
          "n_train": f["n_train"], "n_test": f["n_test"]}
         for f in E.purged_walk_forward(TRADING_DAY)]
assert len(FOLDS) == len(_man["folds"]), (
    f"recomputed {len(FOLDS)} folds but the manifest built {len(_man['folds'])} - "
    "purged_walk_forward defaults changed since the cache was built")'''),
    ]


def check(cells) -> list[str]:
    """Compile every code cell. Returns a list of human-readable failures."""
    bad = []
    for i, c in enumerate(cells):
        if c.cell_type != "code":
            continue
        try:
            compile(c.source, f"<cell {i}>", "exec")
        except SyntaxError as exc:
            bad.append(f"cell {i}: line {exc.lineno}: {exc.msg}\n"
                       f"    {(exc.text or '').strip()[:120]}")
    return bad


def flatten(parts: list[list]) -> list:
    """Concatenate the cell lists returned by the per-part builder modules."""
    out = []
    for p in parts:
        out.extend(p())
    return out
