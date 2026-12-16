"""Compute features, labels, regimes and the heavy diagnostics once; persist to parquet.

Every notebook section reads these files instead of recomputing, so a section cannot
accidentally run the same estimator with different arguments than the section before it.
Two copies of a number that disagree is the worst kind of research bug: both look
plausible and neither is wrong in an obvious way.

The independent, CPU-bound blocks run in a ProcessPoolExecutor:
  * the stationarity sweep  - ~7 transforms x 2 unit-root tests x every feature
  * the HMM per fold        - one fit per walk-forward training window
  * the IC / decay sweep    - one rolling-Spearman scan per horizon
  * fold stability, redundancy, effective dimensionality

Workers do not receive the data as an argument. Each one loads the parquet artifact once
in its initializer and then takes only a small task key (a feature name, a fold number).
Pickling a 40 MB frame five times to five processes is not expensive enough to notice, but
it is expensive enough to be wrong: it means the process computed on a *copy* transported
through a pipe rather than on the file the notebook will read, and those two can differ
when a dtype or an index name does not survive the round trip.

Everything is seeded, so a rebuild is reproducible and a changed number means a changed
input rather than a changed roll. The manifest is written LAST and is the commit record:
if it exists, every artifact it names exists and derives from the CSV whose sha256 it
stores. `--verify` re-checks that without recomputing, which is what the notebook's
opening cell depends on.

Usage:
    .venv/bin/python scripts/build_cache.py            # build (refuses if current)
    .venv/bin/python scripts/build_cache.py --force    # rebuild anyway
    .venv/bin/python scripts/build_cache.py --verify   # integrity check only
"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Cap BLAS threads before numpy is imported. Ten worker processes each spawning ten
# OpenBLAS threads on a ten-core box is not parallelism, it is contention: the sweep gets
# slower as workers are added and the timings recorded here become meaningless.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from alpharesearch import config  # noqa: E402
from alpharesearch import data as D  # noqa: E402
from alpharesearch import evaluation as E  # noqa: E402
from alpharesearch import feature_stability as FS  # noqa: E402
from alpharesearch import features as F  # noqa: E402
from alpharesearch import market_structure as MS  # noqa: E402
from alpharesearch import regime as R  # noqa: E402
from alpharesearch import signals as S  # noqa: E402
from alpharesearch import stationarity as ST  # noqa: E402

CACHE = Path(config.CACHE_DIR)
MANIFEST = CACHE / "manifest.json"
ARTIFACTS = ("bars", "features", "features_stationary", "labels", "regimes",
             "stationarity", "ic", "decay", "fold_stability", "redundancy")

# Config knobs that change the *answer*, not just the presentation. A cache built with a
# different purge or horizon is not a slightly older version of this one, it is a different
# experiment, and reading it silently is how a stale conclusion outlives a parameter change.
# NOTE: the cost model (COMEX MGC commission/fees/slippage) is deliberately NOT tracked here.
# Every cached artifact (bars, features, labels, regimes, stationarity, ic, decay, redundancy,
# fold_stability) is a pure price/return statistic; cost enters only at backtest/eval time in
# the notebooks and RL, so a cost-constant change must not force a multi-minute cache rebuild.
TRACKED = ("TRADING_DAY_SHIFT", "PRIMARY_HORIZON", "MAX_HORIZON_BARS", "FLAT_BUFFER_BARS",
           "N_FOLDS", "MIN_TRAIN_DAYS", "PURGE_BARS", "EMBARGO_BARS", "IC_WINDOW",
           "IC_STEP", "WINSOR_PCT", "ZSCORE_WINDOW", "RANK_WINDOW", "MAX_NAN_FFILL",
           "BARS_PER_DAY", "HMM_STATES", "HMM_MIN_DWELL", "REDUNDANCY_THRESH",
           "VOL_TARGET_PER_BAR", "SIZE_CAP", "LABEL_ATR_N")

_CTX: dict = {}


def csv_sha256(path: str | None = None) -> str:
    p = Path(path or config.DATA_PATH)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------ worker context
def _compact_positions(pos) -> list:
    """[start, stop] when the split is one contiguous run, otherwise the full list.

    purged_walk_forward emits aranges, so writing every index as JSON text costs 4 MB of
    manifest and a parse per read. Falling back to the explicit list when contiguity does
    not hold is what makes the compact form safe rather than a lucky assumption.
    """
    a = np.asarray(pos, dtype=int)
    if len(a) == 0:
        return [0, 0]
    if (np.diff(a) == 1).all():
        return [int(a[0]), int(a[-1]) + 1]
    return a.tolist()


def _expand_positions(spec) -> np.ndarray:
    if len(spec) == 2 and isinstance(spec[0], int) and isinstance(spec[1], int):
        return np.arange(spec[0], spec[1])
    return np.asarray(spec, dtype=int)


def _init_raw(cache_dir: str) -> None:
    """Worker startup: load the raw feature frame + labels + the ATR used to normalise."""
    p = Path(cache_dir)
    bars = pd.read_parquet(p / "bars.parquet")
    bars = bars.set_index(bars.columns[0])
    feat = pd.read_parquet(p / "features.parquet")
    labs = pd.read_parquet(p / "labels.parquet")
    _CTX["bars"] = bars
    _CTX["close"] = bars["close"]
    _CTX["feat"] = feat.set_index(feat.columns[0])
    _CTX["labels"] = labs.set_index(labs.columns[0])
    _CTX["y"] = _CTX["labels"][f"label_{config.PRIMARY_HORIZON}"]
    # same call the parent makes, on the same frame, so the atr_norm candidate is tested
    # against identical numbers in both paths
    _CTX["atr"] = MS.atr(bars, 14)


def _init_gated(cache_dir: str) -> None:
    """Worker startup for the post-gate blocks: reads the frame §7 selected, not the raw one."""
    _CTX["gated"] = pd.read_parquet(Path(cache_dir) / "features_stationary.parquet").pipe(
        lambda d: d.set_index(d.columns[0]))
    # hmm_regime fits on the raw close series, not the gated frame, so the post-gate
    # workers still need the price column; _init_raw loads it for the stationarity phase
    # but each initializer runs in a fresh worker, so duplicating it here is required.
    bars = pd.read_parquet(Path(cache_dir) / "bars.parquet")
    _CTX["close"] = bars.set_index(bars.columns[0])["close"]
    labs = pd.read_parquet(Path(cache_dir) / "labels.parquet")
    _CTX["labels"] = labs.set_index(labs.columns[0])
    _CTX["y"] = _CTX["labels"][f"label_{config.PRIMARY_HORIZON}"]
    _CTX["folds"] = folds = json.loads((Path(cache_dir) / "folds.json").read_text())
    # a bare KeyError here is genuinely confusing, because child processes re-import this
    # module from disk while a build is running - edit the script mid-flight and the workers
    # come up on a newer schema than the folds.json the parent wrote
    if folds and "train" not in folds[0]:
        raise RuntimeError(
            f"folds.json is an older schema (keys {sorted(folds[0])}); "
            "rerun build_cache.py --force to regenerate it")
    _CTX["train"] = {f["fold"]: _expand_positions(f["train"]) for f in folds}
    _CTX["test"] = {f["fold"]: _expand_positions(f["test"]) for f in folds}


# ------------------------------------------------------- worker tasks
# Module level and picklable by name: under spawn (the safe start method on macOS once
# threads exist) the child re-imports this module and looks these up by qualified name.
def _task_stationarity(name: str) -> dict:
    return ST.stationarity_row(name, _CTX["feat"][name], _CTX["y"], _CTX["atr"],
                               config.ZSCORE_WINDOW)


def _task_hmm(fold: int) -> tuple[int, pd.Series]:
    close = _CTX["close"]
    mask = pd.Series(False, index=close.index)
    mask.iloc[_CTX["train"][fold]] = True
    out = R.hmm_regime(close, n_states=config.HMM_STATES, train_mask=mask, seed=0)
    return fold, out["hmm_state"]


def _task_ic(horizon: str) -> tuple[str, pd.DataFrame]:
    tbl = E.ic_by_column(_CTX["gated"], _CTX["labels"][f"label_{horizon}"],
                         win=config.ZSCORE_WINDOW, window=config.IC_WINDOW,
                         step=config.IC_STEP)
    return horizon, tbl


def _task_decay(horizon: str) -> tuple[str, pd.DataFrame]:
    """Alpha decay of each feature at this horizon, on the same z-score the IC table used."""
    out = []
    lab = _CTX["labels"][f"label_{horizon}"]
    for name in _CTX["gated"].columns:
        z = S.zscore_causal(_CTX["gated"][name], config.ZSCORE_WINDOW)
        d = E.decay_curve(z, pd.DataFrame({horizon: lab}))
        if d.empty:
            continue
        out.append(d.assign(feature=name, horizon=horizon))
    return horizon, (pd.concat(out, ignore_index=True) if out else pd.DataFrame())


def _task_stability(_: str = "x") -> pd.DataFrame:
    pairs = [(_CTX["train"][f["fold"]], _CTX["test"][f["fold"]]) for f in _CTX["folds"]]
    return FS.fold_stability(_CTX["gated"], _CTX["y"], pairs)


def _task_redundancy(_: str = "x"):
    kept, dropped, groups = FS.cluster_redundant(_CTX["gated"], _CTX["y"])
    return kept, dropped, groups, FS.effective_dimensions(_CTX["gated"])


# ------------------------------------------------------------- plumbing
def _write(name: str, frame: pd.DataFrame) -> None:
    frame.to_parquet(CACHE / f"{name}.parquet")


def _phase(tasks, fn, workers, init, label, timings):
    """Run one parallel block, timing it, and report throughput rather than just elapsed."""
    t = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=init,
                                 initargs=(str(CACHE),)) as ex:
            out = list(ex.map(fn, tasks))
    else:
        init(str(CACHE))
        out = [fn(x) for x in tasks]
    timings[label] = round(time.perf_counter() - t, 2)
    print(f"  {label:<14} {len(tasks):>4} tasks  {timings[label]:>7.2f}s")
    return out


def build(workers: int, force: bool) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    src_hash = csv_sha256()
    cfg_now = {k: getattr(config, k) for k in TRACKED}

    if MANIFEST.exists() and not force:
        prev = json.loads(MANIFEST.read_text())
        if prev.get("csv_sha256") == src_hash and prev.get("config") == cfg_now:
            print(f"cache is current ({MANIFEST}); pass --force to rebuild")
            return 0

    t_all = time.perf_counter()
    timings: dict[str, float] = {}

    # ---- 1. the aligned base. Every downstream artifact is keyed on this index, so it is
    # derived once here and never re-created in a notebook cell.
    t = time.perf_counter()
    bars = D.prepare()
    feat = F.build_features(bars)
    labels = D.make_labels(bars)
    timings["prepare"] = round(time.perf_counter() - t, 2)
    base = bars.index
    n_days = int(bars["trading_day"].nunique())
    print(f"bars {bars.shape} | {n_days} trading days | {feat.shape[1]} features "
          f"| {timings['prepare']}s")

    for name, frame in (("bars", bars), ("features", feat), ("labels", labels)):
        _write(name, frame.reset_index())

    folds = list(E.purged_walk_forward(bars["trading_day"]))
    (CACHE / "folds.json").write_text(json.dumps(
        [{"fold": f["fold"], "train": _compact_positions(f["train_pos"]),
          "test": _compact_positions(f["test_pos"]),
          "train_days": [str(x) for x in f["train_days"]],
          "test_days": [str(x) for x in f["test_days"]],
          "n_train": f["n_train"], "n_test": f["n_test"]} for f in folds], indent=1))
    if not folds:
        print("FATAL: no usable folds - MIN_TRAIN_DAYS leaves nothing to test on")
        return 1

    # ---- 2. stationarity gate: which features are even usable given a +113% drift
    print("stationarity sweep")
    rows = _phase(list(feat.columns), _task_stationarity, workers, _init_raw,
                  "stationarity", timings)
    stat = pd.DataFrame(rows).set_index("feature").loc[list(feat.columns)].reset_index()
    kept = list(stat.loc[stat["kept"], "feature"])
    print(f"  kept {len(kept)}/{len(stat)}; killed: "
          f"{[n for n in feat.columns if n not in kept]}")

    # ---- 3. the gated frame, written before the blocks that consume it
    t = time.perf_counter()
    gated = ST.apply_selected(feat, stat, MS.atr(bars, 14), config.ZSCORE_WINDOW)
    timings["apply_selected"] = round(time.perf_counter() - t, 2)
    _write("features_stationary", gated.reset_index())

    # ---- 4-6. everything that reads the gated frame. One pass per block: an IC sweep is
    # thousands of rolling Spearman correlations, and "compute it twice so the first result
    # can be checked for emptiness" is not verification, it is a second run of the experiment.
    print("post-gate blocks")
    hmm = dict(_phase([f["fold"] for f in folds], _task_hmm, workers, _init_gated,
                      "hmm", timings))
    ic_parts = _phase(list(config.HORIZONS), _task_ic, workers, _init_gated, "ic", timings)
    dead = [h for h, tbl in ic_parts if tbl.empty]
    if dead:
        print(f"  WARNING: IC returned nothing for horizons {dead}")
    ic = pd.concat([tbl.assign(horizon=h) for h, tbl in ic_parts], ignore_index=True)
    dec_parts = [tbl for _, tbl in _phase(list(config.HORIZONS), _task_decay, workers,
                                         _init_gated, "decay", timings) if not tbl.empty]
    stab = _phase(["x"], _task_stability, 1, _init_gated, "stability", timings)[0]
    kept_u, dropped_u, groups, dims = _phase(["x"], _task_redundancy, 1, _init_gated,
                                             "redundancy", timings)[0]

    # ---- 7. full-sample regimes for the descriptive sections
    t = time.perf_counter()
    regimes = R.regime_frame(bars)
    timings["regimes"] = round(time.perf_counter() - t, 2)
    for f in folds:                     # per-fold HMM stays separate: it is the OOS fit
        regimes[f"hmm_f{f['fold']}"] = hmm[f["fold"]]

    # ---- 7b. persist. Every artifact is written with a plain RangeIndex so a consumer
    # cannot inherit an index name that silently changes a join later on; the timestamp
    # column travels as data and the loader sets it back.
    for name, frame in (("regimes", regimes), ("stationarity", stat), ("ic", ic),
                        ("decay", pd.concat(dec_parts, ignore_index=True)),
                        ("fold_stability", stab), ("redundancy", groups)):
        _write(name, frame.reset_index())

    # ---- 8. manifest last: its presence is the assertion that the set is complete
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "csv_sha256": src_hash,
        "csv_path": str(config.DATA_PATH),
        "rows": int(len(bars)),
        "trading_days": n_days,
        "index_first": str(base[0]),
        "index_last": str(base[-1]),
        "features_in": list(feat.columns),
        "features_kept": kept,
        "features_unique": kept_u,
        "features_duplicated": dropped_u,
        "effective_dimensions": dims,
        "primary_horizon": config.PRIMARY_HORIZON,
        "n_folds": len(folds),
        "folds": [{"fold": f["fold"], "n_train": f["n_train"], "n_test": f["n_test"],
                   "train_days": [str(x) for x in f["train_days"]],
                   "test_days": [str(x) for x in f["test_days"]]} for f in folds],
        "config": cfg_now,
        "horizons": config.HORIZONS,
        "workers": workers,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "block_s": timings,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(f"\nwrote {len(ARTIFACTS)} parquet files + manifest.json to {CACHE}")
    print(f"total {manifest['elapsed_s']}s  "
          f"({', '.join(f'{k}={v}s' for k, v in timings.items())})")
    print(f"effective dimensionality: {dims}")
    return 0


def verify() -> int:
    """Re-check the manifest against the CSV on disk. The notebook's opening cell calls this."""
    if not MANIFEST.exists():
        print("NO MANIFEST - run: .venv/bin/python scripts/build_cache.py")
        return 1
    m = json.loads(MANIFEST.read_text())
    now = csv_sha256()
    if now != m["csv_sha256"]:
        print(f"STALE: csv changed\n  cache {m['csv_sha256']}\n  disk  {now}")
        return 1
    missing = [str(CACHE / f"{n}.parquet") for n in ARTIFACTS
               if not (CACHE / f"{n}.parquet").exists()]
    if missing:
        print(f"MISSING ARTIFACTS: {missing}")
        return 1
    drift = [k for k in TRACKED if k not in m["config"] or m["config"][k] != getattr(config, k)]
    if drift:
        print(f"STALE CONFIG: {drift} changed since the cache was built; rebuild")
        return 1
    print(f"CURRENT: {m['rows']} rows, {m['trading_days']} days, "
          f"{len(m['features_kept'])}/{len(m['features_in'])} features kept, "
          f"{m['n_folds']} folds, built {m['created_utc']} in {m['elapsed_s']}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int,
                    default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--force", action="store_true", help="rebuild even if the cache is current")
    ap.add_argument("--verify", action="store_true", help="check integrity, compute nothing")
    a = ap.parse_args()
    if a.verify:
        return verify()
    print(f"workers={a.workers} (BLAS threads pinned to 1 per process)")
    return build(a.workers, a.force)


if __name__ == "__main__":
    raise SystemExit(main())
