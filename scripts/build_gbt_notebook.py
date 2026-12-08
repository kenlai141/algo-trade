"""Assemble, syntax-check, (optionally) execute the GBT prior-level signal study notebook.

Reuses `nb_lib.setup_cells()` verbatim so the import surface and cache-verify gate are
byte-identical to the main report; only the title cell differs. Content comes from
`nb_build_gbt.gbt_cells()`, which drives every figure from `scripts/gbt_signal_study.py`
loaded by path - the model study whose null lives in docs/gbt-prior-level-results.md, including
the `--ema250-confirm` trend-filter ablation.

Usage:
    .venv/Scripts/python scripts/build_gbt_notebook.py            # assemble + compile-check
    .venv/Scripts/python scripts/build_gbt_notebook.py --execute  # then nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_gbt import gbt_cells  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "08_gbt_prior_level_signal.ipynb"

TITLE = """# GBT Prior-Level Signal Baseline (XAUUSD M5)

Report for [`../scripts/gbt_signal_study.py`](../scripts/gbt_signal_study.py): a gradient-boosted
tree on the full stationary feature frame (including the eight prior-high/prior-low level and
velocity columns) scored out-of-fold and traded through the universal 3×ATR(300) bracket - a model
study behind the full gate battery, plus the EMA250 confirmatory ablation (spec §4.8). Shares the
main report's setup cells, so `bars` is defined identically here and in notebooks 01-07.
Results doc: `docs/gbt-prior-level-results.md`.
"""


def assemble():
    cells = list(nb_lib.setup_cells())
    cells[0] = nb_lib.md(TITLE)          # same surface, notebook-specific header
    cells += gbt_cells()
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true",
                    help="run nbconvert --execute --inplace after assembling")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()

    cells = assemble()
    bad = nb_lib.check(cells)
    if bad:
        print("COMPILE ERRORS in code cells (fix before executing):")
        for b in bad:
            print("  " + b)
        return 1

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(OUT))

    n_code = sum(c.cell_type == "code" for c in cells)
    n_md = sum(c.cell_type == "markdown" for c in cells)
    print(f"wrote {OUT}  ({n_md} markdown + {n_code} code cells, all compile clean)")

    if a.execute:
        import subprocess
        cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
               str(OUT), f"--ExecutePreprocessor.timeout={a.timeout}"]
        print("executing:", " ".join(cmd))
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
