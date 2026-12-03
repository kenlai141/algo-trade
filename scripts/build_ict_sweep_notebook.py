"""Assemble, syntax-check, (optionally) execute the ICT liquidity-sweep study notebook.

Reuses `nb_lib.setup_cells()` verbatim so the import surface and cache-verify gate are
byte-identical to the main report; only the title cell differs. Study content comes from
`nb_build_ict_sweep.ict_sweep_cells()`, which drives every figure from
`scripts/ict_liquidity_sweep_study.py` loaded by path.

Usage:
    .venv/bin/python scripts/build_ict_sweep_notebook.py            # assemble + compile-check
    .venv/bin/python scripts/build_ict_sweep_notebook.py --execute  # then nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_ict_sweep import ict_sweep_cells  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "04_ict_liquidity_sweep.ipynb"

TITLE = """# ICT Liquidity-Sweep Reversal (XAUUSD M5)

Visual demo report for [`../scripts/ict_liquidity_sweep_study.py`](../scripts/ict_liquidity_sweep_study.py).
It fades a sweep-and-reclaim of an equal-high/low liquidity pool and asks a **gated** question:
does the false break reverse (Stage 1) and is the fade tradeable net of MGC cost (Stage 2)? Unlike
the descriptive asia-poke notebook, this one renders the verdict machinery itself (Stage-1 contest,
Stage-2 grid + controls, a traded-day illustration, derived verdict). Shares the main report's setup
cells, so `bars` is defined identically here and in the report.
"""


def assemble():
    cells = list(nb_lib.setup_cells())
    cells[0] = nb_lib.md(TITLE)          # same surface, notebook-specific header
    cells += ict_sweep_cells()
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true",
                    help="run nbconvert --execute --inplace after assembling")
    ap.add_argument("--timeout", type=int, default=900)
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
