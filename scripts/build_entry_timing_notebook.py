"""Assemble, syntax-check, (optionally) execute the entry-time regression notebook.

Reuses `nb_lib.setup_cells()` verbatim so the import surface and cache-verify gate are
byte-identical to the main report; only the title cell differs. Content comes from
`nb_build_entry_timing.entry_timing_cells()`, which drives every table and figure from
`scripts/entry_timing_regression.py` loaded by path - the shared harness whose results live in
docs/entry-timing-regression-results.md.

Usage:
    .venv/Scripts/python scripts/build_entry_timing_notebook.py            # assemble + compile-check
    .venv/Scripts/python scripts/build_entry_timing_notebook.py --execute  # then nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_entry_timing import entry_timing_cells  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "10_entry_timing_regression.ipynb"

TITLE = """# Entry-Time Regression (XAUUSD M5)

Report for [`../scripts/entry_timing_regression.py`](../scripts/entry_timing_regression.py):
treat the *entry time* of five intraday setups (H10/H11/H12/gbt/ema250) as a supervised regression
target and report, **reward-only (no stop)**, whether a learned entry timing captures upside versus
fixed/oracle/random comparators. Shares the main report's setup cells, so `bars` and the cache-verify
gate are defined identically here and in notebooks 01-09. Pre-registered NULL framing: a clean
`learned ≈ fixed ≈ random` is the expected, publishable outcome - every number bounds upside and is
**not** a tradeable P&L. Results doc: `docs/entry-timing-regression-results.md`.
"""


def assemble():
    cells = list(nb_lib.setup_cells())
    cells[0] = nb_lib.md(TITLE)          # same surface, notebook-specific header
    cells += entry_timing_cells()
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
