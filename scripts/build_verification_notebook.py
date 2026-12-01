"""Assemble, syntax-check, (optionally) execute the market-structure verification notebook.

Reuses `nb_lib.setup_cells()` verbatim so the import surface and the cache-verify gate are
byte-identical to the main report - the only intentional difference is the title cell. The
verification content lives in `nb_build_verification.verification_cells()`.

Usage:
    .venv/bin/python scripts/build_verification_notebook.py            # assemble + check
    .venv/bin/python scripts/build_verification_notebook.py --execute  # then nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_verification import verification_cells  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "02_market_structure_verification.ipynb"

TITLE = """# XAUUSD Market-Structure Extraction - Verification

Companion to [`01_alpha_research_xauusd_m5.ipynb`](01_alpha_research_xauusd_m5.ipynb). This
notebook isolates the evidence about the `market_structure` primitives: a numeric self-check
panel (§A), annotated price charts (§B, §C), and the placebo control that decides whether any
extracted support/resistance level carries information at all (§D). It shares the report's setup
cells (imports, cache-verify gate, `bars` load) so the two notebooks can never disagree about
what `bars` is.

**§D is a precondition for reading §B, §C, and the report's §3 level tables.** A level being
correctly drawn is not a level being worth trading, and the difference is only visible against a
matched placebo.
"""


def assemble():
    cells = list(nb_lib.setup_cells())
    cells[0] = nb_lib.md(TITLE)          # same surface, notebook-specific header
    cells += verification_cells()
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
