"""Assemble, syntax-check, (optionally) execute the XAUUSD alpha-research notebook.

The notebook is generated, never hand-edited: a .ipynb is JSON with interleaved output, so a hand-
edit makes an unreviewable diff, and the report's whole value is that each markdown claim traces to a
computed table beside it. `nb_lib.check()` compiles every code cell before a kernel starts, turning a
typo that would surface twenty minutes into `nbconvert` into an immediate failure with the cell number.

Usage:
    .venv/bin/python scripts/build_notebook.py            # assemble + compile-check, write .ipynb
    .venv/bin/python scripts/build_notebook.py --execute  # then run nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_part1 import part1  # noqa: E402
from nb_build_part2 import part2  # noqa: E402
from nb_build_part3 import part3  # noqa: E402
from nb_build_part4 import part4  # noqa: E402
from nb_build_part5 import part5  # noqa: E402
from nb_build_part6 import part6  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "01_alpha_research_xauusd_m5.ipynb"


def assemble():
    cells = list(nb_lib.setup_cells())
    cells += nb_lib.flatten([part1, part2, part3, part4, part5, part6])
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
