"""Assemble, syntax-check, (optionally) execute the non-RL hypothesis-review notebook.

Reuses `nb_lib.setup_cells()` verbatim so the import surface and cache-verify gate are
byte-identical to the main report; only the title cell differs. Content comes from
`nb_build_hypothesis_review.hypothesis_review_cells()`, which drives every table from the
study modules loaded by path - the same objects the CLI checkers run.

Usage:
    .venv/bin/python scripts/build_hypothesis_review_notebook.py            # assemble + compile-check
    .venv/bin/python scripts/build_hypothesis_review_notebook.py --execute  # then nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_hypothesis_review import hypothesis_review_cells  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "05_hypothesis_review.ipynb"

TITLE = """# Hypothesis Review - All Non-RL Studies, Re-Run (XAUUSD M5)

One kernel, every committed non-RL hypothesis: the two prior-day-break studies (fade and
continuation), the EMA250 dual-mode regime, the ICT liquidity sweep, the Asia-poke descriptive
line - plus the H1-H12 screening recap from the main plan. RL is out of scope (see
`docs/rl-walk-forward-results.md`). Every gated verdict is *recomputed here* from the study
modules' own `run()`, not quoted from the docs; §H collects the verdicts into one table.

**Question this answers:** after everything except RL, which hypotheses are actually supported
by the data, and which are clean nulls?

Run from the repo root: `python scripts/build_hypothesis_review_notebook.py --execute`.
"""


def assemble():
    cells = list(nb_lib.setup_cells())
    cells[0] = nb_lib.md(TITLE)          # same surface, notebook-specific header
    cells += hypothesis_review_cells()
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
