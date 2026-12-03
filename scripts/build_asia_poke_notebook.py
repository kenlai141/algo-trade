"""Assemble, syntax-check, (optionally) execute the Asia-poke / London-sweep study notebook.

Reuses `nb_lib.setup_cells()` verbatim so the import surface and the cache-verify gate are
byte-identical to the main report - the only intentional difference is the title cell. The study
content lives in `nb_build_asia_poke.asia_poke_cells()`, which drives every chart from
`scripts/asia_poke_london_sweep_study.py` loaded by path.

Usage:
    .venv/Scripts/python.exe scripts/build_asia_poke_notebook.py            # assemble + check
    .venv/Scripts/python.exe scripts/build_asia_poke_notebook.py --execute  # then nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_asia_poke import asia_poke_cells  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "03_asia_poke_london_sweep.ipynb"

TITLE = """# Asia Poke of Prior-Day H/L & the London Double-Sweep (XAUUSD M5)

Visual companion to [`../scripts/asia_poke_london_sweep_study.py`](../scripts/asia_poke_london_sweep_study.py).
It states the two descriptive hypotheses (§A), illustrates them on a representative trading day
(§F), and renders the results as charts wherever the picture beats the table (§B poke rates,
§C opening-bar reach-vs-close, §D the proximity cliff, §E the London sweep).

**Posture: descriptive, not a gated signal.** No placebo, purged walk-forward or Deflated Sharpe is
applied, so nothing here is a validated edge - it quantifies *how often* the day attacks the prior
day's extremes, and confirms the repo's standing null that those session levels carry no exploitable
edge net of MGC cost (see §G). It shares the main report's setup cells (imports, cache-verify gate,
`bars` load), so this notebook and the report can never disagree about what `bars` is.
"""


def assemble():
    cells = list(nb_lib.setup_cells())
    cells[0] = nb_lib.md(TITLE)          # same surface, notebook-specific header
    cells += asia_poke_cells()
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
