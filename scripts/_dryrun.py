"""Dev harness: execute every notebook code cell in one shared kernel namespace against the
real cached frames, stopping at the first runtime error with the cell index and traceback.
Mirrors nbconvert's sequential execution but skips notebook/plotting overhead, so a KeyError
in a mid-report cell surfaces in seconds rather than after the expensive cells re-run."""
import pathlib
import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import build_notebook  # noqa: E402

# the setup cell computes ROOT = Path("..").resolve(); nbconvert runs with CWD = the
# notebook's directory, so mirror that here or every relative path in setup breaks
os.chdir(str(HERE.parent / "notebooks"))

cells = build_notebook.assemble()
ns = {}
code_i = 0
for i, c in enumerate(cells):
    if c.cell_type != "code":
        continue
    code_i += 1
    try:
        exec(compile(c.source, f"<cell {i}>", "exec"), ns)
    except Exception:
        print(f"\n!!! FAILED at cell index {i} (code cell #{code_i}) !!!")
        print("----- source -----")
        print(c.source[:800])
        print("----- traceback -----")
        traceback.print_exc()
        sys.exit(1)
print(f"\nALL {code_i} CODE CELLS EXECUTED CLEANLY")
