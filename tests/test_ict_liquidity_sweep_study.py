"""ICT liquidity-sweep study tests (synthetic frames; scripts/ is not a package, so the
study module is imported by path with importlib, mirroring tests/test_asia_break_continuation.py)."""
import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "ict_liquidity_sweep_study.py"
_spec = importlib.util.spec_from_file_location("ict_sweep", _PATH)
ict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ict)


def test_module_has_public_surface():
    for name in ("find_pools", "find_sweeps", "walk_sweep_trades",
                 "contest_hit", "control_entries", "stage1", "run"):
        assert hasattr(ict, name), name
