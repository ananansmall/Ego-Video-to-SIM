"""Legacy import for pipeline/shared/cb_large_range_sim.py."""
from pathlib import Path as _Path
_impl = _Path(__file__).resolve().parents[2] / "pipeline/shared/cb_large_range_sim.py"
__file__ = str(_impl)
exec(compile(_impl.read_bytes(), __file__, "exec"))
