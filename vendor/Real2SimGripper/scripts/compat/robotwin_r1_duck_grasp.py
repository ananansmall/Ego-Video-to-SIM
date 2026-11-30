"""Legacy import for pipeline/shared/robotwin_r1_duck_grasp.py."""
from pathlib import Path as _Path
_impl = _Path(__file__).resolve().parents[2] / "pipeline/shared/robotwin_r1_duck_grasp.py"
__file__ = str(_impl)
exec(compile(_impl.read_bytes(), __file__, "exec"))
