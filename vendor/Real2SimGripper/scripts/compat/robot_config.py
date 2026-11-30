"""Legacy import for pipeline/shared/robot_config.py."""
from pathlib import Path as _Path
_impl = _Path(__file__).resolve().parents[2] / "pipeline/shared/robot_config.py"
__file__ = str(_impl)
exec(compile(_impl.read_bytes(), __file__, "exec"))
