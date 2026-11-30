"""Legacy import for pipeline/vlm/agentic_optimize.py."""
from pathlib import Path as _Path
_impl = _Path(__file__).resolve().parents[2] / "pipeline/vlm/agentic_optimize.py"
__file__ = str(_impl)
exec(compile(_impl.read_bytes(), __file__, "exec"))
