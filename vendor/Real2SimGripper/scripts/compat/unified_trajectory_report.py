"""Compatibility entry for pipeline/agent3/stage2/unified_trajectory_report.py."""
import sys as _layout_sys
from pathlib import Path as _LayoutPath

_layout_impl = (_LayoutPath(__file__).resolve().parents[1] / "../pipeline/agent3/stage2/unified_trajectory_report.py").resolve()
__file__ = str(_layout_impl)
_layout_sys.path.insert(0, str(_layout_impl.parent))
exec(compile(_layout_impl.read_bytes(), __file__, "exec"))
