"""Compatibility entry for pipeline/vlm/vlm_guide_v2.py."""
from pathlib import Path as _LayoutPath

_layout_impl = (_LayoutPath(__file__).resolve().parents[1] / '../pipeline/vlm/vlm_guide_v2.py').resolve()
__file__ = str(_layout_impl)
exec(compile(_layout_impl.read_bytes(), __file__, "exec"))
