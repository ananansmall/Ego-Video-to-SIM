"""Compatibility entry for pipeline/agent3/stage0/stage0_spatial.py."""
from pathlib import Path as _LayoutPath

_layout_impl = (_LayoutPath(__file__).resolve().parents[1] / '../pipeline/agent3/stage0/stage0_spatial.py').resolve()
__file__ = str(_layout_impl)
exec(compile(_layout_impl.read_bytes(), __file__, "exec"))
