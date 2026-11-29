"""Compatibility entry for pipeline/agent3/stage1/pair_construction.py."""
from pathlib import Path as _LayoutPath

_layout_impl = (_LayoutPath(__file__).resolve().parent / '../../../pipeline/agent3/stage1/pair_construction.py').resolve()
__file__ = str(_layout_impl)
exec(compile(_layout_impl.read_bytes(), __file__, "exec"))
