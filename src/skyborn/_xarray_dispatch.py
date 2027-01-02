"""Lightweight type-detection helpers for xarray auto-dispatch.

This module intentionally avoids importing ``xarray`` at import time so that
importing ``skyborn`` or NumPy-only code paths does not pay the startup cost
of loading ``xarray`` until a caller actually passes an ``xarray.DataArray``.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from xarray import DataArray


def is_xarray_dataarray(obj: Any) -> TypeGuard[DataArray]:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` without loading xarray."""
    xr_mod = sys.modules.get("xarray")
    if xr_mod is None:
        return False
    dataarray_cls = getattr(xr_mod, "DataArray", None)
    return dataarray_cls is not None and isinstance(obj, dataarray_cls)


def any_xarray_dataarray(*objs: Any) -> bool:
    """Return ``True`` if any object in ``objs`` is an ``xarray.DataArray``."""
    xr_mod = sys.modules.get("xarray")
    if xr_mod is None:
        return False
    dataarray_cls = getattr(xr_mod, "DataArray", None)
    if dataarray_cls is None:
        return False
    return any(isinstance(obj, dataarray_cls) for obj in objs)
