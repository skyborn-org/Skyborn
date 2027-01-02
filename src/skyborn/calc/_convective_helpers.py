"""Shared private grid-prep and xarray-wrapping helpers for convective modules."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import xarray as xr

__all__ = [
    "_as_numpy",
    "_as_grid_float_array",
    "_pack_if_noncontiguous",
    "_wrap_xarray_result",
]


def _as_numpy(values: Any) -> Any:
    """Extract a NumPy array from xarray-like or array-like inputs."""
    return getattr(values, "values", values)


def _as_grid_float_array(
    values: Any, *, allow_f32_broadcast: bool = False
) -> np.ndarray:
    """Convert input to float64, preserving float32 1D-broadcast views for Rust."""
    arr = np.asarray(_as_numpy(values))
    if (
        allow_f32_broadcast
        and arr.dtype == np.float32
        and arr.ndim == 3
        and arr.strides[1] == 0
        and arr.strides[2] == 0
    ):
        return arr
    if arr.dtype != np.float64:
        arr = np.asarray(arr, dtype=np.float64)
    return arr


def _pack_if_noncontiguous(
    arr: np.ndarray, *, allow_broadcast_1d: bool = False
) -> np.ndarray:
    """Keep C/F-contiguous and Broadcast1D views zero-copy; pack strided views."""
    if arr.flags.c_contiguous or arr.flags.f_contiguous:
        return arr
    if (
        allow_broadcast_1d
        and arr.ndim == 3
        and arr.strides[1] == 0
        and arr.strides[2] == 0
    ):
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _wrap_xarray_result(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    units: str = "",
    long_name: str = "",
    attrs: dict[str, str] | None = None,
) -> xr.DataArray:
    """Preserve xarray metadata for a 2D convective grid result field."""
    dims = list(template.dims[-2:])
    coords: dict[Hashable, Any] = {}
    for dim in dims:
        if dim in template.coords:
            coords[dim] = template.coords[dim]
    return xr.DataArray(
        values,
        dims=dims or ["y", "x"],
        coords=coords,
        attrs=(
            dict(attrs)
            if attrs is not None
            else {"units": units, "long_name": long_name}
        ),
    )
