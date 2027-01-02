"""Shared private grid-prep and xarray-wrapping helpers for convective modules."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import xarray as xr

__all__ = [
    "_as_numpy",
    "_as_grid_float_array",
    "_broadcast_vertical_coord",
    "_pack_if_noncontiguous",
    "_select_xarray_template",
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
        and (
            arr.ndim == 1
            or (arr.ndim == 3 and arr.strides[1] == 0 and arr.strides[2] == 0)
        )
    ):
        return arr
    if arr.dtype != np.float64:
        arr = np.asarray(arr, dtype=np.float64)
    return arr


def _broadcast_vertical_coord(
    coord: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    name: str,
) -> np.ndarray:
    """Broadcast a 1D (level,) vertical coordinate into a zero-copy 3D view.

    Preserves ``strides[1] == 0`` and ``strides[2] == 0`` so compiled Rust
    kernels extract ``F64Grid3D::Broadcast1D`` without allocating a 3D array.
    """
    if coord.ndim == 1 and len(target_shape) == 3:
        if coord.shape[0] != target_shape[0]:
            raise ValueError(
                f"{name} length {coord.shape[0]} does not match vertical "
                f"dimension {target_shape[0]}"
            )
        c1d = coord if coord.flags.c_contiguous else np.ascontiguousarray(coord)
        return np.broadcast_to(c1d[:, None, None], target_shape)
    return coord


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


def _select_xarray_template(*candidates: Any) -> xr.DataArray | None:
    """Return the best 3D xarray DataArray template for wrapping grid results.

    Prefers the first 3D DataArray carrying spatial coordinates on its last two
    dimensions, falling back to the first 3D DataArray if none carry coords.
    """
    da_3d = [c for c in candidates if isinstance(c, xr.DataArray) and c.ndim == 3]
    if not da_3d:
        return None
    for candidate in da_3d:
        if any(dim in candidate.coords for dim in candidate.dims[-2:]):
            return candidate
    return da_3d[0]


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
