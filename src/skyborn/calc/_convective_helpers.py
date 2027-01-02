"""Shared private grid-prep and xarray-wrapping helpers for convective modules."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np
import xarray as xr

from skyborn._xarray_dispatch import (
    any_xarray_dataarray,
    validate_all_xarray_dataarrays,
)

__all__ = [
    "_as_numpy",
    "_as_grid_float_array",
    "_broadcast_vertical_coord",
    "_flatten_grid_nd",
    "_pack_if_noncontiguous",
    "_select_xarray_template",
    "_unflatten_profile_nd",
    "_unflatten_surface_nd",
    "_validate_convective_xarray_inputs",
    "_wrap_xarray_nd",
    "_wrap_xarray_result",
]


def _validate_convective_xarray_inputs(
    func_name: str,
    named_values: Mapping[str, Any],
    *,
    allow_1d_numpy_coords: tuple[str, ...] = (),
) -> bool:
    """Return True if inputs are xarray-backed; raise TypeError on mixed inputs.

    When ``allow_1d_numpy_coords`` is provided, a 1D NumPy vertical coordinate
    (e.g. shared isobaric ``pressure`` or ``height``) is permitted alongside
    3D+ ``xr.DataArray`` field inputs.
    """
    if not any_xarray_dataarray(*named_values.values()):
        return False
    has_nd_da = any(
        isinstance(v, xr.DataArray) and v.ndim >= 3
        for k, v in named_values.items()
        if k not in allow_1d_numpy_coords
    )
    if has_nd_da and allow_1d_numpy_coords:
        checked = {
            k: v
            for k, v in named_values.items()
            if not (
                k in allow_1d_numpy_coords
                and not isinstance(v, xr.DataArray)
                and np.ndim(getattr(v, "magnitude", v)) == 1
            )
        }
    else:
        checked = dict(named_values)
    validate_all_xarray_dataarrays(func_name, checked)
    return True


def _flatten_grid_nd(
    *arrays: np.ndarray,
) -> tuple[tuple[int, ...], tuple[int, int, int], tuple[np.ndarray, ...]]:
    """Flatten leading dimensions of 4D+ ``(..., level, lat, lon)`` arrays to 3D."""
    shape = arrays[0].shape
    lead_shape = shape[:-3]
    core_shape = (shape[-3], shape[-2], shape[-1])
    if not lead_shape:
        return lead_shape, core_shape, arrays
    n_lead = int(np.prod(lead_shape))
    nlev, nlat, nlon = core_shape
    flattened = tuple(
        np.moveaxis(arr, -3, 0).reshape((nlev, n_lead * nlat, nlon)) for arr in arrays
    )
    return lead_shape, core_shape, flattened


def _unflatten_surface_nd(
    arr: np.ndarray,
    lead_shape: tuple[int, ...],
    spatial_shape: tuple[int, int],
) -> np.ndarray:
    """Restore leading dimensions on a 2D-per-column ``(n_lead * lat, lon)`` output."""
    if not lead_shape:
        return arr
    return arr.reshape((*lead_shape, spatial_shape[0], spatial_shape[1]))


def _unflatten_profile_nd(
    arr: np.ndarray,
    lead_shape: tuple[int, ...],
    core_shape: tuple[int, int, int],
) -> np.ndarray:
    """Restore leading dims on a 3D-per-column ``(level, n_lead * lat, lon)`` array."""
    if not lead_shape:
        return arr
    nlev, nlat, nlon = core_shape
    return np.moveaxis(arr.reshape((nlev, *lead_shape, nlat, nlon)), 0, -3)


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
    """Return the best 3D+ xarray DataArray template for wrapping grid results.

    Prefers the first 3D+ DataArray carrying spatial coordinates on its last two
    dimensions, falling back to the first 3D+ DataArray if none carry coords.
    """
    da_nd = [c for c in candidates if isinstance(c, xr.DataArray) and c.ndim >= 3]
    if not da_nd:
        return None
    for candidate in da_nd:
        if any(dim in candidate.coords for dim in candidate.dims[-2:]):
            return candidate
    return da_nd[0]


def _wrap_xarray_result(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    units: str = "",
    long_name: str = "",
    attrs: dict[str, str] | None = None,
) -> xr.DataArray:
    """Preserve xarray metadata for a convective grid result without vertical axis."""
    if template.ndim >= 3:
        dims = list(template.dims[:-3]) + list(template.dims[-2:])
    else:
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


def _wrap_xarray_nd(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    attrs: dict[str, str] | None = None,
) -> xr.DataArray:
    """Preserve xarray metadata for a full-rank convective profile grid result."""
    dims = list(template.dims)
    coords: dict[Hashable, Any] = {}
    for dim in dims:
        if dim in template.coords:
            coords[dim] = template.coords[dim]
    return xr.DataArray(
        values,
        dims=dims,
        coords=coords,
        attrs=dict(attrs) if attrs is not None else {},
    )
