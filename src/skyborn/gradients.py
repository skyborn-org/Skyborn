from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from skyborn._param_compat import resolve_deprecated_kwargs

if TYPE_CHECKING:
    import xarray as xr
from skyborn._xarray_dispatch import is_xarray_dataarray

__all__ = [
    "calculate_gradient",
    "calculate_meridional_gradient",
    "calculate_zonal_gradient",
    "calculate_vertical_gradient",
    "EARTH_RADIUS",
]

EARTH_RADIUS = 6371e3  # Earth's mean radius (m)


def _resolve_xarray_axis(
    field: Any,
    axis: int | str | None,
    *,
    detected_axis: int | None,
    fallback_axis: int,
    axis_name: str,
) -> int:
    """Resolve an axis index for an xarray.DataArray from explicit or CF-detected axis."""
    if axis is None:
        if detected_axis is not None:
            return detected_axis
        resolved = fallback_axis
    elif isinstance(axis, str):
        return int(field.get_axis_num(axis))
    elif isinstance(axis, (int, np.integer)) and not isinstance(axis, bool):
        resolved = int(axis)
    else:
        raise TypeError(
            f"{axis_name} must be an int or dimension name (str), got {type(axis).__name__}"
        )

    if resolved < -field.ndim or resolved >= field.ndim:
        raise ValueError(
            f"{axis_name}={resolved} is out of bounds for field with {field.ndim} dimensions."
        )
    return int(resolved % field.ndim)


def _resolve_xarray_coordinate(
    field: Any,
    coordinates: Any,
    axis_idx: int,
    *,
    coord_label: str,
    spatial_kind: str | None = None,
) -> np.ndarray:
    """Extract 1D float coordinate array for ``axis_idx`` from explicit input or DataArray coords."""
    if coordinates is not None:
        return np.asarray(coordinates, dtype=float)

    dim_name = field.dims[axis_idx]
    if dim_name in field.coords:
        return np.asarray(field.coords[dim_name].values, dtype=float)

    if spatial_kind is not None:
        from skyborn.calc._xarray_coords import detect_spatial_coordinate_names

        lon_name, lat_name = detect_spatial_coordinate_names(field)
        cand = lon_name if spatial_kind == "x" else lat_name
        if cand is not None and cand in field.coords:
            coord_da = field.coords[cand]
            if coord_da.ndim == 1 and coord_da.size == field.shape[axis_idx]:
                return np.asarray(coord_da.values, dtype=float)

    raise ValueError(
        f"Could not find {coord_label} coordinate for dimension '{dim_name}' on "
        f"DataArray; pass {coord_label} explicitly."
    )


def _wrap_xarray_like(field: Any, values: np.ndarray) -> Any:
    """Wrap a NumPy gradient array back into an xarray.DataArray preserving metadata."""
    import xarray as xr

    return xr.DataArray(
        values,
        dims=field.dims,
        coords=field.coords,
        attrs=dict(field.attrs),
        name=field.name,
    )


def _calculate_gradient_xarray_dask(
    field: Any,
    coordinates: np.ndarray,
    axis_idx: int,
    radius: float | None,
    *,
    cyclic: bool = False,
    period: float | None = None,
    func_name: str,
) -> Any:
    """Lazily compute finite-difference gradient on a Dask-backed DataArray."""
    import xarray as xr

    from skyborn._dask import (
        ensure_contiguous_array,
        validate_single_chunk_core_dims,
    )

    core_dim = str(field.dims[axis_idx])
    validate_single_chunk_core_dims(field, [core_dim], func_name=func_name)
    if coordinates.size != field.shape[axis_idx]:
        raise ValueError(
            f"Coordinate array size ({coordinates.size}) does not match field size "
            f"({field.shape[axis_idx]}) on the specified axis"
        )

    def _grad_block(arr: np.ndarray) -> np.ndarray:
        return _calculate_gradient_numpy(
            ensure_contiguous_array(arr),
            coordinates,
            axis=-1,
            radius=radius,
            cyclic=cyclic,
            period=period,
        )

    result = xr.apply_ufunc(
        _grad_block,
        field,
        input_core_dims=[[core_dim]],
        output_core_dims=[[core_dim]],
        dask="parallelized",
        output_dtypes=[float],
        keep_attrs=False,
    )
    if result.dims != field.dims:
        result = result.transpose(*field.dims)
    result = result.assign_attrs(dict(field.attrs))
    result.name = field.name
    return result


def _is_longitude_cyclic(longitudes: np.ndarray, tolerance: float = 1.0) -> bool:
    """Detect whether a 1D longitude array spans a full 360-degree cyclic domain."""
    if longitudes.size < 3:
        return False

    lon_range = float(longitudes[-1] - longitudes[0])
    if lon_range <= 0.0 or lon_range > 360.0 + 1e-6:
        return False

    dlon = float(np.mean(np.diff(longitudes)))

    expected_range = lon_range + dlon
    is_already_360 = abs(lon_range - 360.0) <= 1e-6
    is_cyclic_360 = (lon_range < 360.0 - 1e-6) and (
        abs(expected_range - 360.0) < tolerance
    )
    if is_cyclic_360 and abs(dlon) <= 1.0 and tolerance < abs(dlon):
        is_cyclic_360 = False

    return bool(is_cyclic_360 or is_already_360)


def _centered_3pt_gradient(
    f_prev: Any,
    f_curr: Any,
    f_next: Any,
    h1: float | np.ndarray,
    h2: float | np.ndarray,
) -> Any:
    """Compute second-order 3-point centered difference for uniform or non-uniform steps."""
    if np.allclose(h1, h2):
        return (f_next - f_prev) / (2.0 * h1)
    h_sum = h1 + h2
    return (
        (-h2 / (h1 * h_sum)) * f_prev
        + ((h2 - h1) / (h1 * h2)) * f_curr
        + (h1 / (h2 * h_sum)) * f_next
    )


def _compute_inv_cos_lat(lat_arr: np.ndarray) -> np.ndarray:
    """Compute 1 / cos(lat) in degrees, masking polar latitudes with NaN."""
    cos_lat = np.cos(np.radians(lat_arr))
    inv_cos = np.full(cos_lat.shape, np.nan, dtype=float)
    np.divide(1.0, cos_lat, out=inv_cos, where=np.abs(cos_lat) > 1e-12)
    return inv_cos


def _scale_zonal_gradient_by_cos_lat(
    grad_lon: np.ndarray, lat_arr: np.ndarray, lat_axis: int
) -> np.ndarray:
    """Scale longitudinal gradient in-place by 1 / cos(lat), masking poles with NaN."""
    inv_cos = _compute_inv_cos_lat(lat_arr)
    bshape = [1] * grad_lon.ndim
    bshape[lat_axis] = lat_arr.size
    grad_lon *= inv_cos.reshape(bshape)
    return grad_lon


def _calculate_gradient_numpy(
    field: np.ndarray,
    coordinates: np.ndarray,
    axis: int = -1,
    radius: float | None = None,
    cyclic: bool = False,
    period: float | None = None,
) -> np.ndarray:
    """Core NumPy implementation of finite-difference gradient calculation."""
    field = np.asarray(field)
    coordinates = np.asarray(coordinates, dtype=float)

    # Check if input data dimensions match (also validates axis bounds via IndexError)
    if coordinates.size != field.shape[axis]:
        raise ValueError(
            f"Coordinate array size ({coordinates.size}) does not match field size ({field.shape[axis]}) on the specified axis"
        )

    axis = axis % field.ndim

    # If radius is provided, treat coordinates as degrees and convert to meters
    if radius is not None:
        scale = np.pi / 180.0 * radius
        distances = coordinates * scale
        scaled_period = float(period) * scale if period is not None else None
    else:
        distances = coordinates
        scaled_period = float(period) if period is not None else None

    # Handle edge case: single point or empty axis (no gradient can be computed)
    n = field.shape[axis]
    if n < 2:
        return np.zeros_like(field, dtype=float)

    # Every element is overwritten below when n >= 2, so avoid zero-filling
    gradient = np.empty_like(field, dtype=float)

    ndim = field.ndim
    dx = np.diff(distances)

    # Dimension-preserving boundary slices keep 1D views non-scalar
    sl_0: list[Any] = [slice(None)] * ndim
    sl_0[axis] = slice(0, 1)
    sl_1: list[Any] = [slice(None)] * ndim
    sl_1[axis] = slice(1, 2)
    sl_m1: list[Any] = [slice(None)] * ndim
    sl_m1[axis] = slice(-1, None)
    sl_m2: list[Any] = [slice(None)] * ndim
    sl_m2[axis] = slice(-2, -1)

    if cyclic and n >= 3:
        span = float(distances[-1] - distances[0])
        if scaled_period is not None:
            signed_period = scaled_period if span >= 0 else -scaled_period
            seam_dx = signed_period - span
            is_duplicate_endpoint = abs(seam_dx) <= 1e-9 * abs(signed_period)
        else:
            seam_dx = float(dx[0]) if np.allclose(dx, dx[0]) else float(np.mean(dx))
            is_duplicate_endpoint = False

        if is_duplicate_endpoint:
            # Duplicate-endpoint grid (e.g. 0..360): use neighbors -2 and 1 across seam.
            h_left = float(dx[-1])
            h_right = float(dx[0])
            gradient[tuple(sl_0)] = _centered_3pt_gradient(
                field[tuple(sl_m2)],
                field[tuple(sl_0)],
                field[tuple(sl_1)],
                h_left,
                h_right,
            )
            gradient[tuple(sl_m1)] = _centered_3pt_gradient(
                field[tuple(sl_m2)],
                field[tuple(sl_m1)],
                field[tuple(sl_1)],
                h_left,
                h_right,
            )
        else:
            if scaled_period is not None and (
                seam_dx * dx[0] <= 0.0 or seam_dx * dx[-1] <= 0.0
            ):
                raise ValueError(
                    "Cannot apply cyclic boundary wrapping when the coordinate span "
                    "exceeds or conflicts with the period"
                )
            gradient[tuple(sl_0)] = _centered_3pt_gradient(
                field[tuple(sl_m1)],
                field[tuple(sl_0)],
                field[tuple(sl_1)],
                seam_dx,
                float(dx[0]),
            )
            gradient[tuple(sl_m1)] = _centered_3pt_gradient(
                field[tuple(sl_m2)],
                field[tuple(sl_m1)],
                field[tuple(sl_0)],
                float(dx[-1]),
                seam_dx,
            )
    else:
        # Forward difference for left boundary
        out_0 = gradient[tuple(sl_0)]
        np.subtract(field[tuple(sl_1)], field[tuple(sl_0)], out=out_0)
        out_0 /= dx[0]

        # Backward difference for right boundary
        out_m1 = gradient[tuple(sl_m1)]
        np.subtract(field[tuple(sl_m1)], field[tuple(sl_m2)], out=out_m1)
        out_m1 /= dx[-1]

    if n > 2:
        if np.allclose(dx, dx[0]):
            sl_prev: list[Any] = [slice(None)] * ndim
            sl_prev[axis] = slice(0, n - 2)
            sl_curr: list[Any] = [slice(None)] * ndim
            sl_curr[axis] = slice(1, n - 1)
            sl_next: list[Any] = [slice(None)] * ndim
            sl_next[axis] = slice(2, n)
            inv_2h = 1.0 / (2.0 * dx[0])
            out_curr = gradient[tuple(sl_curr)]
            np.subtract(field[tuple(sl_next)], field[tuple(sl_prev)], out=out_curr)
            out_curr *= inv_2h
        else:
            h1 = dx[:-1]
            h2 = dx[1:]
            h_sum = h1 + h2
            c_prev = -h2 / (h1 * h_sum)
            c_curr = (h2 - h1) / (h1 * h2)
            c_next = h1 / (h2 * h_sum)
            if ndim == 1:
                gradient[1:-1] = (
                    c_prev * field[:-2] + c_curr * field[1:-1] + c_next * field[2:]
                )
            else:
                scratch_shape = field.shape[:axis] + field.shape[axis + 1 :]
                scratch = np.empty(scratch_shape, dtype=float)
                sl_km1: list[Any] = [slice(None)] * ndim
                sl_k: list[Any] = [slice(None)] * ndim
                sl_kp1: list[Any] = [slice(None)] * ndim
                for i in range(n - 2):
                    k = i + 1
                    sl_km1[axis] = k - 1
                    sl_k[axis] = k
                    sl_kp1[axis] = k + 1
                    out_k = gradient[tuple(sl_k)]
                    np.multiply(field[tuple(sl_km1)], c_prev[i], out=out_k)
                    np.multiply(field[tuple(sl_k)], c_curr[i], out=scratch)
                    out_k += scratch
                    np.multiply(field[tuple(sl_kp1)], c_next[i], out=scratch)
                    out_k += scratch

    return gradient


@overload
def calculate_gradient(
    field: xr.DataArray,
    coordinates: np.ndarray | xr.DataArray | None = None,
    dim: int | str | None = None,
    radius: float | None = None,
    **legacy_kwargs: Any,
) -> xr.DataArray: ...


@overload
def calculate_gradient(
    field: np.ndarray,
    coordinates: np.ndarray,
    dim: int | None = None,
    radius: float | None = None,
    **legacy_kwargs: Any,
) -> np.ndarray: ...


def calculate_gradient(
    field: np.ndarray | Any,
    coordinates: np.ndarray | Any | None = None,
    dim: int | str | None = None,
    radius: float | None = None,
    **legacy_kwargs: Any,
) -> Any:
    """Calculate gradient of an arbitrary dimensional array along specified coordinates

    Args:
        field: Data field for gradient calculation, can be any dimensional NumPy array
               or ``xarray.DataArray``, e.g., (time, level, lat, lon)
        coordinates: Coordinate array along which to calculate the gradient, such as
                     latitude or longitude values. Optional for ``xarray.DataArray``
                     inputs when the target dimension has a matching coordinate.
        dim: Specifies the dimension (int axis index or dimension name for
             ``xarray.DataArray``) for gradient calculation. Defaults to the last
             dimension (``-1``) when ``None``.
        radius: Earth radius, default is None. If provided, coordinates are treated as latitude in degrees
                and converted to distance in meters. If None, coordinates are used directly.

    Notes:
        Compatibility: the legacy ``axis`` keyword argument is deprecated and
        scheduled for removal in Skyborn 1.0; use ``dim`` instead.

    Returns:
        Gradient field with the same shape (and xarray coordinates/metadata when input is ``xarray.DataArray``)
    """
    resolved = resolve_deprecated_kwargs(
        "calculate_gradient",
        {"dim": dim},
        {"axis": "dim"},
        legacy_kwargs,
    )
    resolved_dim: int | str = -1 if resolved["dim"] is None else resolved["dim"]

    if is_xarray_dataarray(field):
        if isinstance(resolved_dim, str):
            axis_idx = int(field.get_axis_num(resolved_dim))
        elif isinstance(resolved_dim, (int, np.integer)) and not isinstance(
            resolved_dim, bool
        ):
            axis_idx = int(resolved_dim)
            if axis_idx < -field.ndim or axis_idx >= field.ndim:
                raise IndexError(
                    f"dim {axis_idx} is out of bounds for array of dimension {field.ndim}"
                )
            axis_idx = axis_idx % field.ndim
        else:
            raise TypeError(
                f"dim must be an int or dimension name (str), got {type(resolved_dim).__name__}"
            )
        coords_arr = _resolve_xarray_coordinate(
            field, coordinates, axis_idx, coord_label="coordinates"
        )
        from skyborn._dask import is_dask_backed

        if is_dask_backed(field):
            return _calculate_gradient_xarray_dask(
                field,
                coords_arr,
                axis_idx,
                radius,
                func_name="calculate_gradient",
            )
        grad_np = _calculate_gradient_numpy(
            field.values, coords_arr, axis=axis_idx, radius=radius
        )
        return _wrap_xarray_like(field, grad_np)

    if isinstance(resolved_dim, str):
        raise TypeError("dim must be an integer for NumPy array inputs.")
    if coordinates is None:
        raise TypeError("coordinates is required for NumPy array inputs.")

    return _calculate_gradient_numpy(
        field, coordinates, axis=int(resolved_dim), radius=radius
    )


@overload
def calculate_meridional_gradient(
    field: xr.DataArray,
    latitudes: np.ndarray | xr.DataArray | None = None,
    lat_dim: int | str | None = None,
    radius: float = 6371000.0,
    **legacy_kwargs: Any,
) -> xr.DataArray: ...


@overload
def calculate_meridional_gradient(
    field: np.ndarray,
    latitudes: np.ndarray,
    lat_dim: int | None = None,
    radius: float = 6371000.0,
    **legacy_kwargs: Any,
) -> np.ndarray: ...


def calculate_meridional_gradient(
    field: np.ndarray | Any,
    latitudes: np.ndarray | Any | None = None,
    lat_dim: int | str | None = None,
    radius: float = 6371000.0,
    **legacy_kwargs: Any,
) -> Any:
    """Calculate meridional gradient (gradient along latitude direction).

    Args:
        field: Data field for gradient calculation, typically with shape ``(..., lat, lon)``.
            Accepts NumPy arrays or ``xarray.DataArray`` objects.
        latitudes: Latitude array (degrees). Optional for ``xarray.DataArray`` inputs
            with latitude coordinates.
        lat_dim: Specifies the latitude dimension (int axis index or dimension name for
            ``xarray.DataArray``). Defaults to CF-detected latitude axis for
            ``xarray.DataArray`` and ``-2`` for NumPy arrays.
        radius: Earth radius, default is 6371000.0 meters

    Notes:
        Compatibility: the legacy ``lat_axis`` keyword argument is deprecated and
        scheduled for removal in Skyborn 1.0; use ``lat_dim`` instead.

    Returns:
        Meridional gradient field (``xarray.DataArray`` if ``field`` is an ``xarray.DataArray``)

    Raises:
        ValueError: If ``lat_dim`` is out of bounds for ``field.ndim`` (including passing a 1D
            NumPy array without specifying ``lat_dim=0``), or if ``latitudes.size`` does not match
            ``field.shape[lat_dim]``.
    """
    resolved = resolve_deprecated_kwargs(
        "calculate_meridional_gradient",
        {"lat_dim": lat_dim},
        {"lat_axis": "lat_dim"},
        legacy_kwargs,
    )
    resolved_lat_dim_arg: int | str | None = resolved["lat_dim"]

    if is_xarray_dataarray(field):
        from skyborn.calc._xarray_coords import detect_axis_indices

        _, ydim, _, _ = detect_axis_indices(field)
        axis_idx = _resolve_xarray_axis(
            field,
            resolved_lat_dim_arg,
            detected_axis=ydim,
            fallback_axis=-2,
            axis_name="lat_dim",
        )
        lat_arr = _resolve_xarray_coordinate(
            field, latitudes, axis_idx, coord_label="latitudes", spatial_kind="y"
        )
        from skyborn._dask import is_dask_backed

        if is_dask_backed(field):
            return _calculate_gradient_xarray_dask(
                field,
                lat_arr,
                axis_idx,
                radius,
                func_name="calculate_meridional_gradient",
            )
        grad_np = _calculate_gradient_numpy(
            field.values, lat_arr, axis=axis_idx, radius=radius
        )
        return _wrap_xarray_like(field, grad_np)

    resolved_lat_axis = -2 if resolved_lat_dim_arg is None else resolved_lat_dim_arg
    if isinstance(resolved_lat_axis, str):
        raise TypeError("lat_dim must be an integer for NumPy array inputs.")
    if latitudes is None:
        raise TypeError("latitudes is required for NumPy array inputs.")

    field_arr = np.asarray(field)
    if field_arr.ndim == 1 and resolved_lat_axis == -2:
        raise ValueError(
            "lat_dim=-2 is out of bounds for a 1D field; pass lat_dim=0 "
            "(or legacy lat_axis=0) explicitly for 1D latitude profiles."
        )
    if resolved_lat_axis < -field_arr.ndim or resolved_lat_axis >= field_arr.ndim:
        raise ValueError(
            f"lat_dim={resolved_lat_axis} is out of bounds for field with {field_arr.ndim} dimensions."
        )
    return _calculate_gradient_numpy(
        field_arr, latitudes, axis=int(resolved_lat_axis), radius=radius
    )


@overload
def calculate_vertical_gradient(
    field: xr.DataArray,
    pressure: np.ndarray | xr.DataArray | None = None,
    lev_dim: int | str | None = None,
    **legacy_kwargs: Any,
) -> xr.DataArray: ...


@overload
def calculate_vertical_gradient(
    field: np.ndarray,
    pressure: np.ndarray,
    lev_dim: int | None = None,
    **legacy_kwargs: Any,
) -> np.ndarray: ...


def calculate_vertical_gradient(
    field: np.ndarray | Any,
    pressure: np.ndarray | Any | None = None,
    lev_dim: int | str | None = None,
    **legacy_kwargs: Any,
) -> Any:
    """Calculate vertical gradient (gradient along pressure direction)

    Args:
        field: Data field for gradient calculation (NumPy array or ``xarray.DataArray``)
        pressure: Pressure array (Pa), must be monotonically decreasing. Optional for
            ``xarray.DataArray`` inputs with a vertical pressure coordinate.
        lev_dim: Specifies the vertical pressure dimension (int axis index or dimension
            name for ``xarray.DataArray``). Defaults to CF-detected vertical axis for
            ``xarray.DataArray`` and ``-3`` for NumPy arrays.

    Notes:
        Compatibility: the legacy ``pressure_axis`` keyword argument is deprecated and
        scheduled for removal in Skyborn 1.0; use ``lev_dim`` instead.

    Returns:
        Vertical gradient field (``xarray.DataArray`` if ``field`` is an ``xarray.DataArray``)
    """
    resolved = resolve_deprecated_kwargs(
        "calculate_vertical_gradient",
        {"lev_dim": lev_dim},
        {"pressure_axis": "lev_dim"},
        legacy_kwargs,
    )
    resolved_lev_dim_arg: int | str | None = resolved["lev_dim"]

    if is_xarray_dataarray(field):
        from skyborn.calc._xarray_coords import detect_axis_indices

        _, _, zdim, _ = detect_axis_indices(field)
        axis_idx = _resolve_xarray_axis(
            field,
            resolved_lev_dim_arg,
            detected_axis=zdim,
            fallback_axis=-3,
            axis_name="lev_dim",
        )
        pres_arr = _resolve_xarray_coordinate(
            field, pressure, axis_idx, coord_label="pressure"
        )
        from skyborn._dask import is_dask_backed

        if is_dask_backed(field):
            return _calculate_gradient_xarray_dask(
                field,
                pres_arr,
                axis_idx,
                None,
                func_name="calculate_vertical_gradient",
            )
        grad_np = _calculate_gradient_numpy(
            field.values, pres_arr, axis=axis_idx, radius=None
        )
        return _wrap_xarray_like(field, grad_np)

    resolved_pressure_axis = (
        -3 if resolved_lev_dim_arg is None else resolved_lev_dim_arg
    )
    if isinstance(resolved_pressure_axis, str):
        raise TypeError("lev_dim must be an integer for NumPy array inputs.")
    if pressure is None:
        raise TypeError("pressure is required for NumPy array inputs.")

    return _calculate_gradient_numpy(
        field, pressure, axis=int(resolved_pressure_axis), radius=None
    )


@overload
def calculate_zonal_gradient(
    field: xr.DataArray,
    longitudes: np.ndarray | xr.DataArray | None = None,
    latitudes: np.ndarray | xr.DataArray | None = None,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    radius: float = 6371000.0,
    cyclic: bool | None = None,
    **legacy_kwargs: Any,
) -> xr.DataArray: ...


@overload
def calculate_zonal_gradient(
    field: np.ndarray,
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    lon_dim: int | None = None,
    lat_dim: int | None = None,
    radius: float = 6371000.0,
    cyclic: bool | None = None,
    **legacy_kwargs: Any,
) -> np.ndarray: ...


def calculate_zonal_gradient(
    field: np.ndarray | Any,
    longitudes: np.ndarray | Any | None = None,
    latitudes: np.ndarray | Any | None = None,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    radius: float = 6371000.0,
    cyclic: bool | None = None,
    **legacy_kwargs: Any,
) -> Any:
    """Calculate zonal gradient (gradient along longitude direction)

    Args:
        field: Data field for gradient calculation, can be any dimensional NumPy array
            or ``xarray.DataArray``
        longitudes: Longitude array (degrees). Optional for ``xarray.DataArray`` inputs.
        latitudes: Latitude array (degrees), used to calculate actual distance between
            longitudes at different latitudes. Optional for ``xarray.DataArray`` inputs.
        lon_dim: Specifies the longitude dimension (int axis index or dimension name for
            ``xarray.DataArray``). Defaults to CF-detected longitude axis for
            ``xarray.DataArray`` and ``-1`` for NumPy arrays.
        lat_dim: Specifies the latitude dimension (int axis index or dimension name for
            ``xarray.DataArray``). Defaults to CF-detected latitude axis for
            ``xarray.DataArray`` and ``-2`` for NumPy arrays.
        radius: Earth radius, default is 6371000.0 meters
        cyclic: Whether to wrap longitude boundaries using second-order centered
            differences across the 360-degree seam. If ``None`` (default), automatically
            enabled when ``longitudes`` spans a full 360-degree global domain.

    Notes:
        Compatibility: the legacy ``lon_axis`` and ``lat_axis`` keyword arguments
        are deprecated and scheduled for removal in Skyborn 1.0; use ``lon_dim``
        and ``lat_dim`` instead.

    Returns:
        Zonal gradient field (``xarray.DataArray`` if ``field`` is an ``xarray.DataArray``).
        Polar latitudes where ``|cos(lat)| <= 1e-12`` are masked with ``np.nan``.
    """
    resolved = resolve_deprecated_kwargs(
        "calculate_zonal_gradient",
        {"lon_dim": lon_dim, "lat_dim": lat_dim},
        {"lon_axis": "lon_dim", "lat_axis": "lat_dim"},
        legacy_kwargs,
    )
    resolved_lon_dim_arg: int | str | None = resolved["lon_dim"]
    resolved_lat_dim_arg: int | str | None = resolved["lat_dim"]

    if is_xarray_dataarray(field):
        from skyborn.calc._xarray_coords import detect_axis_indices

        xdim, ydim, _, _ = detect_axis_indices(field)
        lon_idx = _resolve_xarray_axis(
            field,
            resolved_lon_dim_arg,
            detected_axis=xdim,
            fallback_axis=-1,
            axis_name="lon_dim",
        )
        lat_idx = _resolve_xarray_axis(
            field,
            resolved_lat_dim_arg,
            detected_axis=ydim,
            fallback_axis=-2,
            axis_name="lat_dim",
        )
        lon_arr = _resolve_xarray_coordinate(
            field, longitudes, lon_idx, coord_label="longitudes", spatial_kind="x"
        )
        lat_arr = _resolve_xarray_coordinate(
            field, latitudes, lat_idx, coord_label="latitudes", spatial_kind="y"
        )
        if lat_arr.size != field.shape[lat_idx]:
            raise ValueError(
                f"Latitude array size ({lat_arr.size}) does not match field size "
                f"({field.shape[lat_idx]}) on the specified axis"
            )
        is_cyclic = _is_longitude_cyclic(lon_arr) if cyclic is None else bool(cyclic)
        from skyborn._dask import is_dask_backed

        if is_dask_backed(field):
            import xarray as xr

            grad_lon_da = _calculate_gradient_xarray_dask(
                field,
                lon_arr,
                lon_idx,
                radius,
                cyclic=is_cyclic,
                period=360.0,
                func_name="calculate_zonal_gradient",
            )
            inv_cos = _compute_inv_cos_lat(lat_arr)
            lat_dim = str(field.dims[lat_idx])
            inv_cos_coords = (
                {lat_dim: field.coords[lat_dim]} if lat_dim in field.coords else None
            )
            inv_cos_da = xr.DataArray(inv_cos, dims=[lat_dim], coords=inv_cos_coords)
            result = grad_lon_da * inv_cos_da
            if result.dims != field.dims:
                result = result.transpose(*field.dims)
            result = result.assign_attrs(dict(field.attrs))
            result.name = field.name
            return result
        grad_lon = _calculate_gradient_numpy(
            field.values,
            lon_arr,
            axis=lon_idx,
            radius=radius,
            cyclic=is_cyclic,
            period=360.0,
        )
        return _wrap_xarray_like(
            field, _scale_zonal_gradient_by_cos_lat(grad_lon, lat_arr, lat_idx)
        )

    resolved_lon_axis = -1 if resolved_lon_dim_arg is None else resolved_lon_dim_arg
    resolved_lat_axis = -2 if resolved_lat_dim_arg is None else resolved_lat_dim_arg
    if isinstance(resolved_lon_axis, str) or isinstance(resolved_lat_axis, str):
        raise TypeError(
            "lon_dim and lat_dim must be integers for NumPy array inputs."
        )
    if longitudes is None or latitudes is None:
        raise TypeError("longitudes and latitudes are required for NumPy array inputs.")

    field_arr = np.asarray(field)
    lon_arr = np.asarray(longitudes, dtype=float)
    lat_arr = np.asarray(latitudes, dtype=float)
    lon_idx = int(resolved_lon_axis)
    lat_idx = int(resolved_lat_axis)

    if lat_arr.size != field_arr.shape[lat_idx]:
        raise ValueError(
            f"Latitude array size ({lat_arr.size}) does not match field size ({field_arr.shape[lat_idx]}) on the specified axis"
        )

    is_cyclic = _is_longitude_cyclic(lon_arr) if cyclic is None else bool(cyclic)
    grad_lon = _calculate_gradient_numpy(
        field_arr,
        lon_arr,
        axis=lon_idx,
        radius=radius,
        cyclic=is_cyclic,
        period=360.0,
    )

    return _scale_zonal_gradient_by_cos_lat(grad_lon, lat_arr, lat_idx)
