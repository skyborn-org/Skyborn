"""
High-level Python interface for geostrophic wind calculations.

This module provides user-friendly interfaces for calculating geostrophic winds
from geopotential height fields, with support for multi-dimensional data using
the windspharm data preparation utilities.

The interface handles automatic data reshaping, dimension reordering, and
integration with the optimized Fortran backend.
"""

import inspect
import sys
from abc import ABCMeta
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np

from skyborn._param_compat import warn_deprecated_param

if TYPE_CHECKING:
    import xarray as xr
from skyborn._xarray_dispatch import (
    any_xarray_dataarray,
    is_real_scalar,
    is_xarray_dataarray,
    load_xarray_attr,
)
from skyborn.windspharm import tools as _windspharm_tools

_UNSET: Any = object()


def _build_dim_order_from_indices(
    func_name: str,
    z: Any,
    lon_dim: Any,
    lat_dim: Any,
    lev_dim: Any,
    time_dim: Any,
) -> str:
    """Convert canonical integer axis indices to a ``dim_order`` string."""
    for name, val in (
        ("lon_dim", lon_dim),
        ("lat_dim", lat_dim),
        ("lev_dim", lev_dim),
        ("time_dim", time_dim),
    ):
        if val is not None and (
            not isinstance(val, (int, np.integer)) or isinstance(val, bool)
        ):
            raise TypeError(
                "Dimension indices (lon_dim, lat_dim, lev_dim, time_dim) must be "
                f"integers for NumPy arrays, got {name}={val!r}."
            )

    ndim = np.asarray(z).ndim
    if ndim < 2 or ndim > 4:
        raise ValueError(
            f"{func_name}() requires 2D, 3D, or 4D geopotential height data, got {ndim}D."
        )

    dim_chars = [""] * ndim
    used: dict[int, str] = {}

    def _assign(axis_val: int, char: str, param_name: str) -> None:
        idx = int(axis_val)
        if idx < -ndim or idx >= ndim:
            raise ValueError(
                f"{param_name}={idx} is out of bounds for {ndim}D array."
            )
        idx = idx % ndim
        if idx in used:
            raise ValueError(
                f"{param_name}={axis_val} conflicts with {used[idx]} on axis {idx}."
            )
        dim_chars[idx] = char
        used[idx] = param_name

    _assign(int(lon_dim), "x", "lon_dim")
    _assign(int(lat_dim), "y", "lat_dim")
    if lev_dim is not None:
        _assign(int(lev_dim), "z", "lev_dim")
    if time_dim is not None:
        _assign(int(time_dim), "t", "time_dim")

    # Fill any unassigned axes (e.g., 3D array with only lon_dim and lat_dim)
    for i, ch in enumerate(dim_chars):
        if ch == "":
            dim_chars[i] = "t" if "t" not in dim_chars else "z"

    return "".join(dim_chars)


def _resolve_numpy_dim_order(
    func_name: str,
    z: Any,
    lon_dim: Any,
    lat_dim: Any,
    lev_dim: Any,
    time_dim: Any,
    legacy_kwargs: dict[str, Any],
    *,
    stacklevel: int = 4,
) -> str | None:
    """Resolve canonical dimension indices or deprecated ``dim_order``."""
    has_legacy_kw = "dim_order" in legacy_kwargs
    dim_order_kw = legacy_kwargs.pop("dim_order", None)

    if legacy_kwargs:
        unexpected = ", ".join(f"`{name}`" for name in sorted(legacy_kwargs))
        raise TypeError(
            f"{func_name}() got unexpected keyword argument(s): {unexpected}"
        )

    canonical_provided = [
        name
        for name, val in (
            ("lon_dim", lon_dim),
            ("lat_dim", lat_dim),
            ("lev_dim", lev_dim),
            ("time_dim", time_dim),
        )
        if val is not None
    ]

    if has_legacy_kw:
        if canonical_provided:
            raise TypeError(
                f"{func_name}() received conflicting arguments "
                f"`{canonical_provided[0]}` and `dim_order`; use only "
                "`lon_dim`, `lat_dim`, `lev_dim`, and `time_dim`."
            )
        if dim_order_kw is not None:
            warn_deprecated_param(
                func_name,
                "dim_order",
                "lon_dim, lat_dim, lev_dim, time_dim",
                stacklevel=stacklevel,
            )
        return cast(str | None, dim_order_kw)

    # Positional legacy dim_order string: geostrophic_wind(z, glon, glat, 'tzyx')
    if (
        isinstance(lon_dim, str)
        and lat_dim is None
        and lev_dim is None
        and time_dim is None
    ):
        warn_deprecated_param(
            func_name,
            "dim_order",
            "lon_dim, lat_dim, lev_dim, time_dim",
            stacklevel=stacklevel,
        )
        return lon_dim

    if lon_dim is None and lat_dim is None and lev_dim is None and time_dim is None:
        return None

    if lon_dim is None or lat_dim is None:
        raise TypeError(
            f"{func_name}() requires both `lon_dim` and `lat_dim` for NumPy arrays."
        )

    return _build_dim_order_from_indices(
        func_name, z, lon_dim, lat_dim, lev_dim, time_dim
    )


def _resolve_xarray_geostrophic_args(
    func_name: str,
    glon: Any,
    glat: Any,
    lon_dim: Any,
    missing_value: Any,
    keep_attrs: Any,
    legacy_kwargs: dict[str, Any],
    *,
    unset_default: float | None = None,
) -> tuple[float, bool]:
    """Resolve optional positional/keyword args for xarray geostrophic calls."""
    dim_order = legacy_kwargs.pop("dim_order", None)
    if legacy_kwargs:
        unexpected = ", ".join(f"`{name}`" for name in sorted(legacy_kwargs))
        raise TypeError(
            f"{func_name}() got unexpected keyword argument(s): {unexpected}"
        )
    if dim_order is not None:
        raise TypeError(
            "For xarray.DataArray inputs, dim_order is detected automatically; "
            "omit glon, glat, and dim_order (or pass lon_dim/lat_dim/lev_dim/time_dim)."
        )
    if glon is not None:
        if is_real_scalar(glon) and (glat is None or isinstance(glat, bool)):
            has_explicit_missing = (
                missing_value is not _UNSET
                if unset_default is not None
                else missing_value != -999.0
            )
            if has_explicit_missing:
                raise TypeError(
                    f"{func_name}() got multiple values for argument 'missing_value'"
                )
            resolved_missing = float(glon)
            if isinstance(glat, bool):
                if keep_attrs is not _UNSET:
                    raise TypeError(
                        f"{func_name}() got multiple values for argument 'keep_attrs'"
                    )
                resolved_keep_attrs = glat
            else:
                resolved_keep_attrs = True if keep_attrs is _UNSET else bool(keep_attrs)
        else:
            raise TypeError(
                "For xarray.DataArray inputs, coordinates are extracted "
                "automatically; omit glon, glat, and dim_order."
            )
    else:
        if glat is not None:
            raise TypeError(
                "For xarray.DataArray inputs, glat is extracted automatically; "
                "omit glat."
            )
        if unset_default is not None and missing_value is _UNSET:
            resolved_missing = unset_default
        else:
            resolved_missing = missing_value
        resolved_keep_attrs = True if keep_attrs is _UNSET else bool(keep_attrs)

    return resolved_missing, resolved_keep_attrs


def _validate_numpy_geostrophic_args(
    func_name: str,
    glon: Any,
    glat: Any,
    dim_order: Any,
    keep_attrs: Any,
) -> None:
    """Validate required coordinate arguments for NumPy geostrophic calls."""
    if any_xarray_dataarray(glon, glat):
        raise TypeError(
            f"Mixed xarray.DataArray and NumPy inputs are not supported in "
            f"{func_name}(): pass z as an xarray.DataArray (without glon/glat) "
            f"or pass z, glon, and glat as NumPy arrays."
        )
    if keep_attrs is not _UNSET:
        raise TypeError("keep_attrs is only supported for xarray.DataArray inputs.")
    if glon is None or glat is None or dim_order is None:
        raise TypeError(
            f"{func_name}() missing required arguments for NumPy arrays: "
            "'glon', 'glat', 'lon_dim', and 'lat_dim' (or legacy 'dim_order')"
        )
    if is_real_scalar(glon) or isinstance(glat, bool):
        raise TypeError("For NumPy arrays, glon and glat must be 1D coordinate arrays.")


def _load_geostrophic_backend() -> ModuleType:
    """Load the compiled backend without re-entering the package namespace."""
    for qualified_name in (
        "skybornbackend.calc.geostrophic.geostrophicwind",
        f"{__package__}.geostrophicwind",
    ):
        try:
            backend = import_module(qualified_name)
            sys.modules.setdefault("geostrophicwind", backend)
            return backend
        except ImportError:
            continue

    legacy_backend = sys.modules.get("geostrophicwind")
    if legacy_backend is not None:
        return legacy_backend
    raise ImportError(
        "skyborn.calc.geostrophic requires skybornbackend.calc.geostrophic.geostrophicwind"
    )


_geostrophic_module = _load_geostrophic_backend()
_DEFAULT_PREP_DATA = _windspharm_tools.prep_data
_DEFAULT_RECOVER_DATA = _windspharm_tools.recover_data

z2geouv = _geostrophic_module.z2geouv
z2geouv_3d = _geostrophic_module.z2geouv_3d


def _as_backend_float_array(z: np.ndarray) -> np.ndarray:
    """Return float64/float32 array for the compiled Rust backend without f32 downcasting."""
    arr = np.asarray(z)
    if arr.dtype not in (np.float64, np.float32):
        arr = np.asarray(arr, dtype=np.float64)
    return arr


def _active_geostrophic_function(name: str):
    """Return the active backend function while tolerating unrelated test shims."""
    backend = sys.modules.get("geostrophicwind")
    if backend is not None and name in vars(backend):
        return getattr(backend, name)
    return getattr(_geostrophic_module, name)


def _is_longitude_cyclic(glon: np.ndarray, tolerance: float = 1.0) -> bool:
    """
    Determine if longitude data is cyclic by checking if it spans 360 degrees.

    Works with different grid resolutions by using adaptive tolerance based
    on grid spacing.

    Parameters
    ----------
    glon : ndarray
        Longitude coordinates in degrees
    tolerance : float
        Base tolerance for cyclicity check (default: 1.0 degrees)

    Returns
    -------
    bool
        True if longitude appears to be cyclic (spans ~360°)
    """
    if len(glon) < 3:  # Need at least 3 points for meaningful cyclicity
        return False

    lon_range = glon[-1] - glon[0]
    dlon = np.mean(np.diff(glon))

    # Adaptive tolerance based on grid spacing
    # For coarse grids (large dlon), use larger tolerance
    adaptive_tolerance = tolerance

    # Check if the range plus one grid spacing is approximately 360°
    expected_range = lon_range + dlon
    is_cyclic_360 = abs(expected_range - 360.0) < adaptive_tolerance
    if is_cyclic_360 and abs(dlon) <= 1.0 and tolerance < abs(dlon):
        is_cyclic_360 = False

    # Also check if range is already ~360° (for grids that include both 0 and 360)
    is_already_360 = abs(lon_range - 360.0) < adaptive_tolerance

    return bool(is_cyclic_360 or is_already_360)


def _ensure_south_to_north(
    z: np.ndarray, glat: np.ndarray, dim_order: str
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ensure latitude dimension is ordered south-to-north as required by Fortran code.

    Parameters
    ----------
    z : ndarray
        Geopotential height data
    glat : ndarray
        Latitude coordinates
    dim_order : str
        Dimension order string

    Returns
    -------
    z_ordered : ndarray
        Data with latitude ordered south-to-north
    glat_ordered : ndarray
        Latitude coordinates ordered south-to-north
    """
    # Check if latitude needs to be reversed (north-to-south -> south-to-north)
    if glat[0] > glat[-1]:  # Currently north-to-south, need to reverse
        glat_ordered = glat[::-1].copy()

        # Find latitude axis in the data
        lat_axis = dim_order.lower().find("y")
        if lat_axis == -1:
            raise ValueError("Latitude dimension 'y' not found in dim_order")

        # Reverse the latitude dimension in the data
        z_ordered = np.flip(z, axis=lat_axis)
    else:
        # Already south-to-north or same latitude
        z_ordered = z
        glat_ordered = glat

    return z_ordered, glat_ordered


def _geostrophic_wind_numpy(
    z: np.ndarray,
    glon: np.ndarray,
    glat: np.ndarray,
    dim_order: str,
    missing_value: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Core NumPy geostrophic wind implementation given resolved ``dim_order``."""
    if (
        np.isfinite(missing_value)
        and np.issubdtype(np.asarray(z).dtype, np.floating)
        and np.isnan(z).any()
    ):
        z_arr = np.asarray(z)
        z = np.where(np.isnan(z_arr), z_arr.dtype.type(missing_value), z_arr)

    # Auto-detect longitude cyclicity
    cyclic = _is_longitude_cyclic(glon)
    iopt = 1 if cyclic else 0

    glat_arr = np.asarray(glat)
    was_flipped = bool(len(glat_arr) > 1 and glat_arr[0] > glat_arr[-1])
    lat_axis = dim_order.lower().find("y")

    # Ensure latitude is ordered south-to-north as required by Fortran/Rust backend
    z, glat = _ensure_south_to_north(z, glat, dim_order)

    # Handle multi-dimensional data using windspharm tools
    if len(z.shape) > 2:
        ug, vg = _geostrophic_wind_multidim(
            z, glon, glat, dim_order, missing_value, iopt
        )
    else:
        # Direct 2D geostrophic wind calculation (ug, vg components)
        ug, vg = _calc_geostrophic_2d(z, glon, glat, missing_value, iopt, dim_order)

    # Restore caller's original north-to-south latitude order if input was flipped
    if was_flipped:
        ug = np.flip(ug, axis=lat_axis).copy()
        vg = np.flip(vg, axis=lat_axis).copy()

    return ug, vg


@overload
def geostrophic_wind(
    z: "xr.DataArray",
    glon: float | None = None,
    glat: bool | None = None,
    lon_dim: int | str | None = None,
    missing_value: float = ...,
    *,
    lat_dim: int | str | None = None,
    lev_dim: int | str | None = None,
    time_dim: int | str | None = None,
    keep_attrs: bool = ...,
    **legacy_kwargs: Any,
) -> "tuple[xr.DataArray, xr.DataArray]": ...


@overload
def geostrophic_wind(
    z: np.ndarray,
    glon: np.ndarray,
    glat: np.ndarray,
    lon_dim: int | str | None = None,
    missing_value: float = ...,
    *,
    lat_dim: int | None = None,
    lev_dim: int | None = None,
    time_dim: int | None = None,
    **legacy_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]: ...


def geostrophic_wind(
    z: np.ndarray | Any,
    glon: np.ndarray | float | None = None,
    glat: np.ndarray | bool | None = None,
    lon_dim: int | str | None = None,
    missing_value: float = _UNSET,
    *,
    lat_dim: int | str | None = None,
    lev_dim: int | str | None = None,
    time_dim: int | str | None = None,
    keep_attrs: Any = _UNSET,
    **legacy_kwargs: Any,
) -> Any:
    """
    Calculate geostrophic wind components from geopotential height.

    This function can handle various input shapes by using windspharm's prep_data
    and recover_data utilities to reshape data for batch processing.

    Parameters
    ----------
    z : ndarray or xarray.DataArray
        Geopotential height data [gpm]. Can be 2D, 3D, or 4D.
        Must contain latitude and longitude dimensions.
    glon : ndarray, shape (nlon,), optional
        Longitude coordinates in degrees (required for NumPy arrays; omitted
        for ``xarray.DataArray`` inputs).
    glat : ndarray, shape (nlat,), optional
        Latitude coordinates in degrees (required for NumPy arrays; omitted
        for ``xarray.DataArray`` inputs).
    lon_dim : int or str, optional
        Longitude dimension index (for NumPy or xarray) or dimension name
        (for xarray). Auto-detected when ``None`` for xarray inputs.
    missing_value : float, optional
        Missing value identifier (default: -999.0 for NumPy arrays, np.nan for xarray.DataArray)
    lat_dim : int or str, optional
        Latitude dimension index (for NumPy or xarray) or dimension name
        (for xarray). Auto-detected when ``None`` for xarray inputs.
    lev_dim : int or str, optional
        Vertical level dimension index (for NumPy or xarray) or dimension name
        (for xarray). Auto-detected when ``None`` for xarray inputs.
    time_dim : int or str, optional
        Time dimension index (for NumPy or xarray) or dimension name
        (for xarray). Auto-detected when ``None`` for xarray inputs.
    keep_attrs : bool, optional
        Preserve input DataArray attributes for ``xarray.DataArray`` inputs.

    Returns
    -------
    ug : ndarray
        Zonal geostrophic wind component [m/s] (same shape as input z)
    vg : ndarray
        Meridional geostrophic wind component [m/s] (same shape as input z)

    Notes
    -----
    Compatibility: the legacy ``dim_order`` string parameter (for example
    ``dim_order='tzyx'`` or passed as the 4th positional argument for NumPy
    calls) is deprecated and scheduled for removal in Skyborn 1.0; prefer
    ``lon_dim``, ``lat_dim``, ``lev_dim``, and ``time_dim``.

    Examples
    --------
    # 2D case: single time/level
    >>> z2d = np.random.randn(73, 144)  # (lat, lon)
    >>> ug, vg = geostrophic_wind(z2d, glon, glat, lon_dim=1, lat_dim=0)

    # 3D case: multiple times
    >>> z3d = np.random.randn(73, 144, 12)  # (lat, lon, time)
    >>> ug, vg = geostrophic_wind(z3d, glon, glat, lon_dim=1, lat_dim=0, time_dim=2)

    # 4D case: multiple levels and times
    >>> z4d = np.random.randn(12, 17, 73, 144)  # (time, level, lat, lon)
    >>> ug, vg = geostrophic_wind(z4d, glon, glat, lon_dim=3, lat_dim=2, lev_dim=1, time_dim=0)
    """
    if is_xarray_dataarray(z):
        resolved_missing, resolved_keep_attrs = _resolve_xarray_geostrophic_args(
            "geostrophic_wind",
            glon,
            glat,
            lon_dim,
            missing_value,
            keep_attrs,
            legacy_kwargs,
            unset_default=np.nan,
        )
        _geostrophic_wind_xarray = load_xarray_attr(
            "skyborn.calc.geostrophic", "geostrophic_wind"
        )
        return _geostrophic_wind_xarray(
            z,
            missing_value=resolved_missing,
            keep_attrs=resolved_keep_attrs,
            lon_dim=lon_dim,
            lat_dim=lat_dim,
            lev_dim=lev_dim,
            time_dim=time_dim,
        )

    dim_order = _resolve_numpy_dim_order(
        "geostrophic_wind", z, lon_dim, lat_dim, lev_dim, time_dim, legacy_kwargs
    )
    _validate_numpy_geostrophic_args(
        "geostrophic_wind", glon, glat, dim_order, keep_attrs
    )
    assert dim_order is not None
    glon_arr = np.asarray(glon)
    glat_arr = np.asarray(glat)

    resolved_missing = -999.0 if missing_value is _UNSET else missing_value
    return _geostrophic_wind_numpy(z, glon_arr, glat_arr, dim_order, resolved_missing)



_DEFAULT_GEOSTROPHIC_WIND = geostrophic_wind


def _geostrophic_wind_multidim(
    z: np.ndarray,
    glon: np.ndarray,
    glat: np.ndarray,
    dim_order: str,
    missing_value: float,
    iopt: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Internal function for multi-dimensional geostrophic wind calculation.
    Uses windspharm prep_data/recover_data for dimension handling.
    """
    z2geouv_3d_func = _active_geostrophic_function("z2geouv_3d")
    using_real_backend = (
        z2geouv_3d_func is _geostrophic_module.z2geouv_3d
        and _windspharm_tools.prep_data is _DEFAULT_PREP_DATA
        and _windspharm_tools.recover_data is _DEFAULT_RECOVER_DATA
    )

    if using_real_backend:
        dim_lower = dim_order.lower()
        if z.ndim == 3 and dim_lower == "yxt":
            if len(glat) != z.shape[0]:
                raise ValueError(
                    f"Latitude array length ({len(glat)}) doesn't match data ({z.shape[0]})"
                )
            if len(glon) != z.shape[1]:
                raise ValueError(
                    f"Longitude array length ({len(glon)}) doesn't match data ({z.shape[1]})"
                )
            ug_3d, vg_3d = z2geouv_3d_func(
                z=_as_backend_float_array(z),
                zmsg=missing_value,
                glon=glon,
                glat=glat,
                iopt=iopt,
            )
            return np.asarray(ug_3d), np.asarray(vg_3d)

        if z.ndim == 4 and dim_lower in ("yxzt", "yxtz"):
            nlat, nlon, d2, d3 = z.shape
            if len(glat) != nlat:
                raise ValueError(
                    f"Latitude array length ({len(glat)}) doesn't match data ({nlat})"
                )
            if len(glon) != nlon:
                raise ValueError(
                    f"Longitude array length ({len(glon)}) doesn't match data ({nlon})"
                )
            z_in = _as_backend_float_array(z)
            # Use z2geouv_3d on a flattened (nlat, nlon, d2*d3) view rather than
            # z2geouv_4d, whose C-order branch in 0.2.2 transposes the trailing two axes.
            if z_in.flags.c_contiguous:
                ug3, vg3 = z2geouv_3d_func(
                    z=z_in.reshape(nlat, nlon, d2 * d3),
                    zmsg=missing_value,
                    glon=glon,
                    glat=glat,
                    iopt=iopt,
                )
                return ug3.reshape((nlat, nlon, d2, d3)), vg3.reshape(
                    (nlat, nlon, d2, d3)
                )

    # Step 1: Prepare data (reshape to (nlat, nlon, combined_other_dims))
    prepared_z, recovery_info = _windspharm_tools.prep_data(z, dim_order)
    nlat, nlon, n_combined = prepared_z.shape

    # Ensure coordinate arrays are compatible
    if len(glat) != nlat:
        raise ValueError(
            f"Latitude array length ({len(glat)}) doesn't match data ({nlat})"
        )
    if len(glon) != nlon:
        raise ValueError(
            f"Longitude array length ({len(glon)}) doesn't match data ({nlon})"
        )

    # Step 2: Use 3D function for all cases (handles any n_combined size)
    prepared_z = (
        _as_backend_float_array(prepared_z)
        if using_real_backend
        else np.asarray(prepared_z, dtype=np.float32)
    )
    ug_prepared, vg_prepared = z2geouv_3d_func(
        z=prepared_z, zmsg=missing_value, glon=glon, glat=glat, iopt=iopt
    )

    # Step 3: Recover original shape and dimension order
    ug_final = _windspharm_tools.recover_data(ug_prepared, recovery_info)
    vg_final = _windspharm_tools.recover_data(vg_prepared, recovery_info)

    return ug_final, vg_final


def _calc_geostrophic_2d(z, glon, glat, missing_value, iopt, dim_order: str = "yx"):
    """Calculate 2D geostrophic wind components using Fortran/Rust backend."""
    dim_lower = dim_order.lower()
    if dim_lower not in ("yx", "xy"):
        raise ValueError(
            f"Unsupported 2D dim_order '{dim_order}'. Expected 'yx' or 'xy'."
        )

    transpose_xy = dim_lower == "xy"
    z_work = np.ascontiguousarray(z.T) if transpose_xy else z

    z2geouv_func = _active_geostrophic_function("z2geouv")
    z_in = (
        _as_backend_float_array(z_work)
        if z2geouv_func is _geostrophic_module.z2geouv
        else np.asarray(z_work, dtype=np.float32)
    )
    ug, vg = z2geouv_func(
        z_in,
        zmsg=missing_value,
        glon=glon,
        glat=glat,
        iopt=iopt,
    )
    if transpose_xy:
        return ug.T.copy(), vg.T.copy()
    return ug, vg


class _GeostrophicWindMeta(ABCMeta):
    """Dispatch ``GeostrophicWind(z_da, ...)`` to ``xarray.GeostrophicWind``."""

    if not TYPE_CHECKING:

        def __call__(
            cls,
            z: Any,
            glon: Any = None,
            glat: Any = None,
            lon_dim: Any = None,
            missing_value: float = -999.0,
            *,
            lat_dim: Any = None,
            lev_dim: Any = None,
            time_dim: Any = None,
            keep_attrs: Any = _UNSET,
            **legacy_kwargs: Any,
        ) -> Any:
            if cls is GeostrophicWind and is_xarray_dataarray(z):
                resolved_missing, resolved_keep_attrs = (
                    _resolve_xarray_geostrophic_args(
                        "GeostrophicWind",
                        glon,
                        glat,
                        lon_dim,
                        missing_value,
                        keep_attrs,
                        legacy_kwargs,
                    )
                )
                xr_cls = load_xarray_attr("skyborn.calc.geostrophic", "GeostrophicWind")
                return xr_cls(
                    z,
                    missing_value=resolved_missing,
                    keep_attrs=resolved_keep_attrs,
                    lon_dim=lon_dim,
                    lat_dim=lat_dim,
                    lev_dim=lev_dim,
                    time_dim=time_dim,
                )
            return super().__call__(
                z,
                glon,
                glat,
                lon_dim,
                missing_value=missing_value,
                lat_dim=lat_dim,
                lev_dim=lev_dim,
                time_dim=time_dim,
                keep_attrs=keep_attrs,
                **legacy_kwargs,
            )


class GeostrophicWind(metaclass=_GeostrophicWindMeta):
    """
    Class-based interface for geostrophic wind calculations.

    Automatically dispatches ``xarray.DataArray`` inputs to
    :class:`skyborn.calc.geostrophic.xarray.GeostrophicWind` (preserving
    coordinates and CF metadata without requiring ``glon``, ``glat``, or
    dimension indices) while routing NumPy array inputs directly to the compiled
    backend.

    Parameters
    ----------
    z : ndarray or xr.DataArray
        Geopotential height data [gpm]
    glon : ndarray, optional
        Longitude coordinates [degrees] (required for NumPy arrays; omitted for
        ``xarray.DataArray`` inputs)
    glat : ndarray, optional
        Latitude coordinates [degrees] (required for NumPy arrays; omitted for
        ``xarray.DataArray`` inputs)
    lon_dim : int or str, optional
        Longitude dimension index or name.
    missing_value : float, optional
        Missing value identifier (default: -999.0)
    lat_dim : int or str, optional
        Latitude dimension index or name.
    lev_dim : int or str, optional
        Vertical level dimension index or name.
    time_dim : int or str, optional
        Time dimension index or name.
    keep_attrs : bool, optional
        Preserve input DataArray attributes in xarray outputs (only supported
        for ``xarray.DataArray`` inputs)

    Notes
    -----
    Compatibility: the legacy ``dim_order`` parameter is deprecated and
    scheduled for removal in Skyborn 1.0; prefer ``lon_dim``, ``lat_dim``,
    ``lev_dim``, and ``time_dim``.

    Examples
    --------
    >>> # Create GeostrophicWind instance (longitude cyclicity auto-detected)
    >>> gw = GeostrophicWind(z, glon, glat, lon_dim=3, lat_dim=2, lev_dim=1, time_dim=0)
    >>>
    >>> # Get wind components
    >>> ug, vg = gw.uv_components()
    >>>
    >>> # Calculate derived quantities
    >>> speed = gw.speed()
    >>>
    >>> # Access original data
    >>> z_orig = gw.geopotential_height
    """

    def __init__(
        self,
        z: np.ndarray | Any,
        glon: np.ndarray | float | None = None,
        glat: np.ndarray | bool | None = None,
        lon_dim: int | str | None = None,
        missing_value: float = -999.0,
        *,
        lat_dim: int | str | None = None,
        lev_dim: int | str | None = None,
        time_dim: int | str | None = None,
        keep_attrs: Any = _UNSET,
        **legacy_kwargs: Any,
    ):
        dim_order = _resolve_numpy_dim_order(
            "GeostrophicWind",
            z,
            lon_dim,
            lat_dim,
            lev_dim,
            time_dim,
            legacy_kwargs,
            stacklevel=5,
        )
        _validate_numpy_geostrophic_args(
            "GeostrophicWind", glon, glat, dim_order, keep_attrs
        )
        assert isinstance(dim_order, str)
        self._z_original = np.asarray(z)
        self._glon = np.asarray(glon)
        self._glat = np.asarray(glat)
        self._dim_order = dim_order
        self._missing_value = missing_value
        # Calculate winds on initialization without triggering duplicate warnings
        if geostrophic_wind is _DEFAULT_GEOSTROPHIC_WIND:
            self._ug, self._vg = _geostrophic_wind_numpy(
                self._z_original, self._glon, self._glat, dim_order, missing_value
            )
        else:
            self._ug, self._vg = geostrophic_wind(
                self._z_original,
                self._glon,
                self._glat,
                dim_order,
                missing_value=missing_value,
            )

    @property
    def geopotential_height(self) -> np.ndarray:
        """Original geopotential height data."""
        return self._z_original

    @property
    def longitude(self) -> np.ndarray:
        """Longitude coordinates."""
        return self._glon

    @property
    def latitude(self) -> np.ndarray:
        """Latitude coordinates."""
        return self._glat

    def uv_components(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return zonal and meridional wind components.

        Returns
        -------
        ug : ndarray
            Zonal (eastward) geostrophic wind component [m/s]
        vg : ndarray
            Meridional (northward) geostrophic wind component [m/s]
        """
        return self._ug, self._vg

    def speed(self) -> np.ndarray:
        """
        Calculate geostrophic wind speed.

        Returns
        -------
        speed : ndarray
            Geostrophic wind speed [m/s]
        """
        # Handle missing values properly
        if np.isnan(self._missing_value):
            ug_missing = np.isnan(self._ug)
            vg_missing = np.isnan(self._vg)
        else:
            ug_missing = self._ug == self._missing_value
            vg_missing = self._vg == self._missing_value

        ug_valid = np.where(ug_missing, 0, self._ug)
        vg_valid = np.where(vg_missing, 0, self._vg)

        speed = np.sqrt(ug_valid**2 + vg_valid**2)

        # Restore missing values where either component was missing
        missing_mask = ug_missing | vg_missing
        speed = np.where(missing_mask, self._missing_value, speed)

        return np.asarray(speed)


_gw_init_sig = inspect.signature(GeostrophicWind.__init__)
setattr(
    GeostrophicWind,
    "__signature__",
    _gw_init_sig.replace(
        parameters=tuple(_gw_init_sig.parameters.values())[1:],
        return_annotation=inspect.Signature.empty,
    ),
)
_DEFAULT_GEOSTROPHIC_WIND_CLS = GeostrophicWind


# Convenience functions matching windspharm naming conventions


def geostrophic_uv(
    z: np.ndarray | Any,
    glon: np.ndarray | float | None = None,
    glat: np.ndarray | bool | None = None,
    lon_dim: int | str | None = None,
    missing_value: float = -999.0,
    *,
    lat_dim: int | str | None = None,
    lev_dim: int | str | None = None,
    time_dim: int | str | None = None,
    keep_attrs: Any = _UNSET,
    **legacy_kwargs: Any,
) -> Any:
    """
    Calculate geostrophic wind components directly.

    This function calculates geostrophic wind components (ug, vg) from
    geopotential height fields. Automatically dispatches ``xarray.DataArray``
    inputs to :class:`skyborn.calc.geostrophic.xarray.GeostrophicWind` without
    requiring ``glon``, ``glat``, or dimension indices.

    Parameters
    ----------
    z : ndarray or xr.DataArray
        Geopotential height data [gpm]. Can be 2D, 3D, or 4D.
        Must contain latitude and longitude dimensions.
    glon : ndarray, shape (nlon,), optional
        Longitude coordinates in degrees (required for NumPy arrays; omitted
        for ``xarray.DataArray`` inputs)
    glat : ndarray, shape (nlat,), optional
        Latitude coordinates in degrees (required for NumPy arrays; omitted for
        ``xarray.DataArray`` inputs)
    lon_dim : int or str, optional
        Longitude dimension index or name.
    missing_value : float, optional
        Missing value identifier (default: -999.0)
    lat_dim : int or str, optional
        Latitude dimension index or name.
    lev_dim : int or str, optional
        Vertical level dimension index or name.
    time_dim : int or str, optional
        Time dimension index or name.
    keep_attrs : bool, optional
        Preserve input DataArray attributes in xarray outputs (only supported
        for ``xarray.DataArray`` inputs)

    Returns
    -------
    ug : ndarray or xr.DataArray
        Zonal geostrophic wind component [m/s] (same shape as input z)
    vg : ndarray or xr.DataArray
        Meridional geostrophic wind component [m/s] (same shape as input z)

    Notes
    -----
    - Longitude cyclicity is automatically detected
    - Latitude ordering is automatically ensured to be south-to-north
    - Uses optimized Fortran backend with SIMD optimization
    - Compatibility: the legacy ``dim_order`` parameter is deprecated and
      scheduled for removal in Skyborn 1.0; prefer ``lon_dim``, ``lat_dim``,
      ``lev_dim``, and ``time_dim``.
    """
    if is_xarray_dataarray(z):
        resolved_missing, resolved_keep_attrs = _resolve_xarray_geostrophic_args(
            "geostrophic_uv",
            glon,
            glat,
            lon_dim,
            missing_value,
            keep_attrs,
            legacy_kwargs,
        )
        xr_cls = load_xarray_attr("skyborn.calc.geostrophic", "GeostrophicWind")
        return xr_cls(
            z,
            missing_value=resolved_missing,
            keep_attrs=resolved_keep_attrs,
            lon_dim=lon_dim,
            lat_dim=lat_dim,
            lev_dim=lev_dim,
            time_dim=time_dim,
        ).uv_components()

    dim_order = _resolve_numpy_dim_order(
        "geostrophic_uv", z, lon_dim, lat_dim, lev_dim, time_dim, legacy_kwargs
    )
    _validate_numpy_geostrophic_args(
        "geostrophic_uv", glon, glat, dim_order, keep_attrs
    )
    assert isinstance(dim_order, str)
    if GeostrophicWind is _DEFAULT_GEOSTROPHIC_WIND_CLS:
        return _geostrophic_wind_numpy(
            z, np.asarray(glon), np.asarray(glat), dim_order, missing_value
        )
    gw = GeostrophicWind(z, glon, glat, dim_order, missing_value=missing_value)
    return gw.uv_components()


def geostrophic_speed(
    z: np.ndarray | Any,
    glon: np.ndarray | float | None = None,
    glat: np.ndarray | bool | None = None,
    lon_dim: int | str | None = None,
    missing_value: float = -999.0,
    *,
    lat_dim: int | str | None = None,
    lev_dim: int | str | None = None,
    time_dim: int | str | None = None,
    keep_attrs: Any = _UNSET,
    **legacy_kwargs: Any,
) -> Any:
    """
    Calculate geostrophic wind speed directly.

    This function calculates geostrophic wind speed from geopotential height
    fields. Automatically dispatches ``xarray.DataArray`` inputs to
    :class:`skyborn.calc.geostrophic.xarray.GeostrophicWind` without requiring
    ``glon``, ``glat``, or dimension indices.

    Parameters
    ----------
    z : ndarray or xr.DataArray
        Geopotential height data [gpm]. Can be 2D, 3D, or 4D.
        Must contain latitude and longitude dimensions.
    glon : ndarray, shape (nlon,), optional
        Longitude coordinates in degrees (required for NumPy arrays; omitted
        for ``xarray.DataArray`` inputs)
    glat : ndarray, shape (nlat,), optional
        Latitude coordinates in degrees (required for NumPy arrays; omitted for
        ``xarray.DataArray`` inputs)
    lon_dim : int or str, optional
        Longitude dimension index or name.
    missing_value : float, optional
        Missing value identifier (default: -999.0)
    lat_dim : int or str, optional
        Latitude dimension index or name.
    lev_dim : int or str, optional
        Vertical level dimension index or name.
    time_dim : int or str, optional
        Time dimension index or name.
    keep_attrs : bool, optional
        Preserve input DataArray attributes in xarray outputs (only supported
        for ``xarray.DataArray`` inputs)

    Returns
    -------
    speed : ndarray or xr.DataArray
        Geostrophic wind speed [m/s] (same shape as input z)

    Notes
    -----
    - Longitude cyclicity is automatically detected
    - Latitude ordering is automatically ensured to be south-to-north
    - Speed calculated as sqrt(ug² + vg²)
    - Missing values are properly handled
    - Compatibility: the legacy ``dim_order`` parameter is deprecated and
      scheduled for removal in Skyborn 1.0; prefer ``lon_dim``, ``lat_dim``,
      ``lev_dim``, and ``time_dim``.
    """
    if is_xarray_dataarray(z):
        resolved_missing, resolved_keep_attrs = _resolve_xarray_geostrophic_args(
            "geostrophic_speed",
            glon,
            glat,
            lon_dim,
            missing_value,
            keep_attrs,
            legacy_kwargs,
        )
        xr_cls = load_xarray_attr("skyborn.calc.geostrophic", "GeostrophicWind")
        return xr_cls(
            z,
            missing_value=resolved_missing,
            keep_attrs=resolved_keep_attrs,
            lon_dim=lon_dim,
            lat_dim=lat_dim,
            lev_dim=lev_dim,
            time_dim=time_dim,
        ).speed()

    dim_order = _resolve_numpy_dim_order(
        "geostrophic_speed", z, lon_dim, lat_dim, lev_dim, time_dim, legacy_kwargs
    )
    _validate_numpy_geostrophic_args(
        "geostrophic_speed", glon, glat, dim_order, keep_attrs
    )
    assert isinstance(dim_order, str)
    if GeostrophicWind is not _DEFAULT_GEOSTROPHIC_WIND_CLS:
        gw = GeostrophicWind(z, glon, glat, dim_order, missing_value=missing_value)
        return gw.speed()
    ug, vg = _geostrophic_wind_numpy(
        z, np.asarray(glon), np.asarray(glat), dim_order, missing_value
    )
    if np.isnan(missing_value):
        ug_missing = np.isnan(ug)
        vg_missing = np.isnan(vg)
    else:
        ug_missing = ug == missing_value
        vg_missing = vg == missing_value
    ug_valid = np.where(ug_missing, 0, ug)
    vg_valid = np.where(vg_missing, 0, vg)
    speed = np.sqrt(ug_valid**2 + vg_valid**2)
    return np.where(ug_missing | vg_missing, missing_value, speed)
