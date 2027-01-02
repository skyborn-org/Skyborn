"""
WMO tropopause calculation for xarray DataArrays.

This module provides functions to calculate tropopause properties from xarray
DataArrays using the WMO definition. It automatically detects spatial coordinates
and preserves coordinate information and metadata throughout the computation process.
In addition to full latitude-longitude grids, it supports time-varying meridional
or zonal cross-sections such as `(time, level, lat)` and `(time, level, lon)`.

*** DATA REQUIREMENTS ***
- CRITICAL: This function requires ISOBARIC (constant pressure level) data
- Temperature data must be provided on constant pressure levels
- Pressure levels must be sorted in ASCENDING order (low pressure/high altitude to high pressure/low altitude)
- For model level data, first interpolate to pressure levels before using this function

Main Functions:
    trop_wmo : Calculate WMO tropopause properties for xarray DataArray

Examples:
    >>> import xarray as xr
    >>> import numpy as np
    >>> from skyborn.calc.troposphere.xarray import trop_wmo
    >>>
    >>> # Load isobaric atmospheric data
    >>> ds = xr.open_dataset('era5_pressure_levels.nc')  # Already on isobaric levels
    >>> result = trop_wmo(ds.temperature)  # Auto-generates pressure from level coordinate
    >>> print(result.pressure.attrs)  # Original attributes preserved
"""

from __future__ import annotations

import logging
from typing import Any

__all__ = ["trop_wmo"]


import numpy as np
import xarray as xr

from skyborn._param_compat import resolve_deprecated_kwargs

from .._xarray_coords import detect_axis_indices
from . import core

_TROP_XR_LEGACY_ALIASES = {
    "xdim": "lon_dim",
    "ydim": "lat_dim",
    "levdim": "lev_dim",
    "timedim": "time_dim",
}

logger = logging.getLogger(__name__)

# Type aliases
DataArray = xr.DataArray


def _detect_atmospheric_dimensions(
    data_array: DataArray,
) -> tuple[int | None, int | None, int, int | None]:
    """
    Auto-detect dimension indices for atmospheric data in xarray DataArray.
    Supports 1D profiles, 2D cross-sections, 3D grids or time-varying
    cross-sections, and 4D time-varying grids.

    Parameters
    ----------
    data_array : xr.DataArray
        Atmospheric data to analyze

    Returns
    -------
    xdim : int, optional
        Longitude dimension index (None for 2D data without longitude)
    ydim : int, optional
        Latitude dimension index (None for 2D data without latitude)
    levdim : int
        Vertical level dimension index
    timedim : int, optional
        Time dimension index (None if not found)

    Raises
    ------
    ValueError
        If level dimension cannot be identified
    """
    dims = data_array.dims
    xdim, ydim, levdim, timedim = detect_axis_indices(data_array)

    # Level dimension is required
    if levdim is None:
        raise ValueError(
            f"Could not auto-detect level dimension. Found dims: {dims}. "
            f"Please specify levdim explicitly."
        )

    # Check dimension requirements based on data dimensionality
    ndim = data_array.ndim
    if ndim == 1:
        # 1D profile data - only need level dimension
        pass
    elif ndim == 2:
        # 2D data - need at least one spatial dimension (lat or lon)
        if xdim is None and ydim is None:
            raise ValueError(
                f"For 2D data, need at least one spatial dimension (lat or lon). "
                f"Found dims: {dims}"
            )
    elif ndim == 3:
        has_full_horizontal_grid = xdim is not None and ydim is not None
        has_time_cross_section = timedim is not None and (
            xdim is not None or ydim is not None
        )

        if not (has_full_horizontal_grid or has_time_cross_section):
            raise ValueError(
                f"For 3D data, need both lat and lon dimensions unless one dimension is time. "
                f"Found dims: {dims}. "
                f"Please specify xdim and ydim explicitly."
            )
    elif ndim >= 4:
        # 4D+ data - need both lat and lon dimensions
        if xdim is None or ydim is None:
            raise ValueError(
                f"For {ndim}D data, need both lat and lon dimensions. Found dims: {dims}. "
                f"Please specify xdim and ydim explicitly."
            )

    return xdim, ydim, levdim, timedim


def trop_wmo(
    temperature: DataArray,
    pressure: DataArray | None = None,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    lev_dim: int | str | None = None,
    time_dim: int | str | None = None,
    pressure_unit: str = "hPa",
    lapse_criterion: float = 2.0,
    missing_value: float = np.nan,
    keep_attrs: bool = True,
    auto_sort_levels: bool = True,
    **legacy_kwargs: Any,
) -> xr.Dataset:
    """
    Calculate WMO tropopause properties for xarray DataArrays.

    This function processes gridded atmospheric data to find the tropopause
    following the WMO definition (lapse rate < 2 K/km). It automatically
    detects coordinate dimensions and preserves all metadata.

    *** DESIGNED FOR ISOBARIC DATA ***

    Parameters
    ----------
    temperature : xarray.DataArray
        Atmospheric temperature data [K] on isobaric (constant pressure) levels.
        Can be a 1D profile, a 2D `(level, lat)` / `(level, lon)` cross-section,
        a 3D `(level, lat, lon)` grid or `(time, level, lat)` / `(time, level, lon)`
        time-varying cross-section, or a 4D `(time, level, lat, lon)` array.
        Must have level coordinate (for pressure generation) if pressure is not provided.
    pressure : xarray.DataArray, optional
        Atmospheric pressure data [hPa or Pa] on isobaric levels. If None, will be
        automatically generated from temperature's level coordinate.
        **CRITICAL**: Pressure levels MUST be sorted in ASCENDING order
        (from low pressure/high altitude to high pressure/low altitude).
        This is required by the underlying WMO tropopause algorithm.
    lon_dim : int or str, optional
        Longitude dimension index/name. Auto-detected if None. Not required for 1D profiles.
        For `(time, level, lat)` cross-sections, the missing longitude axis may be
        left as None or passed explicitly as -1.
    lat_dim : int or str, optional
        Latitude dimension index/name. Auto-detected if None. Not required for 1D profiles.
        For `(time, level, lon)` cross-sections, the missing latitude axis may be
        left as None or passed explicitly as -1.
    lev_dim : int or str, optional
        Vertical level dimension index/name. Auto-detected if None.
    time_dim : int or str, optional
        Time dimension index/name. Auto-detected if None.
    pressure_unit : str, default 'hPa'
        Unit of pressure data ('hPa' or 'Pa')
    lapse_criterion : float, default 2.0
        WMO lapse rate criterion [K/km] for tropopause definition
    missing_value : float, default np.nan
        Value to use for missing data
    keep_attrs : bool, default True
        Preserve input DataArray attributes in output
    auto_sort_levels : bool, default True
        Automatically sort pressure levels in ascending order along the level dimension

    Returns
    -------
    xarray.Dataset
        Dataset containing tropopause properties:

        For multi-dimensional data (2D, 3D, 4D):
        - 'pressure': Tropopause pressure [hPa] with spatial/temporal coordinates
        - 'height': Tropopause height [m] with spatial/temporal coordinates
        - 'level_index': Tropopause level index (0-based)
        - 'lapse_rate': Tropopause lapse rate [K/km]
        - 'success': Success flag for each grid point

        For 1D profile data:
        - Same variables but as scalar values (0D DataArrays)

    Examples
    --------
    **1D Profile Analysis (Isobaric Data):**

    >>> import xarray as xr
    >>> import numpy as np
    >>> from skyborn.calc.troposphere.xarray import trop_wmo
    >>>
    >>> # Create 1D isobaric profile (ascending pressure order)
    >>> temp_profile = xr.DataArray(
    ...     [210, 230, 250, 270, 280, 288],  # Temperature decreasing with altitude
    ...     dims=['level'],
    ...     coords={'level': [100, 300, 500, 700, 850, 1000]}  # hPa - ASCENDING order
    ... )
    >>> result = trop_wmo(temp_profile)
    >>> print(f"Tropopause: {float(result.pressure)} hPa, {float(result.height)} m")

    **Simplified Interface (Auto-pressure generation from isobaric levels):**

    >>> # Load ERA5 pressure level data (already isobaric)
    >>> ds = xr.open_dataset('era5_pressure_levels.nc')  # Has 'level' coordinate in hPa
    >>> result = trop_wmo(ds.temperature)  # Pressure auto-generated from level coordinate
    >>> print(f"Tropopause pressure shape: {result.pressure.shape}")

    **2D Spatial Analysis (Isobaric Cross-sections):**

    >>> # Analyze latitude or longitude cross-sections on isobaric levels
    >>> temp_2d = ds.temperature.isel(time=0, lon=0)  # (level, lat) - isobaric levels
    >>> result = trop_wmo(temp_2d)
    >>> # Result shape: (lat,)

    **3D Time-Varying Cross-section (Isobaric Data):**

    >>> temp_time_lat = ds.temperature.isel(lon=0)  # (time, level, lat)
    >>> result = trop_wmo(temp_time_lat)
    >>> # Result shape: (time, lat)
    >>>
    >>> # Explicitly mark the missing horizontal axis if desired
    >>> result = trop_wmo(
    ...     temp_time_lat,
    ...     lon_dim=None,  # lon_dim=-1 is also accepted in the xarray wrapper
    ...     lat_dim='lat',
    ...     lev_dim='level',
    ...     time_dim='time',
    ... )

    **Advanced usage with explicit isobaric pressure:**

    >>> # Ensure pressure levels are in ascending order
    >>> result = trop_wmo(
    ...     temperature_data,  # On isobaric levels
    ...     pressure=pressure_data,  # Corresponding isobaric pressure levels
    ...     lon_dim='longitude', lat_dim='latitude', lev_dim='level',
    ...     lapse_criterion=2.5  # Custom WMO criterion
    ... )

    **4D Time Series (Isobaric Data):**

    >>> # Multi-year isobaric climate data
    >>> result = trop_wmo(temperature_4d)  # (time, level, lat, lon) - isobaric levels
    >>> # Result preserves time dimension: (time, lat, lon)
    >>> seasonal_mean = result.height.groupby('time.season').mean()

    Notes
    -----
    - This function is optimized for **ISOBARIC data** (constant pressure levels).
    - For model level data, first interpolate to pressure levels before using this function.
    - Requires the compiled `skyborn-backend` wheel (`pip install skyborn-backend`).
    - The underlying algorithm follows the WMO (1957) tropopause definition.
    - Compatibility: the legacy keyword aliases ``xdim``, ``ydim``, ``levdim``,
      and ``timedim`` are still accepted with a ``DeprecationWarning`` and are
      scheduled for removal in Skyborn 1.0; prefer ``lon_dim``, ``lat_dim``,
      ``lev_dim``, and ``time_dim``.

    The function automatically:
    - Detects spatial and temporal coordinates using metadata
    - Handles missing values (NaN or masked arrays)
    - Preserves all coordinate information and attributes
    - Works with multi-dimensional isobaric data

    See Also
    --------
    skyborn.calc.troposphere.core.trop_wmo : Lower-level function for numpy arrays
    """
    resolved = resolve_deprecated_kwargs(
        "trop_wmo",
        {
            "lon_dim": lon_dim,
            "lat_dim": lat_dim,
            "lev_dim": lev_dim,
            "time_dim": time_dim,
        },
        _TROP_XR_LEGACY_ALIASES,
        legacy_kwargs,
    )
    xdim = resolved["lon_dim"]
    ydim = resolved["lat_dim"]
    levdim = resolved["lev_dim"]
    timedim = resolved["time_dim"]

    # Validate input types
    if not isinstance(temperature, xr.DataArray):
        raise TypeError(
            f"temperature must be xarray.DataArray, got {type(temperature).__name__}"
        )

    if pressure is not None and not isinstance(pressure, xr.DataArray):
        raise TypeError(
            f"pressure must be xarray.DataArray or None, got {type(pressure).__name__}"
        )

    # Validate pressure_unit early
    core._parse_pressure_unit(pressure_unit)

    # Generate pressure from temperature level coordinate if not provided
    if pressure is None:
        # Auto-detect dimensions from temperature first
        xdim_auto, ydim_auto, levdim_auto, timedim_auto = (
            _detect_atmospheric_dimensions(temperature)
        )

        # Use detected level dimension
        level_dim_name = list(temperature.dims)[levdim_auto]

        if level_dim_name not in temperature.coords:
            raise ValueError(
                f"Cannot generate pressure: temperature must have '{level_dim_name}' coordinate "
                f"when pressure is not provided. Available coordinates: {list(temperature.coords.keys())}"
            )

        # Get level coordinate values (assumed to be pressure levels)
        level_coord = temperature.coords[level_dim_name]
        pressure_levels = level_coord.values

        # Create 1D pressure array (optimized for isobaric data)
        pressure = xr.DataArray(
            pressure_levels,
            dims=[level_dim_name],
            coords={level_dim_name: level_coord},
            attrs={
                "units": pressure_unit,
                "long_name": "Atmospheric pressure levels",
                "description": f"1D isobaric pressure levels from {level_dim_name} coordinate",
            },
        )

        logger.info(
            "Generated pressure from level coordinate '%s' with %d levels (%.1f-%.1f %s)",
            level_dim_name,
            len(pressure_levels),
            pressure_levels.min(),
            pressure_levels.max(),
            pressure_unit,
        )

    # Auto-detect dimensions if not provided
    # Use temperature for dimension detection since pressure might be 1D
    if (
        levdim is None
        or (temperature.ndim >= 3 and (xdim is None or ydim is None))
        or (temperature.ndim == 2 and xdim is None and ydim is None)
    ):
        xdim_auto, ydim_auto, levdim_auto, timedim_auto = (
            _detect_atmospheric_dimensions(temperature)
        )
        if xdim is None:
            xdim = xdim_auto
        if ydim is None:
            ydim = ydim_auto
        if levdim is None:
            levdim = levdim_auto
        if timedim is None:
            timedim = timedim_auto

    # Convert dimension names to indices if needed (based on temperature dimensions)
    if isinstance(xdim, str):
        xdim = list(temperature.dims).index(xdim) if xdim in temperature.dims else None
    if isinstance(ydim, str):
        ydim = list(temperature.dims).index(ydim) if ydim in temperature.dims else None
    if isinstance(levdim, str):
        levdim = (
            list(temperature.dims).index(levdim) if levdim in temperature.dims else None
        )
    if isinstance(timedim, str):
        timedim = (
            list(temperature.dims).index(timedim)
            if timedim in temperature.dims
            else None
        )

    if levdim is None:
        raise ValueError("Could not detect vertical level dimension.")

    from skyborn._dask import (
        any_dask_backed,
        ensure_contiguous_array,
        is_dask_backed,
        validate_single_chunk_core_dims,
    )

    level_dim_name = str(temperature.dims[levdim])
    needs_block_sort = False

    # Sort pressure levels if requested
    if auto_sort_levels:
        # For 1D pressure, check if it's sorted
        if pressure.ndim == 1:
            if is_dask_backed(pressure):
                needs_block_sort = True
            else:
                # Check 1D pressure values directly
                if not np.all(pressure.values[:-1] <= pressure.values[1:]):
                    # Sort both pressure and temperature
                    sort_indices = np.argsort(pressure.values)
                    pressure = pressure.isel({pressure.dims[0]: sort_indices})
                    temperature = temperature.isel({level_dim_name: sort_indices})
        else:
            # Multi-dimensional pressure - use existing logic
            # Check if sorting is needed by examining pressure coordinate
            if level_dim_name in pressure.coords and not is_dask_backed(
                pressure.coords[level_dim_name]
            ):
                level_coord = pressure.coords[level_dim_name]
                level_values = level_coord.values

                # Check if already sorted in ascending order
                if not np.all(level_values[:-1] <= level_values[1:]):
                    # Sort both pressure and temperature by level coordinate
                    pressure = pressure.sortby(level_dim_name)
                    temperature = temperature.sortby(level_dim_name)
            elif is_dask_backed(pressure):
                # Avoid eager sample_profile.values read on Dask arrays
                needs_block_sort = True
            else:
                # No level coordinate, check actual pressure values
                # Take a sample pressure profile to check ordering
                sample_indices = {
                    dim: 0 for dim in pressure.dims if dim != level_dim_name
                }
                sample_profile = pressure.isel(sample_indices)

                if not np.all(sample_profile.values[:-1] <= sample_profile.values[1:]):
                    # Need to sort - create sorting index
                    sort_indices = np.argsort(sample_profile.values)

                    # Apply sorting to both arrays
                    pressure = pressure.isel({level_dim_name: sort_indices})
                    temperature = temperature.isel({level_dim_name: sort_indices})

    if any_dask_backed(temperature, pressure):
        p_core_dim = (
            str(pressure.dims[0])
            if pressure.ndim == 1
            else level_dim_name
        )
        validate_single_chunk_core_dims(
            temperature, [level_dim_name], func_name="trop_wmo"
        )
        validate_single_chunk_core_dims(pressure, [p_core_dim], func_name="trop_wmo")

        idx_dtype = np.int64 if temperature.ndim == 1 else np.int32

        def _trop_wmo_block(
            temp_b: np.ndarray, pres_b: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            t_c = ensure_contiguous_array(temp_b)
            p_c = ensure_contiguous_array(pres_b)

            if needs_block_sort:
                if p_c.ndim == 1:
                    if not np.all(p_c[:-1] <= p_c[1:]):
                        sort_idx = np.argsort(p_c)
                        p_c = ensure_contiguous_array(p_c[sort_idx])
                        t_c = ensure_contiguous_array(np.take(t_c, sort_idx, axis=-1))
                else:
                    sample_p = p_c.reshape((-1, p_c.shape[-1]))[0]
                    if not np.all(sample_p[:-1] <= sample_p[1:]):
                        sort_idx = np.argsort(sample_p)
                        p_c = ensure_contiguous_array(np.take(p_c, sort_idx, axis=-1))
                        t_c = ensure_contiguous_array(np.take(t_c, sort_idx, axis=-1))

            res: dict[str, Any]
            if t_c.ndim == 1:
                res = core.trop_wmo_profile(
                    t_c,
                    p_c,
                    pressure_unit=pressure_unit,
                    lapse_criterion=lapse_criterion,
                    missing_value=missing_value,
                )
            else:
                if t_c.ndim == 2:
                    b_ydim, b_xdim, b_levdim, b_timedim = 0, -1, 1, -1
                elif t_c.ndim == 3:
                    b_ydim, b_xdim, b_levdim, b_timedim = 0, 1, 2, -1
                elif t_c.ndim == 4:
                    b_timedim, b_ydim, b_xdim, b_levdim = 0, 1, 2, 3
                else:
                    lead_shape = t_c.shape[:-1]
                    t_2d = t_c.reshape((-1, t_c.shape[-1]))
                    p_in = (
                        p_c if p_c.ndim == 1 else p_c.reshape((-1, p_c.shape[-1]))
                    )
                    res_2d = core.trop_wmo(
                        t_2d,
                        p_in,
                        lon_dim=-1,
                        lat_dim=0,
                        lev_dim=1,
                        time_dim=-1,
                        pressure_unit=pressure_unit,
                        lapse_criterion=lapse_criterion,
                        missing_value=missing_value,
                        check_pressure_order=not auto_sort_levels,
                    )
                    res = {
                        k: np.asarray(v).reshape(lead_shape) for k, v in res_2d.items()
                    }
                    return (
                        np.asarray(res["pressure"], dtype=np.float64),
                        np.asarray(res["height"], dtype=np.float64),
                        np.asarray(res["level_index"], dtype=idx_dtype),
                        np.asarray(res["lapse_rate"], dtype=np.float64),
                        np.asarray(res["success"], dtype=bool),
                    )
                res = core.trop_wmo(
                    t_c,
                    p_c,
                    lon_dim=b_xdim,
                    lat_dim=b_ydim,
                    lev_dim=b_levdim,
                    time_dim=b_timedim,
                    pressure_unit=pressure_unit,
                    lapse_criterion=lapse_criterion,
                    missing_value=missing_value,
                    check_pressure_order=not auto_sort_levels,
                )

            return (
                np.asarray(res["pressure"], dtype=np.float64),
                np.asarray(res["height"], dtype=np.float64),
                np.asarray(res["level_index"], dtype=idx_dtype),
                np.asarray(res["lapse_rate"], dtype=np.float64),
                np.asarray(res["success"], dtype=bool),
            )

        p_out, h_out, idx_out, lr_out, ok_out = xr.apply_ufunc(
            _trop_wmo_block,
            temperature,
            pressure,
            input_core_dims=[[level_dim_name], [p_core_dim]],
            output_core_dims=[[], [], [], [], []],
            dask="parallelized",
            output_dtypes=[np.float64, np.float64, idx_dtype, np.float64, bool],
            keep_attrs=False,
        )
        output_dims = [d for d in temperature.dims if d != level_dim_name]
        if output_dims:
            p_out = p_out.transpose(*output_dims)
            h_out = h_out.transpose(*output_dims)
            idx_out = idx_out.transpose(*output_dims)
            lr_out = lr_out.transpose(*output_dims)
            ok_out = ok_out.transpose(*output_dims)

        result: dict[str, Any] = {
            "pressure": p_out.data,
            "height": h_out.data,
            "level_index": idx_out.data,
            "lapse_rate": lr_out.data,
            "success": ok_out.data,
        }
    else:
        # Extract numpy arrays
        pressure_data = pressure.values
        temperature_data = temperature.values

        # Handle different dimensionalities
        if temperature.ndim == 1:
            # 1D profile - use dedicated profile function
            result = core.trop_wmo_profile(
                temperature_data,
                pressure_data,
                pressure_unit=pressure_unit,
                lapse_criterion=lapse_criterion,
                missing_value=missing_value,
            )

            # Convert scalar results to 0D arrays for consistency
            result = {key: np.asarray(val) for key, val in result.items()}
        else:
            # Multi-dimensional data - use grid function with optimized 1D pressure
            # Use -1 as a placeholder for missing dimensions
            xdim_arg = xdim if xdim is not None else -1
            ydim_arg = ydim if ydim is not None else -1
            timedim_arg = timedim if timedim is not None else -1

            # Call the core tropopause calculation function with 1D pressure optimization
            result = core.trop_wmo(
                temperature_data,
                pressure_data,  # This will be 1D for isobaric data
                lon_dim=xdim_arg,
                lat_dim=ydim_arg,
                lev_dim=levdim,
                time_dim=timedim_arg,
                pressure_unit=pressure_unit,
                lapse_criterion=lapse_criterion,
                missing_value=missing_value,
                check_pressure_order=not auto_sort_levels,  # Skip check if we already sorted
            )

    # Create output Dataset with proper coordinates
    output_coords: dict[Any, Any]
    if temperature.ndim == 1:
        # For 1D profiles, output is scalar
        output_dims = []
        output_coords = {}
    else:
        # For multi-dimensional data, remove level dimension
        output_dims = list(temperature.dims)
        level_dim_name = output_dims.pop(levdim)

        # Create coordinates for output (excluding level)
        output_coords = {}
        for dim_name in output_dims:
            if dim_name in temperature.coords:
                output_coords[dim_name] = temperature.coords[dim_name]

    # Create DataArrays for each output variable
    data_vars = {}

    # Pressure variable
    data_vars["pressure"] = xr.DataArray(
        result["pressure"],
        dims=output_dims,
        coords=output_coords,
        attrs={
            "long_name": "Tropopause pressure",
            "units": "hPa",
            "standard_name": "tropopause_air_pressure",
            "description": "WMO tropopause pressure calculated using lapse rate criterion",
        },
    )

    # Height variable
    data_vars["height"] = xr.DataArray(
        result["height"],
        dims=output_dims,
        coords=output_coords,
        attrs={
            "long_name": "Tropopause height",
            "units": "m",
            "standard_name": "tropopause_altitude",
            "description": "WMO tropopause height above sea level",
        },
    )

    # Level index variable
    data_vars["level_index"] = xr.DataArray(
        result["level_index"],
        dims=output_dims,
        coords=output_coords,
        attrs={
            "long_name": "Tropopause level index",
            "units": "1",
            "description": "Zero-based index of tropopause level in input array",
        },
    )

    # Lapse rate variable
    data_vars["lapse_rate"] = xr.DataArray(
        result["lapse_rate"],
        dims=output_dims,
        coords=output_coords,
        attrs={
            "long_name": "Tropopause lapse rate",
            "units": "K km-1",
            "standard_name": "air_temperature_lapse_rate",
            "description": f"Temperature lapse rate at tropopause (threshold: {lapse_criterion} K/km)",
        },
    )

    # Success flag variable
    data_vars["success"] = xr.DataArray(
        result["success"],
        dims=output_dims,
        coords=output_coords,
        attrs={
            "long_name": "Tropopause calculation success flag",
            "description": "True where tropopause was successfully identified",
        },
    )

    # Create Dataset
    ds = xr.Dataset(data_vars)

    # Add global attributes
    ds.attrs = {
        "title": "WMO tropopause calculation results",
        "description": "Tropopause properties calculated using WMO definition",
        "lapse_rate_criterion_K_per_km": lapse_criterion,
        "pressure_unit": pressure_unit,
        "missing_value": missing_value,
        "method": "WMO tropopause definition (lapse rate criterion)",
        "software": "skyborn atmospheric calculation package",
    }

    # Preserve original attributes if requested
    if keep_attrs:
        if hasattr(pressure, "attrs") and pressure.attrs:
            ds.attrs.update(
                {f"source_pressure_{k}": v for k, v in pressure.attrs.items()}
            )
        if hasattr(temperature, "attrs") and temperature.attrs:
            ds.attrs.update(
                {f"source_temperature_{k}": v for k, v in temperature.attrs.items()}
            )

    return ds
