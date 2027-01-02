"""
Gridfill procedures for missing value interpolation with xarray interface.

This module provides functions to fill missing values in xarray DataArrays using
iterative relaxation methods to solve Poisson's equation. It preserves coordinate
information and metadata throughout the computation process.

Main Functions:
    gridfill : Fill missing values in global scalar xarray DataArrays using
        spherical PDE or spectral solvers (delegating to ``skybornspharm``)
    gridfill_vector : Fill missing values in paired ``(u, v)`` vector wind
        xarray DataArrays on the sphere (delegating to ``skybornspharm``)
    fill : Legacy planar 2D Poisson relaxation for xarray DataArrays
    fill_multiple : Legacy planar Poisson fill across multiple DataArrays
    validate_grid_coverage : Analyze grid data coverage before filling

Examples:
    >>> import xarray as xr
    >>> from skyborn.gridfill.xarray import gridfill, fill
    >>>
    >>> # Load data with missing values
    >>> data = xr.open_dataarray('temperature_with_gaps.nc')
    >>>
    >>> # Modern spherical gap filling preserving coordinates and attributes
    >>> filled_data = gridfill(data)
    >>> print(filled_data.attrs == data.attrs)
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any, cast

__all__ = [
    "fill",
    "fill_multiple",
    "gridfill",
    "gridfill_vector",
    "validate_grid_coverage",
]

import numpy as np
import numpy.ma as ma
import xarray as xr

from skybornspharm import (
    GridFillInfo,
    GridFillPlan,
)
from skybornspharm import gridfill as _spharm_gridfill
from skybornspharm import gridfill_vector as _spharm_gridfill_vector

from skyborn._param_compat import (
    resolve_deprecated_kwargs,
    resolve_deprecated_kwargs_with_sources,
)

_gridfill_core = importlib.import_module("skyborn.gridfill.gridfill")
_DEFAULT_CORE_FILL = _gridfill_core.fill

# Type aliases for better readability
DataArray = xr.DataArray

_GRIDFILL_XR_LEGACY_ALIASES = {
    "x_dim": "lon_dim",
    "y_dim": "lat_dim",
    "xdim": "lon_dim",
    "ydim": "lat_dim",
}


def _resolve_xr_dim_name(
    data: DataArray,
    dim_value: int | str,
    param_label: str,
) -> tuple[str, int]:
    """Resolve an integer axis index or dimension name to ``(dim_name, axis_idx)``."""
    if isinstance(dim_value, (int, np.integer)) and not isinstance(dim_value, bool):
        idx = int(dim_value)
        if idx < -data.ndim or idx >= data.ndim:
            raise ValueError(
                f"{param_label}={idx} is out of bounds for DataArray with "
                f"dims {list(data.dims)}"
            )
        idx = idx % data.ndim
        return str(data.dims[idx]), idx
    if isinstance(dim_value, str):
        if dim_value not in data.dims:
            raise ValueError(
                f"{param_label} '{dim_value}' not found in data dimensions: {list(data.dims)}"
            )
        return dim_value, data.dims.index(dim_value)
    raise TypeError(
        f"{param_label} must be an int, str, or None, got {type(dim_value).__name__}"
    )


def _find_spatial_coordinates(
    data: DataArray,
) -> tuple[str, str, int, int]:
    """
    Find spatial coordinate dimensions in xarray DataArray.

    This function automatically detects latitude/longitude or y/x coordinate
    dimensions in the DataArray using common naming conventions and coordinate
    attributes.

    Parameters
    ----------
    data : xarray.DataArray
        Input DataArray to analyze

    Returns
    -------
    y_name : str
        Name of the y-coordinate dimension (latitude)
    x_name : str
        Name of the x-coordinate dimension (longitude)
    y_dim : int
        Index of y-coordinate dimension
    x_dim : int
        Index of x-coordinate dimension

    Raises
    ------
    ValueError
        If spatial coordinates cannot be identified

    Notes
    -----
    Detection priority:
    1. Standard names: 'latitude'/'longitude'
    2. Axis attributes: axis='Y'/'X'
    3. Common dimension names: 'lat'/'lon', 'y'/'x'
    4. Unit attributes: 'degrees_north'/'degrees_east'
    """
    x_name = None
    y_name = None

    # Try to find coordinates by standard_name first
    for name, coord in data.coords.items():
        if hasattr(coord, "standard_name"):
            if coord.standard_name == "latitude":
                y_name = name
            elif coord.standard_name == "longitude":
                x_name = name

    # Try to find by axis attribute
    if x_name is None or y_name is None:
        for name, coord in data.coords.items():
            if hasattr(coord, "axis"):
                if coord.axis == "Y" and y_name is None:
                    y_name = name
                elif coord.axis == "X" and x_name is None:
                    x_name = name

    # Try to find by common dimension names
    if x_name is None or y_name is None:
        for name in data.dims:
            name_lower = str(name).lower()
            if y_name is None and name_lower in ["lat", "latitude", "y"]:
                y_name = name
            elif x_name is None and name_lower in ["lon", "lng", "longitude", "x"]:
                x_name = name

    # Try to find by units
    if x_name is None or y_name is None:
        for name, coord in data.coords.items():
            if hasattr(coord, "units"):
                units = getattr(coord, "units", "")
                if y_name is None and "degrees_north" in str(units):
                    y_name = name
                elif x_name is None and "degrees_east" in str(units):
                    x_name = name

    # Validate that we found both coordinates
    if x_name is None or y_name is None:
        available_dims = list(data.dims)
        available_coords = list(data.coords.keys())
        raise ValueError(
            f"Could not identify spatial coordinates automatically. "
            f"Available dimensions: {available_dims}, "
            f"Available coordinates: {available_coords}. "
            f"Please ensure your data has recognizable latitude/longitude "
            f"coordinates with appropriate metadata (standard_name, axis, or units attributes)."
        )

    # Get dimension indices
    try:
        y_dim = data.dims.index(y_name)
        x_dim = data.dims.index(x_name)
    except ValueError as e:
        raise ValueError(f"Coordinate dimension not found in data dimensions: {e}")

    return str(y_name), str(x_name), y_dim, x_dim


def _detect_cyclic_longitude(lon_coord: xr.DataArray) -> bool:
    """
    Detect if longitude coordinate is cyclic (wraps around).

    Parameters
    ----------
    lon_coord : xarray.DataArray
        Longitude coordinate to analyze

    Returns
    -------
    bool
        True if longitude appears to be cyclic (global coverage)

    Notes
    -----
    Detection criteria:
    1. Check for 'circular' attribute (iris convention)
    2. Check if span is approximately 360 degrees
    3. Check if values span from approximately -180 to 180 or 0 to 360
    """
    # Check for explicit circular attribute
    if hasattr(lon_coord, "circular") and lon_coord.circular:
        return True

    # Get longitude values
    lon_vals = lon_coord.values

    # Check if span covers ~360 degrees
    lon_span = np.max(lon_vals) - np.min(lon_vals)
    if np.abs(lon_span - 360.0) < 10.0:  # Allow some tolerance
        return True

    # Check common global longitude ranges
    lon_min, lon_max = np.min(lon_vals), np.max(lon_vals)

    # Check for 0-360 range
    if np.abs(lon_min) < 10.0 and np.abs(lon_max - 360.0) < 10.0:
        return True

    # Check for -180 to 180 range
    if np.abs(lon_min + 180.0) < 10.0 and np.abs(lon_max - 180.0) < 10.0:
        return True

    return False


def fill(
    data: DataArray,
    eps: float,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    relax: float = 0.6,
    itermax: int = 100,
    initzonal: bool = False,
    initzonal_linear: bool = False,
    cyclic: bool | None = None,
    initial_value: float = 0.0,
    verbose: bool = False,
    keep_attrs: bool = True,
    **legacy_kwargs: Any,
) -> DataArray:
    """
    Fill missing values in xarray DataArray using Poisson equation solver.

    This function fills missing values (NaN or masked values) in gridded data by
    solving Poisson's equation (∇²φ = 0) using an iterative relaxation scheme.
    The method provides smooth interpolation while preserving coordinate information
    and metadata from the input DataArray.

    Parameters
    ----------
    data : xarray.DataArray
        Input DataArray containing data with missing values to fill. Missing
        values can be NaN or masked values.
    eps : float
        Convergence tolerance. Iteration stops when the maximum residual
        falls below this threshold.
    lon_dim : int or str, optional
        Longitude (x-coordinate) dimension name or axis index. If None, will be
        detected automatically using coordinate metadata.
    lat_dim : int or str, optional
        Latitude (y-coordinate) dimension name or axis index. If None, will be
        detected automatically using coordinate metadata.
    relax : float, default 0.6
        Relaxation parameter for the iterative scheme. Must be in range
        (0, 1). Values between 0.45-0.6 typically work well.
    itermax : int, default 100
        Maximum number of iterations.
    initzonal : bool, default False
        Initialization method for missing values:
        - False: Initialize with zeros or initial_value
        - True: Initialize with zonal (x-direction) mean
    initzonal_linear : bool, default False
        Use linear interpolation for zonal initialization:
        - False: Use constant zonal mean (if initzonal=True)
        - True: Use linear interpolation between valid points in each latitude band
        This provides better initial conditions by connecting valid data points
        with linear interpolation rather than using a constant mean value.
        Can be used with both cyclic and non-cyclic data.
    cyclic : bool, optional
        Whether the x-coordinate is cyclic (e.g., longitude wrapping).
        If None, will be detected automatically for longitude coordinates.
    initial_value : float, default 0.0
        Initial value to use for missing grid points when initzonal=False.
        This provides a custom starting guess for the iterative solver.
        When initzonal=True, this value may still be used in combination
        with the zonal mean for enhanced initialization.
    verbose : bool, default False
        Print convergence information for each slice.
    keep_attrs : bool, default True
        Preserve input DataArray attributes in output.

    Returns
    -------
    filled_data : xarray.DataArray
        DataArray with missing values filled, preserving coordinates and
        optionally attributes from input.

    Raises
    ------
    ValueError
        If spatial coordinates cannot be identified or are invalid
    TypeError
        If input is not an xarray DataArray

    Warnings
    --------
    Issues warning if algorithm fails to converge on any slices

    Notes
    -----
    The algorithm solves:
    ∇²φ = (∂²φ/∂x²) + (∂²φ/∂y²) = 0

    using a finite difference relaxation scheme. The method automatically:
    - Detects spatial coordinates using metadata
    - Handles cyclic longitude boundaries for global data
    - Preserves all coordinate information and attributes
    - Works with multi-dimensional data (time series, levels, etc.)

    For missing value detection, both NaN values and xarray/numpy masked
    arrays are supported.

    Compatibility: the legacy keyword aliases ``x_dim``, ``y_dim``, ``xdim``,
    and ``ydim`` are still accepted with a ``DeprecationWarning`` and are
    scheduled for removal in Skyborn 1.0; prefer ``lon_dim`` and ``lat_dim``.

    Examples
    --------
    Basic usage with automatic coordinate detection:

    >>> import xarray as xr
    >>> import numpy as np
    >>> from skyborn.gridfill.xarray import fill
    >>>
    >>> # Load data with missing values
    >>> data = xr.open_dataarray('sst_with_gaps.nc')
    >>>
    >>> # Fill missing values
    >>> filled = fill(data, eps=1e-4)
    >>> print(f"Original shape: {data.shape}")
    >>> print(f"Filled shape: {filled.shape}")
    >>> print(f"Attributes preserved: {filled.attrs == data.attrs}")

    Advanced usage with explicit parameters:

    >>> # Create test data with gaps
    >>> lons = np.linspace(0, 360, 72, endpoint=False)
    >>> lats = np.linspace(-90, 90, 36)
    >>> time = pd.date_range('2020-01-01', periods=12, freq='M')
    >>>
    >>> # Create DataArray with metadata
    >>> data = xr.DataArray(
    ...     np.random.rand(12, 36, 72),
    ...     coords={'time': time, 'lat': lats, 'lon': lons},
    ...     dims=['time', 'lat', 'lon'],
    ...     attrs={'units': 'K', 'long_name': 'temperature'}
    ... )
    >>>
    >>> # Add some missing values
    >>> data = data.where(np.random.rand(*data.shape) > 0.1)
    >>>
    >>> # Fill with custom settings
    >>> filled = fill(
    ...     data,
    ...     eps=1e-5,
    ...     relax=0.55,
    ...     initzonal=True,
    ...     verbose=True
    ... )

    Working with specific coordinate dimensions:

    >>> # Explicitly specify coordinate dimensions
    >>> filled = fill(data, eps=1e-4, lon_dim='longitude', lat_dim='latitude')

    See Also
    --------
    skyborn.gridfill.fill : Lower-level function for numpy arrays
    """
    resolved, sources = resolve_deprecated_kwargs_with_sources(
        "fill",
        {"lon_dim": lon_dim, "lat_dim": lat_dim},
        _GRIDFILL_XR_LEGACY_ALIASES,
        legacy_kwargs,
    )
    resolved_lon_dim = resolved["lon_dim"]
    resolved_lat_dim = resolved["lat_dim"]
    lon_label = sources.get("lon_dim", "lon_dim")
    lat_label = sources.get("lat_dim", "lat_dim")

    # Validate input type
    if not isinstance(data, xr.DataArray):
        raise TypeError(f"data must be xarray.DataArray, got {type(data).__name__}")

    # Find spatial coordinates if not provided
    if resolved_lon_dim is None or resolved_lat_dim is None:
        y_name, x_name, y_dim_idx, x_dim_idx = _find_spatial_coordinates(data)
        if resolved_lon_dim is None:
            x_dim_name = x_name
        else:
            x_dim_name, x_dim_idx = _resolve_xr_dim_name(
                data, resolved_lon_dim, lon_label
            )
        if resolved_lat_dim is None:
            y_dim_name = y_name
        else:
            y_dim_name, y_dim_idx = _resolve_xr_dim_name(
                data, resolved_lat_dim, lat_label
            )
    else:
        x_dim_name, x_dim_idx = _resolve_xr_dim_name(data, resolved_lon_dim, lon_label)
        y_dim_name, y_dim_idx = _resolve_xr_dim_name(data, resolved_lat_dim, lat_label)

    # Detect cyclic boundary if not specified
    if cyclic is None:
        x_coord = data.coords[x_dim_name]
        cyclic = _detect_cyclic_longitude(x_coord)

        if verbose:
            print(f"Auto-detected cyclic={cyclic} for coordinate '{x_dim_name}'")

    from skyborn._dask import (
        ensure_contiguous_array,
        is_dask_backed,
        validate_single_chunk_core_dims,
    )

    core_fill = getattr(gridfill, "fill", _gridfill_core.fill)
    active_fill = (
        core_fill if core_fill is not _DEFAULT_CORE_FILL else _gridfill_core.fill
    )

    if is_dask_backed(data):
        validate_single_chunk_core_dims(data, [y_dim_name, x_dim_name], func_name="fill")
        out_dtype = (
            data.dtype if np.issubdtype(data.dtype, np.floating) else np.float64
        )

        def _fill_block(arr: np.ndarray) -> np.ndarray:
            arr_c = ensure_contiguous_array(arr)
            mask = np.isnan(arr_c)
            if not np.any(mask):
                return arr_c.astype(out_dtype, copy=True)
            block_xdim = arr_c.ndim - 1
            block_ydim = arr_c.ndim - 2
            if active_fill is _DEFAULT_CORE_FILL:
                filled_vals, _ = _gridfill_core._fill_with_mask_corder(
                    arr_c,
                    mask,
                    xdim=block_xdim,
                    ydim=block_ydim,
                    eps=eps,
                    relax=relax,
                    itermax=itermax,
                    initzonal=initzonal,
                    initzonal_linear=initzonal_linear,
                    cyclic=cyclic,
                    initial_value=initial_value,
                    verbose=verbose,
                )
            else:
                masked_data = ma.array(arr_c, mask=mask)
                filled_vals, _ = active_fill(
                    masked_data,
                    lon_dim=block_xdim,
                    lat_dim=block_ydim,
                    eps=eps,
                    relax=relax,
                    itermax=itermax,
                    initzonal=initzonal,
                    initzonal_linear=initzonal_linear,
                    cyclic=cyclic,
                    initial_value=initial_value,
                    verbose=verbose,
                )
            return np.asarray(filled_vals, dtype=out_dtype)

        filled_data = xr.apply_ufunc(
            _fill_block,
            data,
            input_core_dims=[[y_dim_name, x_dim_name]],
            output_core_dims=[[y_dim_name, x_dim_name]],
            dask="parallelized",
            output_dtypes=[out_dtype],
            keep_attrs=False,
        )
        if filled_data.dims != data.dims:
            filled_data = filled_data.transpose(*data.dims)
        filled_data.name = data.name
        if keep_attrs:
            filled_data.attrs.update(data.attrs)
            if "history" not in filled_data.attrs:
                filled_data.attrs["history"] = ""
            filled_data.attrs[
                "history"
            ] += f"; Filled missing values using gridfill (eps={eps})"
        return cast(DataArray, filled_data)

    # Convert to masked array for gridfill processing
    data_values = data.values

    # Handle different types of missing values
    if hasattr(data_values, "mask"):
        # Already a masked array
        filled_values, converged = active_fill(
            cast(ma.MaskedArray, data_values),
            x_dim_idx,
            y_dim_idx,
            eps,
            relax=relax,
            itermax=itermax,
            initzonal=initzonal,
            initzonal_linear=initzonal_linear,
            cyclic=cyclic,
            initial_value=initial_value,
            verbose=verbose,
        )
    else:
        # Create mask from NaN values
        mask = np.isnan(data_values)
        if not np.any(mask):
            # No missing values to fill
            warnings.warn("No missing values found in input data")
            return data if not keep_attrs else data.copy()
        if active_fill is _DEFAULT_CORE_FILL:
            filled_values, converged = _gridfill_core._fill_with_mask_corder(
                data_values,
                mask,
                xdim=x_dim_idx,
                ydim=y_dim_idx,
                eps=eps,
                relax=relax,
                itermax=itermax,
                initzonal=initzonal,
                initzonal_linear=initzonal_linear,
                cyclic=cyclic,
                initial_value=initial_value,
                verbose=verbose,
            )
        else:
            masked_data = ma.array(data_values, mask=mask)
            filled_values, converged = active_fill(
                masked_data,
                x_dim_idx,
                y_dim_idx,
                eps,
                relax=relax,
                itermax=itermax,
                initzonal=initzonal,
                initzonal_linear=initzonal_linear,
                cyclic=cyclic,
                initial_value=initial_value,
                verbose=verbose,
            )

    # Check convergence and issue warnings
    not_converged = np.logical_not(converged)
    if np.any(not_converged):
        warnings.warn(
            f"gridfill did not converge on {not_converged.sum()} out of "
            f"{not_converged.size} slices. Consider increasing itermax or "
            f"relaxing eps tolerance."
        )

    # Create output DataArray preserving coordinates
    filled_data = xr.DataArray(
        filled_values,
        coords=data.coords,
        dims=data.dims,
        name=data.name,
    )

    # Preserve attributes if requested
    if keep_attrs:
        filled_data.attrs.update(data.attrs)
        # Add processing history
        if "history" not in filled_data.attrs:
            filled_data.attrs["history"] = ""
        filled_data.attrs[
            "history"
        ] += f"; Filled missing values using gridfill (eps={eps})"

    return filled_data


def fill_multiple(
    datasets: list[DataArray],
    eps: float,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    **kwargs: Any,
) -> list[DataArray]:
    """
    Fill missing values in multiple DataArrays with consistent parameters.

    This convenience function applies the same gridfill parameters to multiple
    DataArrays, ensuring consistent processing across related datasets.

    Parameters
    ----------
    datasets : list of xarray.DataArray
        List of DataArrays to process
    eps : float
        Convergence tolerance for all datasets
    lon_dim : int or str, optional
        Longitude (x-coordinate) dimension name or axis index (applied to all)
    lat_dim : int or str, optional
        Latitude (y-coordinate) dimension name or axis index (applied to all)
    **kwargs
        Additional parameters passed to fill()

    Returns
    -------
    list of xarray.DataArray
        List of filled DataArrays in same order as input

    Examples
    --------
    >>> from skyborn.gridfill.xarray import fill_multiple
    >>>
    >>> # Fill multiple related variables
    >>> temp_filled, humid_filled = fill_multiple(
    ...     [temperature_data, humidity_data],
    ...     eps=1e-4,
    ...     verbose=True
    ... )
    """
    resolved = resolve_deprecated_kwargs(
        "fill_multiple",
        {"lon_dim": lon_dim, "lat_dim": lat_dim},
        _GRIDFILL_XR_LEGACY_ALIASES,
        kwargs,
        allow_extra=True,
    )
    return [
        fill(
            data,
            eps=eps,
            lon_dim=resolved["lon_dim"],
            lat_dim=resolved["lat_dim"],
            **kwargs,
        )
        for data in datasets
    ]


def validate_grid_coverage(
    data: DataArray,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    min_coverage: float = 0.1,
    **legacy_kwargs: Any,
) -> dict[str, Any]:
    """
    Validate grid data coverage and suitability for gridfill.

    This function analyzes the input data to determine if it's suitable
    for gap filling and provides diagnostic information.

    Parameters
    ----------
    data : xarray.DataArray
        Input data to analyze
    lon_dim : int or str, optional
        Longitude (x-coordinate) dimension name or axis index
    lat_dim : int or str, optional
        Latitude (y-coordinate) dimension name or axis index
    min_coverage : float, default 0.1
        Minimum fraction of valid data required (0.0 to 1.0)

    Returns
    -------
    dict
        Dictionary containing validation results:
        - 'valid': bool, whether data is suitable for filling
        - 'coverage': float, fraction of valid data points
        - 'total_points': int, total number of grid points
        - 'missing_points': int, number of missing points
        - 'messages': list, diagnostic messages

    Examples
    --------
    >>> from skyborn.gridfill.xarray import validate_grid_coverage
    >>>
    >>> # Check data quality before filling
    >>> validation = validate_grid_coverage(data, min_coverage=0.2)
    >>> if validation['valid']:
    ...     filled = fill(data, eps=1e-4)
    ... else:
    ...     print("Data quality issues:", validation['messages'])
    """
    resolved, sources = resolve_deprecated_kwargs_with_sources(
        "validate_grid_coverage",
        {"lon_dim": lon_dim, "lat_dim": lat_dim},
        _GRIDFILL_XR_LEGACY_ALIASES,
        legacy_kwargs,
    )
    resolved_lon = resolved["lon_dim"]
    resolved_lat = resolved["lat_dim"]

    # Find spatial coordinates if not provided
    if resolved_lon is None or resolved_lat is None:
        y_name, x_name, _, _ = _find_spatial_coordinates(data)
        x_dim = (
            x_name
            if resolved_lon is None
            else _resolve_xr_dim_name(
                data, resolved_lon, sources.get("lon_dim", "lon_dim")
            )[0]
        )
        y_dim = (
            y_name
            if resolved_lat is None
            else _resolve_xr_dim_name(
                data, resolved_lat, sources.get("lat_dim", "lat_dim")
            )[0]
        )
    else:
        x_dim = _resolve_xr_dim_name(
            data, resolved_lon, sources.get("lon_dim", "lon_dim")
        )[0]
        y_dim = _resolve_xr_dim_name(
            data, resolved_lat, sources.get("lat_dim", "lat_dim")
        )[0]

    messages = []

    # Calculate coverage statistics without eagerly loading Dask arrays
    from skyborn._dask import is_dask_backed

    other_dims = [dim for dim in data.dims if dim not in [x_dim, y_dim]]

    if is_dask_backed(data):
        import dask

        total_points = int(data.size)
        missing_mask_da = data.isnull()
        missing_count_da = missing_mask_da.sum()
        if data.ndim > 2 and other_dims:
            slice_dims = [dim for dim in data.dims if dim != other_dims[0]]
            min_slice_cov_da = (1.0 - missing_mask_da.mean(dim=slice_dims)).min()
            missing_val, min_slice_val = dask.compute(
                missing_count_da, min_slice_cov_da
            )
            missing_points = int(missing_val)
            min_slice_coverage: float | None = float(min_slice_val)
        else:
            missing_points = int(missing_count_da.compute())
            min_slice_coverage = None
    elif isinstance(data, xr.DataArray) and not hasattr(data.data, "mask"):
        total_points = int(data.size)
        missing_mask_da = data.isnull()
        missing_points = int(missing_mask_da.sum())
        if data.ndim > 2 and other_dims:
            slice_dims = [dim for dim in data.dims if dim != other_dims[0]]
            min_slice_coverage = float(
                (1.0 - missing_mask_da.mean(dim=slice_dims)).min()
            )
        else:
            min_slice_coverage = None
    else:
        data_values = data.values
        if hasattr(data_values, "mask"):
            missing_mask = np.asarray(ma.getmaskarray(data_values), dtype=bool)
        else:
            missing_mask = np.isnan(data_values)
        total_points = int(missing_mask.size)
        missing_points = int(np.sum(missing_mask))
        min_slice_coverage = None
        if data.ndim > 2 and other_dims:
            mask_da = xr.DataArray(missing_mask, dims=data.dims)
            slice_dims = [dim for dim in data.dims if dim != other_dims[0]]
            min_slice_coverage = float((1.0 - mask_da.mean(dim=slice_dims)).min())

    valid_points = total_points - missing_points
    coverage = valid_points / total_points if total_points > 0 else 0.0

    # Validate coverage
    valid = True
    if coverage < min_coverage:
        valid = False
        messages.append(
            f"Insufficient data coverage: {coverage:.1%} < {min_coverage:.1%}"
        )

    # Check for completely empty slices
    if min_slice_coverage is not None and min_slice_coverage < min_coverage:
        messages.append(
            f"Some slices have insufficient coverage (min: {min_slice_coverage:.1%})"
        )

    # Check coordinate regularity
    x_coord = data.coords[x_dim]
    y_coord = data.coords[y_dim]

    # Check for regular spacing
    if len(x_coord) > 1:
        x_diffs = np.diff(x_coord.values)
        if not np.allclose(x_diffs, x_diffs[0], rtol=1e-3):
            messages.append("X-coordinate spacing is not regular")

    if len(y_coord) > 1:
        y_diffs = np.diff(y_coord.values)
        if not np.allclose(y_diffs, y_diffs[0], rtol=1e-3):
            messages.append("Y-coordinate spacing is not regular")

    return {
        "valid": valid,
        "coverage": coverage,
        "total_points": total_points,
        "missing_points": missing_points,
        "messages": messages,
    }


def _resolve_spherical_dims(
    data: DataArray,
    lon_dim: int | str | None,
    lat_dim: int | str | None,
    *,
    lon_label: str = "lon_dim",
    lat_label: str = "lat_dim",
) -> tuple[str, str, tuple[str, ...]]:
    """Resolve latitude/longitude dimension names and C-order target dims."""
    detected_y: str | None = None
    detected_x: str | None = None
    if lon_dim is None or lat_dim is None:
        detected_y, detected_x, _, _ = _find_spatial_coordinates(data)

    x_name = (
        cast(str, detected_x)
        if lon_dim is None
        else _resolve_xr_dim_name(data, lon_dim, lon_label)[0]
    )
    y_name = (
        cast(str, detected_y)
        if lat_dim is None
        else _resolve_xr_dim_name(data, lat_dim, lat_label)[0]
    )
    if x_name == y_name:
        raise ValueError(f"{lon_label} and {lat_label} must be distinct, got '{x_name}'")

    other_dims = tuple(str(dim) for dim in data.dims if dim not in (y_name, x_name))
    target_dims = other_dims + (y_name, x_name)
    return y_name, x_name, target_dims


def _prepare_spherical_mask(
    mask: DataArray | np.ndarray | None,
    orig_dims: tuple[str, ...],
    target_dims: tuple[str, ...],
    y_dim: str,
    x_dim: str,
) -> np.ndarray | None:
    """Align optional mask DataArray or ndarray with C-order target_dims."""
    if mask is None:
        return None
    if isinstance(mask, xr.DataArray):
        if set(mask.dims) == {y_dim, x_dim}:
            return np.asarray(mask.transpose(y_dim, x_dim).values, dtype=bool)
        if set(mask.dims) == set(target_dims):
            return np.asarray(mask.transpose(*target_dims).values, dtype=bool)
        raise ValueError(
            f"mask dimensions {list(mask.dims)} do not match spatial dimensions "
            f"[{y_dim!r}, {x_dim!r}] or data dimensions {list(target_dims)}"
        )

    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim == len(orig_dims) and orig_dims != target_dims:
        perm = [orig_dims.index(dim) for dim in target_dims]
        mask_arr = np.transpose(mask_arr, perm)
    return mask_arr


def _extract_values_and_mask(
    data_t: DataArray,
    mask_arr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract plain ndarray values and combine any MaskedArray mask."""
    raw = data_t.values
    if hasattr(raw, "mask"):
        ma_mask = np.asarray(ma.getmaskarray(raw), dtype=bool)
        values = np.asarray(raw.data)
        combined = ma_mask if mask_arr is None else (ma_mask | mask_arr)
        return values, combined
    return np.asarray(raw), mask_arr


def _prepare_spherical_mask_xarray(
    mask: DataArray | np.ndarray | None,
    orig_dims: tuple[str, ...],
    target_dims: tuple[str, ...],
    y_dim: str,
    x_dim: str,
    template_t: DataArray,
    *,
    func_name: str,
) -> DataArray | None:
    """Align optional mask as an xarray DataArray for lazy Dask dispatch."""
    from skyborn._dask import validate_single_chunk_core_dims

    if mask is None:
        return None
    if isinstance(mask, xr.DataArray):
        if set(mask.dims) == {y_dim, x_dim}:
            validate_single_chunk_core_dims(mask, [y_dim, x_dim], func_name=func_name)
            aligned_2d: DataArray = mask.transpose(y_dim, x_dim).astype(bool)
            return aligned_2d
        if set(mask.dims) == set(target_dims):
            validate_single_chunk_core_dims(mask, [y_dim, x_dim], func_name=func_name)
            aligned_nd: DataArray = mask.transpose(*target_dims).astype(bool)
            return aligned_nd
        raise ValueError(
            f"mask dimensions {list(mask.dims)} do not match spatial dimensions "
            f"[{y_dim!r}, {x_dim!r}] or data dimensions {list(target_dims)}"
        )

    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim == 2:
        coords_2d = {
            d: template_t.coords[d] for d in (y_dim, x_dim) if d in template_t.coords
        }
        return xr.DataArray(mask_arr, dims=(y_dim, x_dim), coords=coords_2d)
    if mask_arr.ndim == len(orig_dims):
        if orig_dims != target_dims:
            perm = [orig_dims.index(dim) for dim in target_dims]
            mask_arr = np.transpose(mask_arr, perm)
        return xr.DataArray(mask_arr, dims=target_dims, coords=template_t.coords)
    raise ValueError(
        f"mask with shape {mask_arr.shape} does not match spatial dimensions "
        f"[{y_dim!r}, {x_dim!r}] or data dimensions {list(target_dims)}"
    )


def _resolve_spherical_output_dtype(data: DataArray, precision: str) -> Any:
    """Infer output floating dtype for spherical gridfill."""
    if precision == "float32":
        return np.float32
    if precision == "float64":
        return np.float64
    if np.issubdtype(data.dtype, np.floating):
        return data.dtype
    return np.float64


def _wrap_filled_dataarray(
    filled_values: np.ndarray,
    template_t: DataArray,
    orig_dims: tuple[str, ...],
    keep_attrs: bool,
) -> DataArray:
    """Wrap filled ndarray back into an xarray DataArray with original layout."""
    result = xr.DataArray(
        filled_values,
        coords=template_t.coords,
        dims=template_t.dims,
        name=template_t.name,
        attrs=dict(template_t.attrs) if keep_attrs else {},
    )
    if template_t.dims != orig_dims:
        result = result.transpose(*orig_dims)
    return result


def gridfill(
    data: DataArray,
    *,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    mask: DataArray | np.ndarray | None = None,
    gridtype: str = "regular",
    lat: np.ndarray | None = None,
    rsphere: float = 6371200.0,
    method: str = "auto",
    init: str = "zonal_mean",
    initial_value: float = 0.0,
    tol: str | float = "auto",
    max_iter: str | int = "auto",
    relax: float | None = None,
    length_scale: float | None = None,
    blend_alpha: float = 0.5,
    blend_length: float = 0.05,
    ntrunc: int | None = None,
    spectral_reg: float = 1e-6,
    lat_order: str = "auto",
    precision: str = "auto",
    return_info: bool = False,
    plan: GridFillPlan | None = None,
    keep_attrs: bool = True,
    **legacy_kwargs: Any,
) -> DataArray | tuple[DataArray, GridFillInfo]:
    """
    Fill missing values in a global scalar xarray DataArray on the sphere.

    Detects latitude and longitude coordinates automatically, preserves
    coordinates, dimension order, name, and attributes, and delegates to
    :func:`skybornspharm.gridfill` (backed by the Rust ``skybornbackend``
    and ``skybornspharm`` kernels).

    Parameters
    ----------
    data : xarray.DataArray
        Input scalar DataArray containing missing values (NaN, masked values,
        or positions specified by ``mask``). Supports 2D ``(lat, lon)`` and
        higher-dimensional arrays such as ``(time, lat, lon)`` or
        ``(time, level, lat, lon)`` in any dimension order.
    lon_dim : int or str, optional
        Longitude dimension name or axis index. Auto-detected from metadata if omitted.
    lat_dim : int or str, optional
        Latitude dimension name or axis index. Auto-detected from metadata if omitted.
    mask : xarray.DataArray or numpy.ndarray, optional
        Explicit boolean mask where ``True`` marks missing grid points.
    gridtype : str, default "regular"
        Grid geometry: ``"regular"`` or ``"gaussian"``.
    lat : numpy.ndarray, optional
        1D latitude coordinates in degrees. Auto-extracted from
        ``data.coords[y_dim]`` when omitted.
    rsphere : float, default 6371200.0
        Sphere radius in meters.
    method : str, default "auto"
        Solver method (``"auto"``, ``"harmonic"``, ``"biharmonic"``,
        ``"blend"``, ``"screened"``, ``"spectral"``, or ``"poisson"``).
    init : str, default "zonal_mean"
        Initialization mode (``"zonal_mean"``, ``"global_mean"``,
        ``"zonal_linear"``, ``"zero"``, ``"value"``, or ``"constant"``).
    initial_value : float, default 0.0
        Fill value used when ``init`` is ``"value"`` or ``"constant"``.
    tol : str or float, default "auto"
        Convergence tolerance or ``"auto"``.
    max_iter : str or int, default "auto"
        Maximum iteration count or ``"auto"``.
    relax : float, optional
        Explicit relaxation parameter override.
    length_scale : float, optional
        Screening length scale in meters for ``method="screened"``.
    blend_alpha : float, default 0.5
        Blending weight for ``method="blend"``.
    blend_length : float, default 0.05
        Blending length scale for ``method="blend"``.
    ntrunc : int, optional
        Spectral truncation wavenumber for ``method="spectral"``.
    spectral_reg : float, default 1e-6
        Spectral regularization parameter for ``method="spectral"``.
    lat_order : str, default "auto"
        Latitude ordering (``"auto"``, ``"north_to_south"``, or
        ``"south_to_north"``).
    precision : str, default "auto"
        Floating-point precision mode (``"auto"``, ``"float32"``, or
        ``"float64"``).
    return_info : bool, default False
        If ``True``, also return :class:`skyborn.gridfill.GridFillInfo`.
    plan : GridFillPlan, optional
        Reusable precomputed :class:`skyborn.gridfill.GridFillPlan`.
    keep_attrs : bool, default True
        Preserve input DataArray attributes in the returned DataArray.

    Returns
    -------
    xarray.DataArray or tuple[xarray.DataArray, GridFillInfo]
        Filled DataArray (and ``GridFillInfo`` when ``return_info=True``).
    """
    resolved, sources = resolve_deprecated_kwargs_with_sources(
        "gridfill",
        {"lon_dim": lon_dim, "lat_dim": lat_dim},
        _GRIDFILL_XR_LEGACY_ALIASES,
        legacy_kwargs,
    )
    if not isinstance(data, xr.DataArray):
        raise TypeError(f"data must be xarray.DataArray, got {type(data).__name__}")

    orig_dims = tuple(str(d) for d in data.dims)
    y_name, x_name, target_dims = _resolve_spherical_dims(
        data,
        resolved["lon_dim"],
        resolved["lat_dim"],
        lon_label=sources.get("lon_dim", "lon_dim"),
        lat_label=sources.get("lat_dim", "lat_dim"),
    )
    data_t = data.transpose(*target_dims) if orig_dims != target_dims else data

    lat_values = lat
    if lat_values is None and y_name in data.coords:
        lat_values = np.asarray(data.coords[y_name].values, dtype=np.float64)

    from skyborn._dask import (
        any_dask_backed,
        ensure_contiguous_array,
        validate_single_chunk_core_dims,
    )

    if any_dask_backed(data, mask):
        if return_info:
            raise ValueError(
                "gridfill(..., return_info=True) does not support lazy Dask inputs; "
                "call `.compute()` on the input DataArray first."
            )
        validate_single_chunk_core_dims(data_t, [y_name, x_name], func_name="gridfill")
        mask_da = _prepare_spherical_mask_xarray(
            mask,
            orig_dims,
            target_dims,
            y_name,
            x_name,
            data_t,
            func_name="gridfill",
        )
        out_dtype = _resolve_spherical_output_dtype(data_t, precision)

        def _gridfill_block(
            vals_block: np.ndarray, mask_block: np.ndarray | None = None
        ) -> np.ndarray:
            vals_c = ensure_contiguous_array(vals_block)
            mask_c = (
                None
                if mask_block is None
                else ensure_contiguous_array(mask_block, dtype=bool)
            )
            filled_block = _spharm_gridfill(
                vals_c,
                mask=mask_c,
                gridtype=gridtype,
                lat=lat_values,
                rsphere=rsphere,
                method=method,
                init=init,
                initial_value=initial_value,
                tol=tol,
                max_iter=max_iter,
                relax=relax,
                length_scale=length_scale,
                blend_alpha=blend_alpha,
                blend_length=blend_length,
                ntrunc=ntrunc,
                spectral_reg=spectral_reg,
                layout="c",
                lat_order=lat_order,
                precision=precision,
                return_info=False,
                plan=plan,
            )
            return np.asarray(filled_block, dtype=out_dtype)

        if mask_da is None:
            filled_da = xr.apply_ufunc(
                _gridfill_block,
                data_t,
                input_core_dims=[[y_name, x_name]],
                output_core_dims=[[y_name, x_name]],
                dask="parallelized",
                output_dtypes=[out_dtype],
                keep_attrs=False,
            )
        else:
            filled_da = xr.apply_ufunc(
                _gridfill_block,
                data_t,
                mask_da,
                input_core_dims=[[y_name, x_name], [y_name, x_name]],
                output_core_dims=[[y_name, x_name]],
                dask="parallelized",
                output_dtypes=[out_dtype],
                keep_attrs=False,
            )
        if tuple(filled_da.dims) != orig_dims:
            filled_da = filled_da.transpose(*orig_dims)
        filled_da.name = data.name
        if keep_attrs:
            filled_da = filled_da.assign_attrs(dict(data.attrs))
        return cast(DataArray, filled_da)

    mask_arr = _prepare_spherical_mask(mask, orig_dims, target_dims, y_name, x_name)
    values, effective_mask = _extract_values_and_mask(data_t, mask_arr)

    if return_info:
        filled_values, info = _spharm_gridfill(
            values,
            mask=effective_mask,
            gridtype=gridtype,
            lat=lat_values,
            rsphere=rsphere,
            method=cast(Any, method),
            init=cast(Any, init),
            initial_value=initial_value,
            tol=tol,
            max_iter=max_iter,
            relax=relax,
            length_scale=length_scale,
            blend_alpha=blend_alpha,
            blend_length=blend_length,
            ntrunc=ntrunc,
            spectral_reg=spectral_reg,
            layout="c",
            lat_order=cast(Any, lat_order),
            precision=cast(Any, precision),
            return_info=True,
            plan=plan,
        )
        return (
            _wrap_filled_dataarray(filled_values, data_t, orig_dims, keep_attrs),
            info,
        )
    filled_values = _spharm_gridfill(
        values,
        mask=effective_mask,
        gridtype=gridtype,
        lat=lat_values,
        rsphere=rsphere,
        method=cast(Any, method),
        init=cast(Any, init),
        initial_value=initial_value,
        tol=tol,
        max_iter=max_iter,
        relax=relax,
        length_scale=length_scale,
        blend_alpha=blend_alpha,
        blend_length=blend_length,
        ntrunc=ntrunc,
        spectral_reg=spectral_reg,
        layout="c",
        lat_order=cast(Any, lat_order),
        precision=cast(Any, precision),
        return_info=False,
        plan=plan,
    )
    return _wrap_filled_dataarray(filled_values, data_t, orig_dims, keep_attrs)


def gridfill_vector(
    u: DataArray,
    v: DataArray,
    *,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    mask: DataArray | np.ndarray | None = None,
    mask_u: DataArray | np.ndarray | None = None,
    mask_v: DataArray | np.ndarray | None = None,
    gridtype: str = "regular",
    lat: np.ndarray | None = None,
    rsphere: float = 6371200.0,
    method: str = "auto",
    vector_mode: str = "auto",
    init: str = "zonal_mean",
    initial_value: float = 0.0,
    tol: str | float = "auto",
    max_iter: str | int = "auto",
    relax: float | None = None,
    length_scale: float | None = None,
    blend_alpha: float = 0.5,
    blend_length: float = 0.05,
    ntrunc: int | None = None,
    spectral_reg: float = 1e-6,
    lat_order: str = "auto",
    precision: str = "auto",
    return_info: bool = False,
    plan: GridFillPlan | None = None,
    keep_attrs: bool = True,
    **legacy_kwargs: Any,
) -> tuple[DataArray, DataArray] | tuple[DataArray, DataArray, GridFillInfo]:
    """
    Fill missing values in paired vector wind DataArrays ``(u, v)`` on the sphere.

    Detects latitude and longitude coordinates automatically, preserves
    coordinates, dimension order, names, and attributes for both components,
    and delegates to :func:`skybornspharm.gridfill_vector`.

    Parameters
    ----------
    u, v : xarray.DataArray
        Zonal and meridional wind component DataArrays with matching dimensions
        and shapes.
    lon_dim : int or str, optional
        Longitude dimension name or axis index. Auto-detected from ``u`` if omitted.
    lat_dim : int or str, optional
        Latitude dimension name or axis index. Auto-detected from ``u`` if omitted.
    mask, mask_u, mask_v : xarray.DataArray or numpy.ndarray, optional
        Shared or per-component boolean masks where ``True`` marks missing
        points.
    gridtype : str, default "regular"
        Grid geometry: ``"regular"`` or ``"gaussian"``.
    lat : numpy.ndarray, optional
        1D latitude coordinates in degrees. Auto-extracted from
        ``u.coords[y_dim]`` when omitted.
    rsphere : float, default 6371200.0
        Sphere radius in meters.
    method : str, default "auto"
        Solver method (``"auto"``, ``"harmonic"``, ``"biharmonic"``,
        ``"blend"``, ``"screened"``, ``"spectral"``, or ``"poisson"``).
    vector_mode : str, default "auto"
        Vector handling mode (``"auto"``, ``"cartesian"``, ``"spectral"``,
        or ``"component"``).
    init : str, default "zonal_mean"
        Initialization mode.
    initial_value : float, default 0.0
        Fill value used when ``init`` is ``"value"`` or ``"constant"``.
    tol : str or float, default "auto"
        Convergence tolerance or ``"auto"``.
    max_iter : str or int, default "auto"
        Maximum iteration count or ``"auto"``.
    relax : float, optional
        Explicit relaxation parameter override.
    length_scale : float, optional
        Screening length scale in meters for ``method="screened"``.
    blend_alpha : float, default 0.5
        Blending weight for ``method="blend"``.
    blend_length : float, default 0.05
        Blending length scale for ``method="blend"``.
    ntrunc : int, optional
        Spectral truncation wavenumber for ``method="spectral"``.
    spectral_reg : float, default 1e-6
        Spectral regularization parameter for ``method="spectral"``.
    lat_order : str, default "auto"
        Latitude ordering.
    precision : str, default "auto"
        Floating-point precision mode.
    return_info : bool, default False
        If ``True``, also return :class:`skyborn.gridfill.GridFillInfo`.
    plan : GridFillPlan, optional
        Reusable precomputed :class:`skyborn.gridfill.GridFillPlan`.
    keep_attrs : bool, default True
        Preserve input DataArray attributes for both ``u`` and ``v``.

    Returns
    -------
    tuple[xarray.DataArray, xarray.DataArray] or tuple[xarray.DataArray, xarray.DataArray, GridFillInfo]
        Filled ``(u, v)`` DataArrays (and ``GridFillInfo`` when ``return_info=True``).
    """
    resolved, sources = resolve_deprecated_kwargs_with_sources(
        "gridfill_vector",
        {"lon_dim": lon_dim, "lat_dim": lat_dim},
        _GRIDFILL_XR_LEGACY_ALIASES,
        legacy_kwargs,
    )
    if not isinstance(u, xr.DataArray):
        raise TypeError(f"u must be xarray.DataArray, got {type(u).__name__}")
    if not isinstance(v, xr.DataArray):
        raise TypeError(f"v must be xarray.DataArray, got {type(v).__name__}")

    orig_u_dims = tuple(str(d) for d in u.dims)
    orig_v_dims = tuple(str(d) for d in v.dims)
    y_name, x_name, target_dims = _resolve_spherical_dims(
        u,
        resolved["lon_dim"],
        resolved["lat_dim"],
        lon_label=sources.get("lon_dim", "lon_dim"),
        lat_label=sources.get("lat_dim", "lat_dim"),
    )

    if set(orig_v_dims) != set(target_dims):
        raise ValueError(
            f"u and v must have the same dimensions, got {list(orig_u_dims)} and {list(orig_v_dims)}"
        )

    u_t = u.transpose(*target_dims) if orig_u_dims != target_dims else u
    v_t = v.transpose(*target_dims) if orig_v_dims != target_dims else v
    if u_t.shape != v_t.shape:
        raise ValueError(
            f"u and v must have the same shape after alignment, got {u_t.shape} and {v_t.shape}"
        )

    lat_values = lat
    if lat_values is None and y_name in u.coords:
        lat_values = np.asarray(u.coords[y_name].values, dtype=np.float64)

    from skyborn._dask import (
        any_dask_backed,
        ensure_contiguous_array,
        validate_single_chunk_core_dims,
    )

    if any_dask_backed(u, v, mask, mask_u, mask_v):
        if return_info:
            raise ValueError(
                "gridfill_vector(..., return_info=True) does not support lazy Dask "
                "inputs; call `.compute()` on the input DataArrays first."
            )
        validate_single_chunk_core_dims(
            u_t, [y_name, x_name], func_name="gridfill_vector"
        )
        validate_single_chunk_core_dims(
            v_t, [y_name, x_name], func_name="gridfill_vector"
        )
        mask_da = _prepare_spherical_mask_xarray(
            mask,
            orig_u_dims,
            target_dims,
            y_name,
            x_name,
            u_t,
            func_name="gridfill_vector",
        )
        mask_u_da = _prepare_spherical_mask_xarray(
            mask_u,
            orig_u_dims,
            target_dims,
            y_name,
            x_name,
            u_t,
            func_name="gridfill_vector",
        )
        mask_v_da = _prepare_spherical_mask_xarray(
            mask_v,
            orig_v_dims,
            target_dims,
            y_name,
            x_name,
            v_t,
            func_name="gridfill_vector",
        )
        out_dtype_u = _resolve_spherical_output_dtype(u_t, precision)
        out_dtype_v = _resolve_spherical_output_dtype(v_t, precision)

        ufunc_args: list[Any] = [u_t, v_t]
        core_dims_list: list[list[str]] = [[y_name, x_name], [y_name, x_name]]
        has_mask = mask_da is not None
        has_mask_u = mask_u_da is not None
        has_mask_v = mask_v_da is not None
        if has_mask:
            ufunc_args.append(mask_da)
            core_dims_list.append([y_name, x_name])
        if has_mask_u:
            ufunc_args.append(mask_u_da)
            core_dims_list.append([y_name, x_name])
        if has_mask_v:
            ufunc_args.append(mask_v_da)
            core_dims_list.append([y_name, x_name])

        def _gridfill_vec_block(
            u_block: np.ndarray, v_block: np.ndarray, *extra_masks: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            idx = 0
            m_shared = None
            m_u = None
            m_v = None
            if has_mask:
                m_shared = ensure_contiguous_array(extra_masks[idx], dtype=bool)
                idx += 1
            if has_mask_u:
                m_u = ensure_contiguous_array(extra_masks[idx], dtype=bool)
                idx += 1
            if has_mask_v:
                m_v = ensure_contiguous_array(extra_masks[idx], dtype=bool)
            u_out, v_out = _spharm_gridfill_vector(
                ensure_contiguous_array(u_block),
                ensure_contiguous_array(v_block),
                mask=m_shared,
                mask_u=m_u,
                mask_v=m_v,
                gridtype=gridtype,
                lat=lat_values,
                rsphere=rsphere,
                method=method,
                vector_mode=vector_mode,
                init=init,
                initial_value=initial_value,
                tol=tol,
                max_iter=max_iter,
                relax=relax,
                length_scale=length_scale,
                blend_alpha=blend_alpha,
                blend_length=blend_length,
                ntrunc=ntrunc,
                spectral_reg=spectral_reg,
                layout="c",
                lat_order=lat_order,
                precision=precision,
                return_info=False,
                plan=plan,
            )
            return (
                np.asarray(u_out, dtype=out_dtype_u),
                np.asarray(v_out, dtype=out_dtype_v),
            )

        u_filled_da, v_filled_da = xr.apply_ufunc(
            _gridfill_vec_block,
            *ufunc_args,
            input_core_dims=core_dims_list,
            output_core_dims=[[y_name, x_name], [y_name, x_name]],
            dask="parallelized",
            output_dtypes=[out_dtype_u, out_dtype_v],
            keep_attrs=False,
        )
        if tuple(u_filled_da.dims) != orig_u_dims:
            u_filled_da = u_filled_da.transpose(*orig_u_dims)
        if tuple(v_filled_da.dims) != orig_v_dims:
            v_filled_da = v_filled_da.transpose(*orig_v_dims)
        u_filled_da.name = u.name
        v_filled_da.name = v.name
        if keep_attrs:
            u_filled_da = u_filled_da.assign_attrs(dict(u.attrs))
            v_filled_da = v_filled_da.assign_attrs(dict(v.attrs))
        return u_filled_da, v_filled_da

    mask_arr = _prepare_spherical_mask(mask, orig_u_dims, target_dims, y_name, x_name)
    mask_u_arr = _prepare_spherical_mask(
        mask_u, orig_u_dims, target_dims, y_name, x_name
    )
    mask_v_arr = _prepare_spherical_mask(
        mask_v, orig_v_dims, target_dims, y_name, x_name
    )

    u_vals, eff_mask_u = _extract_values_and_mask(u_t, mask_u_arr)
    v_vals, eff_mask_v = _extract_values_and_mask(v_t, mask_v_arr)

    if return_info:
        u_filled, v_filled, info = _spharm_gridfill_vector(
            u_vals,
            v_vals,
            mask=mask_arr,
            mask_u=eff_mask_u,
            mask_v=eff_mask_v,
            gridtype=gridtype,
            lat=lat_values,
            rsphere=rsphere,
            method=cast(Any, method),
            vector_mode=cast(Any, vector_mode),
            init=cast(Any, init),
            initial_value=initial_value,
            tol=tol,
            max_iter=max_iter,
            relax=relax,
            length_scale=length_scale,
            blend_alpha=blend_alpha,
            blend_length=blend_length,
            ntrunc=ntrunc,
            spectral_reg=spectral_reg,
            layout="c",
            lat_order=cast(Any, lat_order),
            precision=cast(Any, precision),
            return_info=True,
            plan=plan,
        )
        return (
            _wrap_filled_dataarray(u_filled, u_t, orig_u_dims, keep_attrs),
            _wrap_filled_dataarray(v_filled, v_t, orig_v_dims, keep_attrs),
            info,
        )
    u_filled, v_filled = _spharm_gridfill_vector(
        u_vals,
        v_vals,
        mask=mask_arr,
        mask_u=eff_mask_u,
        mask_v=eff_mask_v,
        gridtype=gridtype,
        lat=lat_values,
        rsphere=rsphere,
        method=cast(Any, method),
        vector_mode=cast(Any, vector_mode),
        init=cast(Any, init),
        initial_value=initial_value,
        tol=tol,
        max_iter=max_iter,
        relax=relax,
        length_scale=length_scale,
        blend_alpha=blend_alpha,
        blend_length=blend_length,
        ntrunc=ntrunc,
        spectral_reg=spectral_reg,
        layout="c",
        lat_order=cast(Any, lat_order),
        precision=cast(Any, precision),
        return_info=False,
        plan=plan,
    )
    return (
        _wrap_filled_dataarray(u_filled, u_t, orig_u_dims, keep_attrs),
        _wrap_filled_dataarray(v_filled, v_t, orig_v_dims, keep_attrs),
    )


# Preserve compatibility for callers/tests monkeypatching ``xarray.gridfill.fill``.
setattr(gridfill, "fill", _gridfill_core.fill)
