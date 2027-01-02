"""
Geostrophic wind calculation for xarray DataArrays.

This module provides functions to calculate geostrophic wind components from
geopotential height fields using xarray DataArrays. It automatically detects
spatial coordinates and preserves coordinate information and metadata throughout
the computation process.

Main Functions:
    geostrophic_wind : Calculate geostrophic wind components for xarray DataArray
    GeostrophicWind : Class-based interface for xarray DataArrays

Examples:
    >>> import xarray as xr
    >>> import numpy as np
    >>> from skyborn.calc.geostrophic.xarray import geostrophic_wind
    >>>
    >>> # Load geopotential height data
    >>> z = xr.open_dataarray('geopotential_500hPa.nc')
    >>> result = geostrophic_wind(z)  # Auto-detects coordinates
    >>> print(result.ug.attrs)  # Original attributes preserved
"""

from __future__ import annotations

from typing import Any

__all__ = ["geostrophic_wind", "GeostrophicWind"]

import numpy as np
import xarray as xr

from skyborn._units import attach_pint_units, is_pint_backed, normalize_input

from .._xarray_coords import (
    classify_dimension_axis,
    detect_axis_indices,
    detect_spatial_coordinate_names,
)
from . import core as interface

# Type aliases
DataArray = xr.DataArray
_DEFAULT_INTERFACE_GEOSTROPHIC_WIND = interface.geostrophic_wind


def _resolve_xr_axis(
    data_array: DataArray,
    dim_value: int | str | None,
    detected: int | None,
    param_name: str,
) -> int | None:
    """Resolve an optional ``int | str | None`` dimension specifier to an axis index."""
    if dim_value is None:
        return detected
    if isinstance(dim_value, str):
        if dim_value not in data_array.dims:
            raise ValueError(
                f"{param_name} '{dim_value}' not found in data dimensions: "
                f"{list(data_array.dims)}"
            )
        return int(data_array.get_axis_num(dim_value))
    if isinstance(dim_value, (int, np.integer)) and not isinstance(dim_value, bool):
        idx = int(dim_value)
        if idx < -data_array.ndim or idx >= data_array.ndim:
            raise ValueError(
                f"{param_name}={idx} is out of bounds for {data_array.ndim}D DataArray."
            )
        return idx % data_array.ndim
    raise TypeError(
        f"{param_name} must be an int, str, or None, got {type(dim_value).__name__}"
    )


def _detect_spatial_dimensions(
    data_array: DataArray,
) -> tuple[int | None, int | None]:
    """
    Auto-detect longitude and latitude dimension indices in xarray DataArray.

    Parameters
    ----------
    data_array : xr.DataArray
        Input data to analyze

    Returns
    -------
    xdim : int, optional
        Longitude dimension index (None if not found)
    ydim : int, optional
        Latitude dimension index (None if not found)

    Raises
    ------
    ValueError
        If both longitude and latitude dimensions cannot be identified
    """
    dims = data_array.dims
    xdim, ydim, _, _ = detect_axis_indices(data_array)

    # Both longitude and latitude are required for geostrophic wind calculation
    if xdim is None or ydim is None:
        raise ValueError(
            f"Could not auto-detect both longitude and latitude dimensions. "
            f"Found dims: {dims}. Expected longitude and latitude coordinates."
        )

    return xdim, ydim


def _extract_coordinates(
    data_array: DataArray,
    xdim: int | None = None,
    ydim: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract longitude and latitude coordinate arrays from xarray DataArray.

    Parameters
    ----------
    data_array : xr.DataArray
        Input data containing coordinate information
    xdim : int, optional
        Explicit longitude dimension index
    ydim : int, optional
        Explicit latitude dimension index

    Returns
    -------
    glon : np.ndarray
        Longitude coordinates in degrees
    glat : np.ndarray
        Latitude coordinates in degrees

    Raises
    ------
    ValueError
        If longitude or latitude coordinates are not found
    """
    coords = data_array.coords
    dims = data_array.dims
    lon_coord = dims[xdim] if (xdim is not None and dims[xdim] in coords) else None
    lat_coord = dims[ydim] if (ydim is not None and dims[ydim] in coords) else None

    if lon_coord is None or lat_coord is None:
        det_lon, det_lat = detect_spatial_coordinate_names(data_array)
        if lon_coord is None:
            lon_coord = det_lon
        if lat_coord is None:
            lat_coord = det_lat

    if lon_coord is None or lat_coord is None:
        raise ValueError(
            f"Could not find longitude and latitude coordinates. "
            f"Available coordinates: {list(coords.keys())}"
        )

    # Extract coordinate values
    glon = coords[lon_coord].values
    glat = coords[lat_coord].values

    return glon, glat


def _create_dim_order_string(
    data_array: DataArray,
    xdim: int,
    ydim: int,
    zdim: int | None = None,
    tdim: int | None = None,
) -> str:
    """
    Create dimension order string for interface functions.

    Parameters
    ----------
    data_array : xr.DataArray
        Input data array
    xdim : int
        Longitude dimension index
    ydim : int
        Latitude dimension index
    zdim : int, optional
        Vertical level dimension index
    tdim : int, optional
        Time dimension index

    Returns
    -------
    dim_order : str
        Dimension order string (e.g., 'tzyx', 'yx', etc.)
    """
    dims = list(data_array.dims)
    dim_order = [""] * len(dims)

    # Set longitude and latitude
    dim_order[xdim] = "x"
    dim_order[ydim] = "y"
    if zdim is not None and dim_order[zdim] == "":
        dim_order[zdim] = "z"
    if tdim is not None and dim_order[tdim] == "":
        dim_order[tdim] = "t"

    # Fill in other dimensions
    for i, dim_name in enumerate(dims):
        if dim_order[i] == "":  # Not yet assigned
            axis = classify_dimension_axis(data_array, dim_name)
            if axis == "z":
                dim_order[i] = "z"
            elif axis == "t":
                dim_order[i] = "t"
            else:
                # Default to 't' for unrecognized dimensions
                dim_order[i] = "t"

    return "".join(dim_order)


def geostrophic_wind(
    z: DataArray,
    missing_value: float = np.nan,
    keep_attrs: bool = True,
    *,
    lon_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    lev_dim: int | str | None = None,
    time_dim: int | str | None = None,
) -> xr.Dataset:
    """
    Calculate geostrophic wind components for xarray DataArrays.

    This function processes geopotential height data to calculate geostrophic
    wind components (ug, vg). It automatically detects coordinate dimensions
    and preserves all metadata.

    Parameters
    ----------
    z : xarray.DataArray
        Geopotential height data [gpm]. Can be 2D, 3D, or 4D.
        Must contain longitude and latitude dimensions with coordinate information.
    missing_value : float, optional
        Missing value identifier (default: np.nan)
    keep_attrs : bool, optional
        Preserve input DataArray attributes in output (default: True)
    lon_dim : int or str, optional
        Longitude dimension name or axis index. Auto-detected if None.
    lat_dim : int or str, optional
        Latitude dimension name or axis index. Auto-detected if None.
    lev_dim : int or str, optional
        Vertical level dimension name or axis index. Auto-detected if None.
    time_dim : int or str, optional
        Time dimension name or axis index. Auto-detected if None.

    Returns
    -------
    xarray.Dataset
        Dataset containing geostrophic wind components:
        - 'ug': Zonal geostrophic wind component [m/s] with spatial/temporal coordinates
        - 'vg': Meridional geostrophic wind component [m/s] with spatial/temporal coordinates

    Examples
    --------
    **2D Geopotential Height Analysis:**

    >>> import xarray as xr
    >>> import numpy as np
    >>> from skyborn.calc.geostrophic.xarray import geostrophic_wind
    >>>
    >>> # Load 500 hPa geopotential height
    >>> z = xr.open_dataarray('z500_era5.nc')  # Shape: (lat, lon)
    >>> result = geostrophic_wind(z)
    >>> print(f"Wind components: ug{result.ug.shape}, vg{result.vg.shape}")

    **3D Time Series Analysis:**

    >>> # Multi-time geopotential height data
    >>> z_3d = xr.open_dataarray('z500_timeseries.nc')  # Shape: (time, lat, lon)
    >>> result = geostrophic_wind(z_3d)
    >>> # Result preserves time dimension: (time, lat, lon)
    >>> monthly_mean = result.ug.groupby('time.month').mean()

    **4D Multi-level Analysis:**

    >>> # Multi-level, multi-time data
    >>> z_4d = xr.open_dataarray('z_multilevel.nc')  # Shape: (time, level, lat, lon)
    >>> result = geostrophic_wind(z_4d)
    >>> # Result shape: (time, level, lat, lon)
    >>> surface_winds = result.sel(level=1000)  # 1000 hPa level

    **Simplified Interface (No coordinate specification needed):**

    >>> # Automatic coordinate detection
    >>> result = geostrophic_wind(z_data)  # Longitude cyclicity auto-detected
    >>> print(f"Longitude cyclicity auto-detected: {result.attrs['longitude_cyclic']}")
    >>> print(f"Latitude ordering: {result.attrs['latitude_ordering']}")

    Notes
    -----
    - Longitude cyclicity is automatically detected from coordinate spacing
    - Latitude ordering is automatically ensured to be south-to-north as required
    - Requires compiled Fortran extensions for optimal performance
    - All coordinate information and attributes are preserved

    The function automatically:
    - Detects longitude and latitude coordinates using metadata
    - Handles missing values (NaN or masked arrays)
    - Preserves all coordinate information and attributes
    - Works with multi-dimensional data of any supported shape

    See Also
    --------
    skyborn.calc.geostrophic.core.geostrophic_wind : Lower-level function for numpy arrays
    GeostrophicWind : Class-based interface for xarray DataArrays
    """
    # Validate input type
    if not isinstance(z, xr.DataArray):
        raise TypeError(f"z must be xarray.DataArray, got {type(z).__name__}")

    # Resolve spatial/vertical/temporal dimensions (explicit overrides or CF auto-detection)
    if lon_dim is None and lat_dim is None:
        xdim, ydim = _detect_spatial_dimensions(z)
        if xdim is None or ydim is None:
            raise ValueError(
                f"Could not resolve both longitude and latitude dimensions. "
                f"Found dims: {z.dims}. Expected longitude and latitude coordinates."
            )
        _, _, zdim_det, tdim_det = detect_axis_indices(z)
    else:
        xdim_det, ydim_det, zdim_det, tdim_det = detect_axis_indices(z)
        xdim = _resolve_xr_axis(z, lon_dim, xdim_det, "lon_dim")
        ydim = _resolve_xr_axis(z, lat_dim, ydim_det, "lat_dim")
        if xdim is None or ydim is None:
            raise ValueError(
                f"Could not resolve both longitude and latitude dimensions. "
                f"Found dims: {z.dims}. Expected longitude and latitude coordinates."
            )
    zdim = _resolve_xr_axis(z, lev_dim, zdim_det, "lev_dim")
    tdim = _resolve_xr_axis(z, time_dim, tdim_det, "time_dim")
    seen_axes: dict[int, str] = {}
    for name, idx in (
        ("lon_dim", xdim),
        ("lat_dim", ydim),
        ("lev_dim", zdim),
        ("time_dim", tdim),
    ):
        if idx is None:
            continue
        if idx in seen_axes:
            raise ValueError(
                f"Conflicting dimension indices: {name} and {seen_axes[idx]} "
                f"both resolve to axis {idx}"
            )
        seen_axes[idx] = name

    # Extract coordinate arrays
    glon, glat = _extract_coordinates(z, xdim=xdim, ydim=ydim)

    # Create dimension order string
    dim_order = _create_dim_order_string(z, xdim, ydim, zdim=zdim, tdim=tdim)

    # Normalize geopotential / geopotential height to meters
    z_norm = normalize_input(z, "m", name="z", allow_geopotential=True)

    from skyborn._dask import (
        ensure_contiguous_array,
        is_dask_backed,
        validate_single_chunk_core_dims,
    )

    def _call_interface_geostrophic_wind(
        arr: np.ndarray, order: str
    ) -> tuple[np.ndarray, np.ndarray]:
        if interface.geostrophic_wind is _DEFAULT_INTERFACE_GEOSTROPHIC_WIND:
            return interface._geostrophic_wind_numpy(
                arr, glon, glat, order, missing_value
            )
        return interface.geostrophic_wind(
            arr, glon, glat, order, missing_value=missing_value
        )

    if is_dask_backed(z_norm.value):
        y_dim_name = str(z.dims[ydim])
        x_dim_name = str(z.dims[xdim])
        validate_single_chunk_core_dims(
            z_norm.value, [y_dim_name, x_dim_name], func_name="geostrophic_wind"
        )
        z_work = z_norm.value
        if np.isfinite(missing_value):
            sentinel = z_work.dtype.type(missing_value)
            if z_norm.was_converted:
                raw_z = (
                    xr.DataArray(z.data.magnitude, dims=z.dims, coords=z.coords)
                    if is_pint_backed(z)
                    else z
                )
                z_work = xr.where(raw_z == missing_value, sentinel, z_work)
            if np.issubdtype(z_work.dtype, np.floating):
                z_work = xr.where(z_work.isnull(), sentinel, z_work)

        def _geostrophic_block(z_block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            z_c = ensure_contiguous_array(z_block)
            if z_c.ndim == 2:
                ug_b, vg_b = _call_interface_geostrophic_wind(z_c, "yx")
            elif z_c.ndim == 3:
                ug_b, vg_b = _call_interface_geostrophic_wind(z_c, "tyx")
            elif z_c.ndim == 4:
                ug_b, vg_b = _call_interface_geostrophic_wind(z_c, "tzyx")
            else:
                lead_shape = z_c.shape[:-2]
                z_3d = z_c.reshape((-1, z_c.shape[-2], z_c.shape[-1]))
                ug_3d, vg_3d = _call_interface_geostrophic_wind(z_3d, "tyx")
                ug_b = ug_3d.reshape(lead_shape + z_c.shape[-2:])
                vg_b = vg_3d.reshape(lead_shape + z_c.shape[-2:])
            return np.asarray(ug_b, dtype=np.float64), np.asarray(
                vg_b, dtype=np.float64
            )

        ug, vg = xr.apply_ufunc(
            _geostrophic_block,
            z_work,
            input_core_dims=[[y_dim_name, x_dim_name]],
            output_core_dims=[[y_dim_name, x_dim_name], [y_dim_name, x_dim_name]],
            dask="parallelized",
            output_dtypes=[np.float64, np.float64],
            keep_attrs=False,
        )
        if tuple(ug.dims) != tuple(z.dims):
            ug = ug.transpose(*z.dims)
            vg = vg.transpose(*z.dims)
        ug = ug.assign_attrs(
            {
                "long_name": "Zonal geostrophic wind component",
                "units": "m s-1",
                "standard_name": "eastward_geostrophic_wind",
                "description": "Zonal (eastward) component of geostrophic wind calculated from geopotential height",
            }
        )
        vg = vg.assign_attrs(
            {
                "long_name": "Meridional geostrophic wind component",
                "units": "m s-1",
                "standard_name": "northward_geostrophic_wind",
                "description": "Meridional (northward) component of geostrophic wind calculated from geopotential height",
            }
        )
    else:
        # Extract numpy array, preserving sentinel missing_value entries if converted
        z_data = np.asarray(z_norm.value.values)
        if np.isfinite(missing_value):
            if z_norm.was_converted:
                raw_vals = np.asarray(
                    z.data.magnitude if is_pint_backed(z) else z.values
                )
                z_data = np.where(
                    raw_vals == missing_value, z_data.dtype.type(missing_value), z_data
                )
            if np.issubdtype(z_data.dtype, np.floating) and np.isnan(z_data).any():
                z_data = np.where(
                    np.isnan(z_data), z_data.dtype.type(missing_value), z_data
                )

        # Call the core geostrophic calculation function
        ug_data, vg_data = _call_interface_geostrophic_wind(z_data, dim_order)

        # Create output coordinates (same as input)
        output_coords = {}
        for dim_name in z.dims:
            if dim_name in z.coords:
                output_coords[dim_name] = z.coords[dim_name]

        # Create DataArrays for wind components
        ug = xr.DataArray(
            ug_data,
            dims=z.dims,
            coords=output_coords,
            attrs={
                "long_name": "Zonal geostrophic wind component",
                "units": "m s-1",
                "standard_name": "eastward_geostrophic_wind",
                "description": "Zonal (eastward) component of geostrophic wind calculated from geopotential height",
            },
        )

        vg = xr.DataArray(
            vg_data,
            dims=z.dims,
            coords=output_coords,
            attrs={
                "long_name": "Meridional geostrophic wind component",
                "units": "m s-1",
                "standard_name": "northward_geostrophic_wind",
                "description": "Meridional (northward) component of geostrophic wind calculated from geopotential height",
            },
        )

    if z_norm.was_pint:
        ug = attach_pint_units(ug, "m / s")
        vg = attach_pint_units(vg, "m / s")

    # Create Dataset
    ds = xr.Dataset({"ug": ug, "vg": vg})

    # Add global attributes
    latitude_ordering = (
        "north_to_south" if len(glat) > 1 and glat[0] > glat[-1] else "south_to_north"
    )
    ds.attrs = {
        "title": "Geostrophic wind calculation results",
        "description": "Geostrophic wind components calculated from geopotential height",
        "longitude_cyclic": interface._is_longitude_cyclic(glon),
        "latitude_ordering": latitude_ordering,
        "missing_value": missing_value,
        "method": "Finite difference approximation with geostrophic balance",
        "software": "skyborn atmospheric calculation package",
        "equations": "ug = -(g/f)*dZ/dy, vg = (g/f)*dZ/dx",
    }

    # Preserve original attributes if requested
    if keep_attrs and hasattr(z, "attrs") and z.attrs:
        ds.attrs.update({f"source_geopotential_{k}": v for k, v in z.attrs.items()})

    return ds


class GeostrophicWind:
    """
    Class-based geostrophic wind analysis using xarray DataArrays.

    This class provides a high-level interface for geostrophic wind calculations
    that preserves xarray coordinate information and metadata. It wraps the standard
    interface implementation while maintaining CF-compliant attributes.

    Parameters
    ----------
    z : xarray.DataArray
        Geopotential height data [gpm]. Must contain longitude and latitude
        dimensions with appropriate coordinate information.
    missing_value : float, optional
        Missing value identifier (default: np.nan)
    keep_attrs : bool, optional
        Preserve input DataArray attributes in output (default: True)

    Attributes
    ----------
    _z_original : xarray.DataArray
        Original geopotential height data
    _result : xarray.Dataset
        Computed geostrophic wind components
    _glon : np.ndarray
        Longitude coordinates
    _glat : np.ndarray
        Latitude coordinates

    Examples
    --------
    >>> import xarray as xr
    >>> from skyborn.calc.geostrophic.xarray import GeostrophicWind
    >>>
    >>> # Load geopotential height
    >>> z = xr.open_dataarray('z500.nc')
    >>>
    >>> # Create GeostrophicWind instance
    >>> gw = GeostrophicWind(z)
    >>>
    >>> # Get wind components with preserved metadata
    >>> ug, vg = gw.uv_components()
    >>> print(ug.attrs)  # CF-compliant attributes
    >>>
    >>> # Calculate derived quantities
    >>> speed = gw.speed()
    >>> print(f"Max wind speed: {float(speed.max()):.1f} m/s")
    >>>
    >>> # Access original data
    >>> z_orig = gw.geopotential_height
    """

    def __init__(
        self,
        z: DataArray,
        missing_value: float = np.nan,
        keep_attrs: bool = True,
        *,
        lon_dim: int | str | None = None,
        lat_dim: int | str | None = None,
        lev_dim: int | str | None = None,
        time_dim: int | str | None = None,
    ):
        """Initialize GeostrophicWind with xarray DataArray."""
        self._z_original = z
        self._missing_value = missing_value
        self._keep_attrs = keep_attrs

        xdim_det, ydim_det, _, _ = detect_axis_indices(z)
        xdim = _resolve_xr_axis(z, lon_dim, xdim_det, "lon_dim")
        ydim = _resolve_xr_axis(z, lat_dim, ydim_det, "lat_dim")

        # Extract coordinates for later use
        self._glon, self._glat = _extract_coordinates(z, xdim=xdim, ydim=ydim)

        # Calculate geostrophic wind components
        kwargs: dict[str, Any] = {
            "missing_value": missing_value,
            "keep_attrs": keep_attrs,
        }
        if lon_dim is not None:
            kwargs["lon_dim"] = lon_dim
        if lat_dim is not None:
            kwargs["lat_dim"] = lat_dim
        if lev_dim is not None:
            kwargs["lev_dim"] = lev_dim
        if time_dim is not None:
            kwargs["time_dim"] = time_dim
        self._result = geostrophic_wind(z, **kwargs)

    @property
    def geopotential_height(self) -> DataArray:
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

    def uv_components(self) -> tuple[DataArray, DataArray]:
        """
        Return zonal and meridional wind components.

        Returns
        -------
        ug : xarray.DataArray
            Zonal (eastward) geostrophic wind component [m/s]
        vg : xarray.DataArray
            Meridional (northward) geostrophic wind component [m/s]
        """
        return self._result.ug, self._result.vg

    def speed(self) -> DataArray:
        """
        Calculate geostrophic wind speed.

        Returns
        -------
        speed : xarray.DataArray
            Geostrophic wind speed [m/s]
        """
        ug, vg = self.uv_components()
        was_pint = is_pint_backed(ug) or is_pint_backed(vg)
        if was_pint:
            ug_work = xr.DataArray(
                ug.data.magnitude if is_pint_backed(ug) else ug.data,
                dims=ug.dims,
                coords=ug.coords,
            )
            vg_work = xr.DataArray(
                vg.data.magnitude if is_pint_backed(vg) else vg.data,
                dims=vg.dims,
                coords=vg.coords,
            )
        else:
            ug_work, vg_work = ug, vg

        # Handle missing values properly
        if np.isnan(self._missing_value):
            ug_missing = ug_work.isnull()
            vg_missing = vg_work.isnull()
        else:
            ug_missing = ug_work == self._missing_value
            vg_missing = vg_work == self._missing_value

        ug_valid = ug_work.where(~ug_missing, 0)
        vg_valid = vg_work.where(~vg_missing, 0)

        # Calculate speed and restore missing values where either component was missing
        missing_mask = ug_missing | vg_missing
        speed = xr.where(~missing_mask, np.hypot(ug_valid, vg_valid), self._missing_value)

        # Set attributes
        speed.attrs = {
            "long_name": "Geostrophic wind speed",
            "units": "m s-1",
            "standard_name": "geostrophic_wind_speed",
            "description": "Speed of geostrophic wind calculated as sqrt(ug² + vg²)",
        }

        from typing import cast

        return cast(
            xr.DataArray, attach_pint_units(speed, "m / s") if was_pint else speed
        )


from .core import GeostrophicWind as _CoreGeostrophicWind  # noqa: E402

_CoreGeostrophicWind.register(GeostrophicWind)
