"""Xarray-native tropical cyclone potential-intensity diagnostics.

This module wraps the compiled GPI/PI backend with automatic dimension
discovery, unit handling, metadata preservation, and profile-complete
diagnostics compatible with the recent ``tcpyPI`` decomposition helpers.
"""

import warnings

import numpy as np
import xarray as xr

from .core import pi_log_decomposition as _pi_log_decomposition_core
from .core import potential_intensity as _potential_intensity_core


def _extract_scalar(value: float | xr.DataArray, name: str) -> float:
    """Return a Python float from a scalar input or scalar DataArray."""
    if isinstance(value, xr.DataArray):
        if value.ndim != 0:
            raise ValueError(f"{name} DataArray must be 0-dimensional (scalar)")
        return float(value.values)
    return float(value)


def _transpose_if_needed(
    data_array: xr.DataArray, expected_dims: tuple[str, ...]
) -> xr.DataArray:
    """Avoid a redundant transpose when the current dimension order is already correct."""
    if data_array.dims == expected_dims:
        return data_array
    return data_array.transpose(*expected_dims)


def _prepare_profile_inputs(
    sst: float | xr.DataArray,
    psl: float | xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
) -> tuple[str, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Validate profile inputs and expose raw NumPy views for the compiled interface."""
    _, _, levdim, _ = _detect_atmospheric_dimensions(temperature)
    vertical_dim = temperature.dims[levdim]

    if temperature.ndim != 1 or mixing_ratio.ndim != 1 or pressure_levels.ndim != 1:
        raise ValueError(
            "Only 1D profiles are supported. All arrays should have only the vertical dimension."
        )

    return (
        vertical_dim,
        _extract_scalar(sst, "SST"),
        _extract_scalar(psl, "PSL"),
        pressure_levels.values,
        temperature.values,
        mixing_ratio.values,
    )


def _prepare_gridded_inputs(
    sst: xr.DataArray,
    psl: xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
    *,
    data_ndim: int,
) -> tuple[
    str, tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Validate 3D/4D xarray inputs and expose NumPy views in backend order."""
    if temperature.ndim != data_ndim or mixing_ratio.ndim != data_ndim:
        raise ValueError(
            "temperature and mixing_ratio must be "
            f"{data_ndim}D arrays "
            + (
                "(vertical + 2 spatial dimensions)"
                if data_ndim == 3
                else "(time + vertical + 2 spatial dimensions)"
            )
        )

    expected_surface_ndim = data_ndim - 1
    if sst.ndim != expected_surface_ndim or psl.ndim != expected_surface_ndim:
        raise ValueError(
            "sst and psl must be "
            f"{expected_surface_ndim}D arrays "
            + (
                "(2 spatial dimensions)"
                if expected_surface_ndim == 2
                else "(time + 2 spatial dimensions)"
            )
        )

    _, _, levdim, timedim = _detect_atmospheric_dimensions(temperature)
    vertical_dim = temperature.dims[levdim]

    if data_ndim == 3:
        output_dims = tuple(d for d in temperature.dims if d != vertical_dim)
        expected_dims = (vertical_dim, *output_dims)
    else:
        time_dim = temperature.dims[timedim]
        output_dims = tuple(d for d in temperature.dims if d != vertical_dim)
        expected_dims = (
            time_dim,
            vertical_dim,
            *(d for d in output_dims if d != time_dim),
        )

    temp_prepared = _transpose_if_needed(temperature, expected_dims)
    mixr_prepared = _transpose_if_needed(mixing_ratio, expected_dims)

    return (
        vertical_dim,
        output_dims,
        sst.values,
        psl.values,
        pressure_levels.values,
        temp_prepared.values,
        mixr_prepared.values,
    )


def _detect_atmospheric_dimensions(
    data_array: xr.DataArray,
) -> tuple[int | None, int | None, int, int | None]:
    """
    Auto-detect dimension indices for atmospheric data in xarray DataArray.
    Supports 1D, 3D, and 4D data.

    Parameters
    ----------
    data_array : xr.DataArray
        Atmospheric data to analyze

    Returns
    -------
    xdim : int, optional
        Longitude dimension index (None for 1D data without longitude)
    ydim : int, optional
        Latitude dimension index (None for 1D data without latitude)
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

    # Common dimension name patterns
    lon_names = {
        "lon",
        "longitude",
        "x",
        "X",
        "LON",
        "XLON",
        "LONS",
        "LONG",
        "LONGITUDE",
        "mlon",
    }
    lat_names = {
        "lat",
        "latitude",
        "y",
        "Y",
        "LAT",
        "YLAT",
        "LATS",
        "LATI",
        "LATITUDE",
        "nlat",
    }
    lev_names = {
        "level",
        "lev",
        "plev",
        "plevel",
        "p",
        "plevs",
        "pressure",
        "pressure_level",
        "z",
        "Z",
        "LEV",
        "PRES",
        "LEVEL",
        "PLEVEL",
        "PRES_LEVEL",
        "HEIGHT",
        "height",
        "altitude",
        "ALTITUDE",
        "depth",
        "DEPTH",
        "isobaric",
        "ISOBARIC",
        "model_level",
        "PRESSURE_LEVEL",
        "PRESSURE",
    }
    time_names = {"time", "t", "T", "year", "month", "yr", "mn", "season"}

    dims_found = {"xdim": None, "ydim": None, "levdim": None, "timedim": None}
    dim_types = [
        (lon_names, "xdim"),
        (lat_names, "ydim"),
        (lev_names, "levdim"),
        (time_names, "timedim"),
    ]

    for i, dim_name in enumerate(dims):
        dim_lower = dim_name.lower()
        for names, var_name in dim_types:
            if any(name in dim_lower for name in names):
                dims_found[var_name] = i
                break

    xdim, ydim, levdim, timedim = (
        dims_found["xdim"],
        dims_found["ydim"],
        dims_found["levdim"],
        dims_found["timedim"],
    )

    # Level dimension is required
    if levdim is None:
        raise ValueError(
            f"Could not auto-detect level dimension. Found dims: {dims}. "
            f"Please specify vertical_dim explicitly."
        )

    # Check dimension requirements based on data dimensionality
    ndim = data_array.ndim
    if ndim == 1:
        # 1D profile data - only need level dimension
        pass
    elif ndim == 3:
        # 3D data - need both lat and lon dimensions
        if xdim is None or ydim is None:
            raise ValueError(
                f"For 3D data, need both lat and lon dimensions. Found dims: {dims}. "
                f"Please specify spatial dimensions explicitly."
            )
    elif ndim == 4:
        # 4D data - need time, level, lat, and lon dimensions
        if xdim is None or ydim is None or timedim is None:
            raise ValueError(
                f"For 4D data, need time, lat, and lon dimensions. Found dims: {dims}. "
                f"Please specify dimensions explicitly."
            )

    return xdim, ydim, levdim, timedim


_PPMV_UNITS = frozenset({"ppmv", "ppm", "parts per million", "ppm(v)"})


def _check_units(
    data_array: xr.DataArray, variable_name: str, expected_units: list
) -> tuple[xr.DataArray, bool]:
    """Check, validate, and convert units using Skyborn's shared unit layer."""
    from skyborn._units import is_pint_backed, normalize_input

    if isinstance(expected_units, str):
        expected_units = [expected_units]
    target_unit = expected_units[0]

    is_pint = is_pint_backed(data_array)
    has_units_attr = hasattr(data_array, "attrs") and "units" in data_array.attrs
    if not is_pint and not has_units_attr:
        warnings.warn(
            f"{variable_name} has no 'units' attribute. Assuming correct units: {target_unit}",
            UserWarning,
        )
        return data_array, False

    raw_units = (
        str(data_array.data.units)
        if is_pint
        else str(data_array.attrs["units"]).strip()
    )
    if not is_pint and raw_units in expected_units:
        return data_array, False

    # Special water-vapor mass mixing ratio approximation for ppmv/ppm inputs
    if target_unit == "kg/kg" and raw_units.lower() in _PPMV_UNITS:
        converted_data = (
            data_array.copy()
            if not is_pint
            else xr.DataArray(
                data_array.data.magnitude,
                dims=data_array.dims,
                coords=data_array.coords,
                name=data_array.name,
                attrs=data_array.attrs.copy(),
            )
        )
        converted_data = converted_data * 0.622e-6
        converted_data.attrs["units"] = "kg/kg"
        warnings.warn(
            f"Converted {variable_name} from {raw_units} to kg/kg (approximate conversion)",
            UserWarning,
        )
        return converted_data, True

    try:
        norm = normalize_input(data_array, target_unit, name=variable_name)
    except ValueError as exc:
        raise ValueError(
            f"{variable_name} has units '{raw_units}' but expected one of {expected_units}. {exc}"
        ) from exc

    converted_data = norm.value.copy(deep=False)
    converted_data.attrs = {**converted_data.attrs, "units": target_unit}

    if norm.was_converted:
        warnings.warn(
            f"Converted {variable_name} from {raw_units} to {target_unit}",
            UserWarning,
        )
        return converted_data, True

    if raw_units not in expected_units:
        warnings.warn(
            f"Standardized {variable_name} units from {raw_units} to {target_unit}",
            UserWarning,
        )
    return converted_data, False


def _create_output_dataset(
    min_pressure,
    pi,
    error_flag,
    input_coords=None,
    sst_val=None,
    psl_val=None,
    vertical_levels=None,
    vertical_dim="level",
    data_type="profile",
    extra_data_vars=None,
):
    """
    Helper function to create output dataset with proper metadata.

    Parameters
    ----------
    min_pressure, pi, error_flag : array-like
        Calculation results
    input_coords : dict, optional
        Coordinate dictionary for spatial/temporal dimensions
    sst_val, psl_val : float, optional
        Input SST and PSL values for metadata
    vertical_levels : int, optional
        Number of vertical levels for metadata
    vertical_dim : str
        Name of vertical dimension
    data_type : str
        Type of calculation (profile, 3D, 4D)
    """
    # Determine output dimensions based on input data
    dims = list(input_coords.keys()) if input_coords else []
    coords = input_coords or {}

    # Create data variables
    data_vars = {
        "min_pressure": (
            dims,
            min_pressure,
            {
                "long_name": "Minimum central pressure",
                "units": "mb",
                "description": "Tropical cyclone minimum central pressure",
            },
        ),
        "pi": (
            dims,
            pi,
            {
                "long_name": "Potential intensity",
                "units": "m/s",
                "description": "Tropical cyclone maximum potential intensity (maximum sustained wind speed)",
            },
        ),
        "error_flag": (
            [],  # error_flag is always a scalar, regardless of input dimensions
            int(error_flag) if np.isscalar(error_flag) else int(error_flag),
            {
                "long_name": "Error flag",
                "units": "dimensionless",
                "description": "Error status (1 = success, other values indicate error or non-convergence)",
            },
        ),
    }
    if extra_data_vars:
        data_vars.update(extra_data_vars)

    # Create global attributes
    attrs = {
        "title": "Tropical Cyclone Potential Intensity Analysis",
        "description": f"{data_type} potential intensity calculation",
        "vertical_dim": vertical_dim,
        "method": "Emanuel potential intensity calculation",
        "reference": "Emanuel (1995), Bister & Emanuel (2002)",
    }

    if sst_val is not None:
        attrs.update(
            {
                "sst_input": float(sst_val) if np.isscalar(sst_val) else "variable",
                "sst_units": "K",
            }
        )
    if psl_val is not None:
        attrs.update(
            {
                "psl_input": float(psl_val) if np.isscalar(psl_val) else "variable",
                "psl_units": "Pa",
            }
        )
    if vertical_levels is not None:
        attrs["vertical_levels"] = vertical_levels

    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


def _attach_gpi_pint_outputs(
    ds: xr.Dataset, *, include_decomp: bool = False
) -> xr.Dataset:
    """Wrap physical GPI output variables in Pint quantities while preserving CF attrs."""
    from skyborn._units import attach_pint_units

    unit_map = {"min_pressure": "hPa", "pi": "m / s"}
    if include_decomp:
        unit_map.update({"t0": "K", "otl": "hPa"})
    ds = ds.copy(deep=False)
    for var_name, unit_str in unit_map.items():
        if var_name in ds:
            ds[var_name] = attach_pint_units(ds[var_name], unit_str)
    return ds


def potential_intensity(
    sst: xr.DataArray,
    psl: xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
) -> xr.Dataset:
    """
    Calculate tropical cyclone potential intensity with automatic dimension detection.

    This function automatically detects the input data dimensions and calls the
    appropriate specific function (profile, 3D, or 4D).

    Parameters
    ----------
    sst : xr.DataArray
        Sea surface temperature [K]
    psl : xr.DataArray
        Sea level pressure [Pa]
    pressure_levels : xr.DataArray
        Atmospheric pressure levels [mb]
    temperature : xr.DataArray
        Temperature data [K]
    mixing_ratio : xr.DataArray
        Water vapor mixing ratio [kg/kg]

    Returns
    -------
    result : xr.Dataset
        Dataset containing potential intensity results with appropriate dimensions.

    Notes
    -----
    The function determines the calculation type based on temperature array dimensions:
    - 1D (vertical only): Single profile calculation
    - 3D (vertical + 2 spatial): Gridded data calculation
    - 4D (time + vertical + 2 spatial): Time series calculation
    """
    from skyborn._units import is_pint_backed

    any_pint = any(
        is_pint_backed(arr)
        for arr in (sst, psl, pressure_levels, temperature, mixing_ratio)
    )

    # Check and convert units if needed
    sst, _ = _check_units(sst, "SST", ["K"])
    psl, _ = _check_units(psl, "PSL", ["Pa"])
    pressure_levels, _ = _check_units(pressure_levels, "pressure_levels", ["mb", "hPa"])
    temperature, _ = _check_units(temperature, "temperature", ["K"])
    mixing_ratio, _ = _check_units(mixing_ratio, "mixing_ratio", ["kg/kg"])
    # Auto-detect calculation type based on temperature dimensions
    ndim = temperature.ndim

    if ndim not in {1, 3, 4}:
        raise ValueError(
            f"Unsupported number of dimensions: {ndim}. Expected 1, 3, or 4."
        )
    if ndim == 1:
        vertical_dim, sst_val, psl_val, p_levels, temp_vals, mixr_vals = (
            _prepare_profile_inputs(
                sst, psl, pressure_levels, temperature, mixing_ratio
            )
        )
        min_pressure, pi, error_flag = _potential_intensity_core(
            sst_val, psl_val, p_levels, temp_vals, mixr_vals
        )
        ds = _create_output_dataset(
            min_pressure,
            pi,
            error_flag,
            sst_val=sst_val,
            psl_val=psl_val,
            vertical_levels=len(p_levels),
            vertical_dim=vertical_dim,
            data_type="Single column profile",
        )
        return _attach_gpi_pint_outputs(ds) if any_pint else ds

    vertical_dim, output_dims, sst_vals, psl_vals, p_levels, temp_vals, mixr_vals = (
        _prepare_gridded_inputs(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            data_ndim=ndim,
        )
    )
    min_pressure, pi, error_flag = _potential_intensity_core(
        sst_vals, psl_vals, p_levels, temp_vals, mixr_vals
    )
    data_type = "3D gridded" if ndim == 3 else "4D time series"

    ds = _create_output_dataset(
        min_pressure,
        pi,
        error_flag,
        input_coords={dim: temperature.coords[dim] for dim in output_dims},
        vertical_levels=len(p_levels),
        vertical_dim=vertical_dim,
        data_type=data_type,
    )
    return _attach_gpi_pint_outputs(ds) if any_pint else ds


def pi_log_decomposition(
    sst: xr.DataArray,
    psl: xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
    CKCD: float = 0.9,
    *,
    outflow_source: str = "cape_star",
) -> xr.Dataset:
    """Return PI plus outflow and logarithmic decomposition diagnostics."""
    from skyborn._units import is_pint_backed

    any_pint = any(
        is_pint_backed(arr)
        for arr in (sst, psl, pressure_levels, temperature, mixing_ratio)
    )

    sst, _ = _check_units(sst, "SST", ["K"])
    psl, _ = _check_units(psl, "PSL", ["Pa"])
    pressure_levels, _ = _check_units(pressure_levels, "pressure_levels", ["mb", "hPa"])
    temperature, _ = _check_units(temperature, "temperature", ["K"])
    mixing_ratio, _ = _check_units(mixing_ratio, "mixing_ratio", ["kg/kg"])

    ndim = temperature.ndim
    if ndim == 1:
        vertical_dim, sst_val, psl_val, p_levels, temp_vals, mixr_vals = (
            _prepare_profile_inputs(
                sst, psl, pressure_levels, temperature, mixing_ratio
            )
        )
        result = _pi_log_decomposition_core(
            sst_val,
            psl_val,
            p_levels,
            temp_vals,
            mixr_vals,
            CKCD=CKCD,
            outflow_source=outflow_source,
        )
        ds = _create_output_dataset(
            result["min_pressure"],
            result["max_wind"],
            result["error_flag"],
            sst_val=sst_val,
            psl_val=psl_val,
            vertical_levels=len(p_levels),
            vertical_dim=vertical_dim,
            data_type="Single column profile",
            extra_data_vars={
                "t0": (
                    [],
                    result["t0"],
                    {"long_name": "Outflow temperature", "units": "K"},
                ),
                "otl": (
                    [],
                    result["otl"],
                    {"long_name": "Outflow level", "units": "hPa"},
                ),
                "lnpi": (
                    [],
                    result["lnpi"],
                    {"long_name": "Log PI squared", "units": "dimensionless"},
                ),
                "lneff": (
                    [],
                    result["lneff"],
                    {"long_name": "Log PI efficiency term", "units": "dimensionless"},
                ),
                "lndiseq": (
                    [],
                    result["lndiseq"],
                    {"long_name": "Log disequilibrium term", "units": "dimensionless"},
                ),
                "lnCKCD": (
                    [],
                    result["lnCKCD"],
                    {"long_name": "Log Ck/Cd term", "units": "dimensionless"},
                ),
            },
        )
        return _attach_gpi_pint_outputs(ds, include_decomp=True) if any_pint else ds
    if ndim not in {3, 4}:
        raise ValueError(
            f"Unsupported number of dimensions: {ndim}. Expected 1, 3, or 4."
        )

    vertical_dim, output_dims, sst_vals, psl_vals, p_levels, temp_vals, mixr_vals = (
        _prepare_gridded_inputs(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            data_ndim=ndim,
        )
    )
    result = _pi_log_decomposition_core(
        sst_vals,
        psl_vals,
        p_levels,
        temp_vals,
        mixr_vals,
        CKCD=CKCD,
        outflow_source=outflow_source,
    )
    ds = _create_output_dataset(
        result["min_pressure"],
        result["max_wind"],
        result["error_flag"],
        input_coords={dim: temperature.coords[dim] for dim in output_dims},
        vertical_levels=len(p_levels),
        vertical_dim=vertical_dim,
        data_type="3D gridded" if ndim == 3 else "4D time series",
        extra_data_vars={
            "t0": (
                output_dims,
                result["t0"],
                {"long_name": "Outflow temperature", "units": "K"},
            ),
            "otl": (
                output_dims,
                result["otl"],
                {"long_name": "Outflow level", "units": "hPa"},
            ),
            "lnpi": (
                output_dims,
                result["lnpi"],
                {"long_name": "Log PI squared", "units": "dimensionless"},
            ),
            "lneff": (
                output_dims,
                result["lneff"],
                {"long_name": "Log PI efficiency term", "units": "dimensionless"},
            ),
            "lndiseq": (
                output_dims,
                result["lndiseq"],
                {"long_name": "Log disequilibrium term", "units": "dimensionless"},
            ),
            "lnCKCD": (
                [],
                result["lnCKCD"],
                {"long_name": "Log Ck/Cd term", "units": "dimensionless"},
            ),
        },
    )
    return _attach_gpi_pint_outputs(ds, include_decomp=True) if any_pint else ds
