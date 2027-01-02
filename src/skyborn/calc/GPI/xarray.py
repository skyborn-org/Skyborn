"""Xarray-native tropical cyclone potential-intensity diagnostics.

This module wraps the compiled GPI/PI backend with automatic dimension
discovery, unit handling, metadata preservation, and profile-complete
diagnostics compatible with the recent ``tcpyPI`` decomposition helpers.
"""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import xarray as xr

from .._xarray_coords import detect_axis_indices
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
    transposed: xr.DataArray = data_array.transpose(*expected_dims)
    return transposed


def _prepare_profile_inputs(
    sst: float | xr.DataArray,
    psl: float | xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
) -> tuple[str, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Validate profile inputs and expose raw NumPy views for the compiled interface."""
    _, _, levdim, _ = _detect_atmospheric_dimensions(temperature)
    vertical_dim = str(temperature.dims[levdim])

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
    vertical_dim = str(temperature.dims[levdim])

    if data_ndim == 3:
        output_dims = tuple(str(d) for d in temperature.dims if str(d) != vertical_dim)
        expected_dims = (vertical_dim, *output_dims)
    else:
        assert timedim is not None
        time_dim = str(temperature.dims[timedim])
        output_dims = tuple(str(d) for d in temperature.dims if str(d) != vertical_dim)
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
    xdim, ydim, levdim, timedim = detect_axis_indices(data_array)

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
    data_array: xr.DataArray, variable_name: str, expected_units: str | list[str]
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
            (
                error_flag
                if isinstance(error_flag, xr.DataArray)
                or hasattr(error_flag, "chunks")
                else int(error_flag)
            ),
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
        sst_scalar: Any = sst_val.item() if hasattr(sst_val, "item") else sst_val
        attrs.update(
            {
                "sst_input": (
                    float(sst_scalar) if np.isscalar(sst_val) else "variable"
                ),
                "sst_units": "K",
            }
        )
    if psl_val is not None:
        psl_scalar: Any = psl_val.item() if hasattr(psl_val, "item") else psl_val
        attrs.update(
            {
                "psl_input": (
                    float(psl_scalar) if np.isscalar(psl_val) else "variable"
                ),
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


def _prepare_dask_gpi_inputs(
    sst: float | xr.DataArray,
    psl: float | xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
    *,
    func_name: str,
) -> tuple[
    str,
    tuple[str, ...],
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
]:
    """Validate and align Dask-backed inputs for lazy column-wise GPI execution."""
    from skyborn._dask import validate_single_chunk_core_dims

    ndim = temperature.ndim
    _, _, levdim, _ = _detect_atmospheric_dimensions(temperature)
    vertical_dim = str(temperature.dims[levdim])

    if ndim == 1:
        if temperature.ndim != 1 or mixing_ratio.ndim != 1 or pressure_levels.ndim != 1:
            raise ValueError(
                "Only 1D profiles are supported. All arrays should have only the vertical dimension."
            )
        sst_da = (
            sst
            if isinstance(sst, xr.DataArray)
            else xr.DataArray(np.float64(sst))
        )
        psl_da = (
            psl
            if isinstance(psl, xr.DataArray)
            else xr.DataArray(np.float64(psl))
        )
        if sst_da.ndim != 0:
            raise ValueError("SST DataArray must be 0-dimensional (scalar)")
        if psl_da.ndim != 0:
            raise ValueError("PSL DataArray must be 0-dimensional (scalar)")
        output_dims: tuple[str, ...] = ()
    else:
        if temperature.ndim != ndim or mixing_ratio.ndim != ndim:
            raise ValueError(
                "temperature and mixing_ratio must be "
                f"{ndim}D arrays "
                + (
                    "(vertical + 2 spatial dimensions)"
                    if ndim == 3
                    else "(time + vertical + 2 spatial dimensions)"
                )
            )
        expected_surface_ndim = ndim - 1
        assert isinstance(sst, xr.DataArray) and isinstance(psl, xr.DataArray)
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
        output_dims = tuple(str(d) for d in temperature.dims if d != vertical_dim)
        sst_da = _transpose_if_needed(sst, output_dims)
        psl_da = _transpose_if_needed(psl, output_dims)

    p_dim = str(pressure_levels.dims[0])
    p_da = (
        pressure_levels
        if p_dim == vertical_dim
        else pressure_levels.rename({p_dim: vertical_dim})
    )
    validate_single_chunk_core_dims(temperature, [vertical_dim], func_name=func_name)
    validate_single_chunk_core_dims(mixing_ratio, [vertical_dim], func_name=func_name)
    validate_single_chunk_core_dims(p_da, [vertical_dim], func_name=func_name)

    return vertical_dim, output_dims, sst_da, psl_da, p_da, temperature, mixing_ratio


def _reorder_gpi_block_vertical(arr: np.ndarray, ndim: int) -> np.ndarray:
    """Move trailing vertical axis to backend position (0 for 3D, 1 for 4D)."""
    if ndim == 3:
        return np.moveaxis(arr, -1, 0)
    if ndim == 4:
        return np.moveaxis(arr, -1, 1)
    return arr


def _reduce_dask_error_flag(err_da: xr.DataArray) -> xr.DataArray:
    """Reduce chunk error flags lazily so any non-success (!= 1) code wins."""
    has_gt1 = (err_da > 1).any()
    has_lt1 = (err_da < 1).any()
    return cast(
        xr.DataArray,
        xr.where(
            has_gt1,
            err_da.max(),
            xr.where(has_lt1, err_da.min(), np.int64(1)),
        ),
    )


def _build_dask_gpi_dataset(
    min_p_da: xr.DataArray,
    pi_da: xr.DataArray,
    err_da: xr.DataArray,
    *,
    temperature: xr.DataArray,
    sst: float | xr.DataArray,
    psl: float | xr.DataArray,
    output_dims: Sequence[str],
    vertical_dim: str,
    ndim: int,
    extra_data_vars: Mapping[str, Any] | None = None,
) -> xr.Dataset:
    """Assemble the lazy GPI output Dataset for 1D, 3D, or 4D Dask inputs."""
    data_type = (
        "Single column profile"
        if ndim == 1
        else ("3D gridded" if ndim == 3 else "4D time series")
    )
    return cast(
        xr.Dataset,
        _create_output_dataset(
            min_p_da.data,
            pi_da.data,
            err_da.data,
            input_coords=(
                {dim: temperature.coords[dim] for dim in output_dims}
                if output_dims
                else None
            ),
            sst_val=float(sst) if (ndim == 1 and np.isscalar(sst)) else None,
            psl_val=float(psl) if (ndim == 1 and np.isscalar(psl)) else None,
            vertical_levels=int(temperature.sizes[vertical_dim]),
            vertical_dim=vertical_dim,
            data_type=data_type,
            extra_data_vars=extra_data_vars,
        ),
    )


def _potential_intensity_dask(
    sst: float | xr.DataArray,
    psl: float | xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
    *,
    any_pint: bool,
) -> xr.Dataset:
    """Lazily compute potential_intensity on Dask-backed xarray inputs."""
    from skyborn._dask import ensure_contiguous_array

    ndim = temperature.ndim
    vertical_dim, output_dims, sst_da, psl_da, p_da, temp_da, mixr_da = (
        _prepare_dask_gpi_inputs(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            func_name="potential_intensity",
        )
    )
    out_float_dtype = np.float64 if ndim == 1 else np.float32

    def _pi_block(
        sst_b: np.ndarray,
        psl_b: np.ndarray,
        p_b: np.ndarray,
        temp_b: np.ndarray,
        mixr_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_c = ensure_contiguous_array(p_b)
        if ndim == 1:
            min_p, pi_v, err = _potential_intensity_core(
                float(np.asarray(sst_b).item()),
                float(np.asarray(psl_b).item()),
                p_c,
                ensure_contiguous_array(temp_b),
                ensure_contiguous_array(mixr_b),
            )
            return (
                np.asarray(min_p, dtype=np.float64),
                np.asarray(pi_v, dtype=np.float64),
                np.asarray(int(err), dtype=np.int64),
            )
        t_c = ensure_contiguous_array(_reorder_gpi_block_vertical(temp_b, ndim))
        q_c = ensure_contiguous_array(_reorder_gpi_block_vertical(mixr_b, ndim))
        min_p, pi_v, err = _potential_intensity_core(
            ensure_contiguous_array(sst_b),
            ensure_contiguous_array(psl_b),
            p_c,
            t_c,
            q_c,
        )
        return (
            np.asarray(min_p, dtype=np.float32),
            np.asarray(pi_v, dtype=np.float32),
            np.full(np.asarray(min_p).shape, int(err), dtype=np.int64),
        )

    min_p_da, pi_da, err_da = xr.apply_ufunc(
        _pi_block,
        sst_da,
        psl_da,
        p_da,
        temp_da,
        mixr_da,
        input_core_dims=[[], [], [vertical_dim], [vertical_dim], [vertical_dim]],
        output_core_dims=[[], [], []],
        dask="parallelized",
        output_dtypes=[out_float_dtype, out_float_dtype, np.int64],
        keep_attrs=False,
    )
    if output_dims:
        min_p_da = _transpose_if_needed(min_p_da, output_dims)
        pi_da = _transpose_if_needed(pi_da, output_dims)
        err_scalar = _reduce_dask_error_flag(err_da)
    else:
        err_scalar = err_da

    ds = _build_dask_gpi_dataset(
        min_p_da,
        pi_da,
        err_scalar,
        temperature=temperature,
        sst=sst,
        psl=psl,
        output_dims=output_dims,
        vertical_dim=vertical_dim,
        ndim=ndim,
    )
    return _attach_gpi_pint_outputs(ds) if any_pint else ds


def _pi_log_decomposition_dask(
    sst: float | xr.DataArray,
    psl: float | xr.DataArray,
    pressure_levels: xr.DataArray,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
    *,
    CKCD: float,
    outflow_source: str,
    any_pint: bool,
) -> xr.Dataset:
    """Lazily compute pi_log_decomposition on Dask-backed xarray inputs."""
    from skyborn._dask import ensure_contiguous_array

    ndim = temperature.ndim
    vertical_dim, output_dims, sst_da, psl_da, p_da, temp_da, mixr_da = (
        _prepare_dask_gpi_inputs(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            func_name="pi_log_decomposition",
        )
    )

    def _decomp_block(
        sst_b: np.ndarray,
        psl_b: np.ndarray,
        p_b: np.ndarray,
        temp_b: np.ndarray,
        mixr_b: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        p_c = ensure_contiguous_array(p_b)
        if ndim == 1:
            res = _pi_log_decomposition_core(
                float(np.asarray(sst_b).item()),
                float(np.asarray(psl_b).item()),
                p_c,
                ensure_contiguous_array(temp_b),
                ensure_contiguous_array(mixr_b),
                CKCD=CKCD,
                outflow_source=outflow_source,
            )
            return (
                np.asarray(res["min_pressure"], dtype=np.float64),
                np.asarray(res["max_wind"], dtype=np.float64),
                np.asarray(int(res["error_flag"]), dtype=np.int64),
                np.asarray(res["t0"], dtype=np.float64),
                np.asarray(res["otl"], dtype=np.float64),
                np.asarray(res["lnpi"], dtype=np.float64),
                np.asarray(res["lneff"], dtype=np.float64),
                np.asarray(res["lndiseq"], dtype=np.float64),
            )
        t_c = ensure_contiguous_array(_reorder_gpi_block_vertical(temp_b, ndim))
        q_c = ensure_contiguous_array(_reorder_gpi_block_vertical(mixr_b, ndim))
        res = _pi_log_decomposition_core(
            ensure_contiguous_array(sst_b),
            ensure_contiguous_array(psl_b),
            p_c,
            t_c,
            q_c,
            CKCD=CKCD,
            outflow_source=outflow_source,
        )
        min_p = np.asarray(res["min_pressure"], dtype=np.float64)
        return (
            min_p,
            np.asarray(res["max_wind"], dtype=np.float64),
            np.full(min_p.shape, int(res["error_flag"]), dtype=np.int64),
            np.asarray(res["t0"], dtype=np.float64),
            np.asarray(res["otl"], dtype=np.float64),
            np.asarray(res["lnpi"], dtype=np.float64),
            np.asarray(res["lneff"], dtype=np.float64),
            np.asarray(res["lndiseq"], dtype=np.float64),
        )

    min_p_da, pi_da, err_da, t0_da, otl_da, lnpi_da, lneff_da, lndiseq_da = (
        xr.apply_ufunc(
            _decomp_block,
            sst_da,
            psl_da,
            p_da,
            temp_da,
            mixr_da,
            input_core_dims=[[], [], [vertical_dim], [vertical_dim], [vertical_dim]],
            output_core_dims=[[], [], [], [], [], [], [], []],
            dask="parallelized",
            output_dtypes=[
                np.float64,
                np.float64,
                np.int64,
                np.float64,
                np.float64,
                np.float64,
                np.float64,
                np.float64,
            ],
            keep_attrs=False,
        )
    )
    if output_dims:
        min_p_da = _transpose_if_needed(min_p_da, output_dims)
        pi_da = _transpose_if_needed(pi_da, output_dims)
        t0_da = _transpose_if_needed(t0_da, output_dims)
        otl_da = _transpose_if_needed(otl_da, output_dims)
        lnpi_da = _transpose_if_needed(lnpi_da, output_dims)
        lneff_da = _transpose_if_needed(lneff_da, output_dims)
        lndiseq_da = _transpose_if_needed(lndiseq_da, output_dims)
        err_scalar = _reduce_dask_error_flag(err_da)
    else:
        err_scalar = err_da

    ln_ckcd_scalar = xr.full_like(err_scalar, float(np.log(CKCD)), dtype=np.float64)
    out_dims_list = list(output_dims)
    ds = _build_dask_gpi_dataset(
        min_p_da,
        pi_da,
        err_scalar,
        temperature=temperature,
        sst=sst,
        psl=psl,
        output_dims=output_dims,
        vertical_dim=vertical_dim,
        ndim=ndim,
        extra_data_vars={
            "t0": (
                out_dims_list,
                t0_da.data,
                {"long_name": "Outflow temperature", "units": "K"},
            ),
            "otl": (
                out_dims_list,
                otl_da.data,
                {"long_name": "Outflow level", "units": "hPa"},
            ),
            "lnpi": (
                out_dims_list,
                lnpi_da.data,
                {"long_name": "Log PI squared", "units": "dimensionless"},
            ),
            "lneff": (
                out_dims_list,
                lneff_da.data,
                {"long_name": "Log PI efficiency term", "units": "dimensionless"},
            ),
            "lndiseq": (
                out_dims_list,
                lndiseq_da.data,
                {"long_name": "Log disequilibrium term", "units": "dimensionless"},
            ),
            "lnCKCD": (
                [],
                ln_ckcd_scalar.data,
                {"long_name": "Log Ck/Cd term", "units": "dimensionless"},
            ),
        },
    )
    return _attach_gpi_pint_outputs(ds, include_decomp=True) if any_pint else ds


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
    from skyborn._dask import any_dask_backed

    if any_dask_backed(sst, psl, pressure_levels, temperature, mixing_ratio):
        return _potential_intensity_dask(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            any_pint=any_pint,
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
    if ndim not in {1, 3, 4}:
        raise ValueError(
            f"Unsupported number of dimensions: {ndim}. Expected 1, 3, or 4."
        )
    from skyborn._dask import any_dask_backed

    if any_dask_backed(sst, psl, pressure_levels, temperature, mixing_ratio):
        return _pi_log_decomposition_dask(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            CKCD=CKCD,
            outflow_source=outflow_source,
            any_pint=any_pint,
        )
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
