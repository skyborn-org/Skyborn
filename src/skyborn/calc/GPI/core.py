"""
High-level Python interface for Tropical Cyclone Genesis Potential Index (GPI)
and Potential Intensity (PI) calculations.

This module provides user-friendly interfaces for calculating tropical cyclone
potential intensity from atmospheric and oceanic data, with support for
multi-dimensional data arrays and proper handling of missing values.

The interface handles automatic data validation, unit conversions, and
integration with the optimized Fortran backend.
"""

import logging
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

import numpy as np

if TYPE_CHECKING:
    import xarray as xr
from skybornbackend.calc.GPI import tropical_cyclone_potential_intensity as _gpi_module

from skyborn._xarray_dispatch import (
    any_xarray_dataarray,
    load_xarray_attr,
    validate_all_xarray_dataarrays,
)

logger = logging.getLogger(__name__)

# Fortran UNDEF value constant
UNDEF = -9.99e33
_UNDEF_F32 = np.float32(UNDEF)
_UNDEF_F32_FLOAT = float(_UNDEF_F32)
_OUTFLOW_SOURCE_FLAGS = {"cape_star": 0, "cape_env": 1}
_TEMPERATURE_KIND_BY_NDIM = {1: "profile", 3: "3D", 4: "4D"}
_SSTUnits = str

_GRIDDED_BACKENDS: dict[tuple[str, bool, bool], Any] = {
    ("3D", False, False): _gpi_module.calculate_pi_gridded_data,
    ("3D", False, True): _gpi_module.calculate_pi_gridded_with_missing,
    ("3D", True, False): _gpi_module.calculate_pi_gridded_diagnostics,
    ("3D", True, True): _gpi_module.calculate_pi_gridded_diagnostics_with_missing,
    ("4D", False, False): _gpi_module.calculate_pi_4d_data,
    ("4D", False, True): _gpi_module.calculate_pi_4d_with_missing,
    ("4D", True, False): _gpi_module.calculate_pi_4d_diagnostics,
    ("4D", True, True): _gpi_module.calculate_pi_4d_diagnostics_with_missing,
}
_PROFILE_BACKENDS: dict[bool, Any] = {
    False: _gpi_module.calculate_pi_single_profile,
    True: _gpi_module.calculate_pi_profile_diagnostics,
}


@dataclass(frozen=True)
class _PreparedInputs:
    """Normalized inputs ready for a compiled backend call."""

    kind: str
    sst: Any
    psl: Any
    pressure_levels: np.ndarray
    temperature: np.ndarray
    mixing_ratio: np.ndarray
    has_missing: bool = False
    actual_levels: int | None = None


def _postprocess_results(min_pressure, max_wind):
    """Convert UNDEF values to NaN in results."""
    min_pressure = np.where(min_pressure == UNDEF, np.nan, min_pressure)
    max_wind = np.where(max_wind == UNDEF, np.nan, max_wind)
    return min_pressure, max_wind


def _postprocess_scalar(value: float | np.floating) -> float:
    """Convert scalar UNDEF output to NaN."""
    value = float(value)
    return np.nan if (value == UNDEF or value == _UNDEF_F32_FLOAT) else value


def _detect_temperature_kind(temperature: Any) -> str:
    """Map thermodynamic input dimensionality to the supported API kind."""
    temp_ndim = np.ndim(temperature)
    try:
        return _TEMPERATURE_KIND_BY_NDIM[temp_ndim]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported temperature dimensions: {temp_ndim}. Expected 1, 3, or 4 dimensions."
        ) from exc


def _normalize_outflow_source(outflow_source: str) -> int:
    """Map the public outflow-source string to the Fortran flag."""
    try:
        return _OUTFLOW_SOURCE_FLAGS[outflow_source]
    except KeyError as exc:
        raise ValueError(
            f"Invalid outflow_source={outflow_source!r}; expected 'cape_star' or 'cape_env'."
        ) from exc


def _sst_to_kelvin(sst: Any, sst_units: _SSTUnits) -> Any:
    """Convert sea-surface temperature to Kelvin."""
    units = sst_units.upper()
    if units == "K":
        return sst
    if units == "C":
        return np.asarray(sst) + 273.15
    raise ValueError(f"Unsupported sst_units={sst_units!r}; expected 'C' or 'K'.")


def _is_wider_than_float32(arr: np.ndarray) -> bool:
    """Return True when an array uses a numeric dtype wider than float32."""
    return arr.dtype.kind in ("f", "i", "u") and arr.dtype.itemsize > 4


def _warn_float32_downcast(
    downcast_sources: list[tuple[str, str]], *, stacklevel: int = 2
) -> None:
    """Emit one consolidated UserWarning describing inputs downcast to float32."""
    if not downcast_sources:
        return
    formatted = ", ".join(f"{name} ({dtype})" for name, dtype in downcast_sources)
    warnings.warn(
        f"GPI compiled solver operates in float32 precision; downcasting {formatted} to float32. "
        "Cast inputs explicitly with np.asarray(..., dtype=np.float32) to silence this warning.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _compiled_float32_array(
    values: Any, *, order: str | None = None, name: str | None = None
) -> np.ndarray:
    """Materialize a float32 array with an explicit compiled-boundary layout."""
    raw = np.asarray(values)
    if _is_wider_than_float32(raw):
        _warn_float32_downcast([(name or "input", str(raw.dtype))], stacklevel=2)
    arr = np.asarray(raw, dtype=np.float32)

    if order == "F":
        if arr.ndim <= 1:
            return np.ascontiguousarray(arr)
        return arr if arr.flags.f_contiguous else np.asfortranarray(arr)

    if order == "C":
        return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)

    if arr.flags.c_contiguous or arr.flags.f_contiguous:
        return arr
    return np.ascontiguousarray(arr)


def _diagnostic_result(
    min_pressure,
    max_wind,
    error_flag,
    outflow_temp,
    outflow_level,
    lnpi,
    lneff,
    lndiseq,
    lnCKCD,
) -> dict[str, Any]:
    """Normalize compiled diagnostic outputs to Python scalars/arrays."""
    if np.asarray(min_pressure).ndim == 0:
        return {
            "max_wind": _postprocess_scalar(max_wind),
            "min_pressure": _postprocess_scalar(min_pressure),
            "error_flag": int(error_flag),
            "t0": _postprocess_scalar(outflow_temp),
            "otl": _postprocess_scalar(outflow_level),
            "lnpi": _postprocess_scalar(lnpi),
            "lneff": _postprocess_scalar(lneff),
            "lndiseq": _postprocess_scalar(lndiseq),
            "lnCKCD": _postprocess_scalar(lnCKCD),
        }

    min_pressure, max_wind = _postprocess_results(min_pressure, max_wind)
    outflow_temp = np.where(outflow_temp == UNDEF, np.nan, outflow_temp)
    outflow_level = np.where(outflow_level == UNDEF, np.nan, outflow_level)
    lnpi = np.where(lnpi == UNDEF, np.nan, lnpi)
    lneff = np.where(lneff == UNDEF, np.nan, lneff)
    lndiseq = np.where(lndiseq == UNDEF, np.nan, lndiseq)

    return {
        "max_wind": max_wind,
        "min_pressure": min_pressure,
        "error_flag": int(error_flag),
        "t0": outflow_temp,
        "otl": outflow_level,
        "lnpi": lnpi,
        "lneff": lneff,
        "lndiseq": lndiseq,
        "lnCKCD": _postprocess_scalar(lnCKCD),
    }


def _validate_input_arrays(*arrays, names=None):
    """Validate input arrays for NaN/inf values, convert to float32, and detect missing values."""
    if names is None:
        names = [f"array_{i}" for i in range(len(arrays))]

    validated = []
    has_missing = False
    missing_sources = []
    downcast_sources: list[tuple[str, str]] = []

    for arr, name in zip(arrays, names):
        raw = np.asarray(arr)
        if _is_wider_than_float32(raw):
            downcast_sources.append((name, str(raw.dtype)))
        arr = np.asarray(raw, dtype=np.float32)

        if arr.size == 0:
            has_undef = False
            has_nan = False
            has_inf = False
        else:
            # Use single-pass min/max reductions to skip boolean mask allocations on clean inputs.
            vmin = float(arr.min())
            if np.isnan(vmin):
                nan_mask = np.isnan(arr)
                has_nan = True
                has_undef = bool(np.any(arr == _UNDEF_F32))
                has_inf = bool(np.any(np.isinf(arr)))
                arr = np.where(nan_mask, _UNDEF_F32, arr)
            else:
                has_nan = False
                vmax = float(arr.max())
                has_inf = (vmin == -np.inf) or (vmax == np.inf)
                has_undef = (vmin <= _UNDEF_F32_FLOAT) and bool(
                    np.any(arr == _UNDEF_F32)
                )

        if has_undef or has_nan:
            has_missing = True
            if has_undef:
                missing_sources.append(f"{name}(UNDEF)")
            if has_nan:
                missing_sources.append(f"{name}(NaN)")

        if has_inf:
            warnings.warn(
                f"Infinite values detected in {name}. Results may be unreliable."
            )

        validated.append(arr)

    _warn_float32_downcast(downcast_sources, stacklevel=2)

    if has_missing:
        logger.info(
            "Missing values detected in: %s. Using missing value handling version.",
            ", ".join(missing_sources),
        )

    result = validated if len(validated) > 1 else validated[0]
    return result, has_missing


def _ensure_pressure_ordering(pressure_levels, temperature, mixing_ratio):
    """
    Ensure pressure levels are ordered from surface to top (high to low pressure).

    The Fortran code expects pressure levels with:
    - Index 1 = highest pressure (surface/ground level)
    - Index N = lowest pressure (top of atmosphere)

    Parameters
    ----------
    pressure_levels : ndarray
        Pressure levels [mb]
    temperature : ndarray
        Temperature data with pressure as first or second dimension
    mixing_ratio : ndarray
        Mixing ratio data with same shape as temperature

    Returns
    -------
    pressure_levels_ordered : ndarray
        Pressure levels ordered surface to top (high to low)
    temperature_ordered : ndarray
        Temperature data reordered to match pressure ordering
    mixing_ratio_ordered : ndarray
        Mixing ratio data reordered to match pressure ordering
    """
    pressure_levels = np.asarray(pressure_levels)

    # Check if pressure levels need reordering (only reverse if necessary)
    if len(pressure_levels) > 1 and pressure_levels[0] < pressure_levels[-1]:
        warnings.warn(
            "Pressure levels appear to be ordered from top to surface (low to high pressure). "
            "Reordering to surface to top (high to low pressure) as required by the calculation."
        )

        # Reverse arrays - views are memory-efficient, only copy when necessary
        pressure_axis = 0 if temperature.ndim in [1, 3] else 1
        return (
            pressure_levels[::-1],
            np.flip(temperature, axis=pressure_axis),
            np.flip(mixing_ratio, axis=pressure_axis),
        )

    # Already correctly ordered or single level - return original arrays
    return pressure_levels, temperature, mixing_ratio


def _validate_dimensions(sst, psl, pressure_levels, temp, mixing_ratio, data_type="3D"):
    """Validate that input arrays have compatible dimensions based on temperature array."""
    expected_levels = len(pressure_levels)

    if data_type == "profile":
        if temp.shape != (expected_levels,):
            raise ValueError(
                f"Temperature shape {temp.shape} doesn't match expected profile shape ({expected_levels},)"
            )
        if not (np.isscalar(sst) or sst.ndim == 0) or not (
            np.isscalar(psl) or psl.ndim == 0
        ):
            raise ValueError("SST and PSL must be scalars for profile data")

    elif data_type == "3D":
        if temp.ndim != 3 or temp.shape[0] != expected_levels:
            raise ValueError(
                f"Temperature shape {temp.shape} doesn't match expected 3D shape ({expected_levels}, nlat, nlon)"
            )
        expected_sst_shape = temp.shape[1:]
        if sst.shape != expected_sst_shape or psl.shape != expected_sst_shape:
            raise ValueError(
                f"SST/PSL shape mismatch - expected {expected_sst_shape}, got SST:{sst.shape}, PSL:{psl.shape}"
            )

    elif data_type == "4D":
        if temp.ndim != 4 or temp.shape[1] != expected_levels:
            raise ValueError(
                f"Temperature shape {temp.shape} doesn't match expected 4D shape (ntimes, {expected_levels}, nlat, nlon)"
            )
        expected_sst_shape = (temp.shape[0], temp.shape[2], temp.shape[3])
        if sst.shape != expected_sst_shape or psl.shape != expected_sst_shape:
            raise ValueError(
                f"SST/PSL shape mismatch - expected {expected_sst_shape}, got SST:{sst.shape}, PSL:{psl.shape}"
            )

    else:
        raise ValueError(f"Unsupported data type: {data_type}")

    if temp.shape != mixing_ratio.shape:
        raise ValueError(
            f"Temperature shape {temp.shape} doesn't match mixing ratio shape {mixing_ratio.shape}"
        )


def _prepare_gridded_inputs(
    kind: str,
    sst: np.ndarray,
    psl: np.ndarray,
    pressure_levels: np.ndarray,
    temperature: np.ndarray,
    mixing_ratio: np.ndarray,
) -> _PreparedInputs:
    """Validate, reorder, and materialize 3D/4D inputs for the Fortran backend."""
    (sst, psl, pressure_levels, temperature, mixing_ratio), has_missing = (
        _validate_input_arrays(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            names=["SST", "PSL", "pressure_levels", "temperature", "mixing_ratio"],
        )
    )

    pressure_levels, temperature, mixing_ratio = _ensure_pressure_ordering(
        pressure_levels, temperature, mixing_ratio
    )
    _validate_dimensions(sst, psl, pressure_levels, temperature, mixing_ratio, kind)

    # Preserve all-Fortran inputs zero-copy; otherwise align to C-order float32
    # so skyborn-backend dispatches directly to zero-copy *_c_uninit kernels.
    all_fortran = (
        sst.flags.f_contiguous
        and psl.flags.f_contiguous
        and temperature.flags.f_contiguous
        and mixing_ratio.flags.f_contiguous
    )
    target_order = "F" if all_fortran else "C"
    return _PreparedInputs(
        kind=kind,
        sst=_compiled_float32_array(sst, order=target_order),
        psl=_compiled_float32_array(psl, order=target_order),
        pressure_levels=_compiled_float32_array(pressure_levels),
        temperature=_compiled_float32_array(temperature, order=target_order),
        mixing_ratio=_compiled_float32_array(mixing_ratio, order=target_order),
        has_missing=has_missing,
    )


def _prepare_profile_inputs(
    sst: float,
    psl: float,
    pressure_levels: np.ndarray,
    temperature: np.ndarray,
    mixing_ratio: np.ndarray,
    actual_levels: int | None = None,
) -> _PreparedInputs:
    """Validate, reorder, and materialize single-profile inputs."""
    expected_len = len(np.asarray(pressure_levels))
    if len(temperature) != expected_len or len(mixing_ratio) != expected_len:
        raise ValueError(
            f"Profile lengths mismatch - pressure: {expected_len}, temperature: {len(temperature)}, mixing_ratio: {len(mixing_ratio)}"
        )

    (pressure_levels, temperature, mixing_ratio), _has_missing = _validate_input_arrays(
        pressure_levels,
        temperature,
        mixing_ratio,
        names=["pressure_levels", "temperature", "mixing_ratio"],
    )

    pressure_levels, temperature, mixing_ratio = _ensure_pressure_ordering(
        pressure_levels, temperature, mixing_ratio
    )
    _validate_dimensions(
        np.asarray(sst),
        np.asarray(psl),
        pressure_levels,
        temperature,
        mixing_ratio,
        "profile",
    )

    if actual_levels is None:
        actual_levels = len(pressure_levels)
    if actual_levels < 1 or actual_levels > len(pressure_levels):
        raise ValueError(
            f"actual_levels must be between 1 and {len(pressure_levels)}, got {actual_levels}"
        )

    return _PreparedInputs(
        kind="profile",
        sst=float(sst),
        psl=float(psl),
        pressure_levels=_compiled_float32_array(pressure_levels),
        temperature=_compiled_float32_array(temperature),
        mixing_ratio=_compiled_float32_array(mixing_ratio),
        actual_levels=int(actual_levels),
    )


def _prepare_inputs(
    kind: str,
    sst: Any,
    psl: Any,
    pressure_levels: np.ndarray,
    temperature: np.ndarray,
    mixing_ratio: np.ndarray,
    actual_levels: int | None = None,
) -> _PreparedInputs:
    """Dispatch to the appropriate input-normalization path."""
    if kind == "profile":
        return _prepare_profile_inputs(
            float(sst),
            float(psl),
            pressure_levels,
            temperature,
            mixing_ratio,
            actual_levels=actual_levels,
        )

    return _prepare_gridded_inputs(
        kind,
        sst,
        psl,
        pressure_levels,
        temperature,
        mixing_ratio,
    )


def _calc_potential_intensity(
    prepared: _PreparedInputs,
    *,
    diagnostics: bool = False,
    outflow_source: str = "cape_star",
    CKCD: float = 0.9,
):
    """Execute the requested compiled backend after normalization."""
    if prepared.kind == "profile":
        func = _PROFILE_BACKENDS[diagnostics]
        if diagnostics:
            outflow_flag = _normalize_outflow_source(outflow_source)
            return _diagnostic_result(
                *func(
                    float(prepared.sst),
                    float(prepared.psl),
                    prepared.pressure_levels,
                    prepared.temperature,
                    prepared.mixing_ratio,
                    prepared.actual_levels,
                    outflow_source_flag=outflow_flag,
                    ckcd_in=float(CKCD),
                )
            )

        min_pressure, max_wind, error_flag = func(
            float(prepared.sst),
            float(prepared.psl),
            prepared.pressure_levels,
            prepared.temperature,
            prepared.mixing_ratio,
            prepared.actual_levels,
        )
        return (
            _postprocess_scalar(min_pressure),
            _postprocess_scalar(max_wind),
            int(error_flag),
        )

    func = _GRIDDED_BACKENDS[(prepared.kind, diagnostics, prepared.has_missing)]
    if diagnostics:
        outflow_flag = _normalize_outflow_source(outflow_source)
        return _diagnostic_result(
            *func(
                prepared.sst,
                prepared.psl,
                prepared.pressure_levels,
                prepared.temperature,
                prepared.mixing_ratio,
                outflow_source_flag=outflow_flag,
                ckcd_in=float(CKCD),
            )
        )

    min_pressure, max_wind, error_flag = func(
        prepared.sst,
        prepared.psl,
        prepared.pressure_levels,
        prepared.temperature,
        prepared.mixing_ratio,
    )
    min_pressure, max_wind = _postprocess_results(min_pressure, max_wind)
    return min_pressure, max_wind, int(error_flag)


def log_decompose_pi(
    pi: Any,
    sst: Any,
    t0: Any,
    CKCD: float = 0.9,
    *,
    sst_units: _SSTUnits = "K",
) -> tuple[Any, Any, Any, float]:
    """Log-decompose potential intensity into efficiency, disequilibrium, and Ck/Cd.

    Parameters
    ----------
    pi
        Potential intensity wind speed [m/s].
    sst
        Sea surface temperature in units given by ``sst_units``.
    t0
        Outflow temperature [K].
    CKCD : float, default: 0.9
        Ratio of exchange coefficients.
    sst_units : {"K", "C"}, default: "K"
        Units of ``sst``.

    Returns
    -------
    tuple
        ``(lnpi, lneff, lndiseq, lnCKCD)`` where ``lnpi = ln(V^2)``.
    """
    pi_arr = np.asarray(pi, dtype=float)
    t0_arr = np.asarray(t0, dtype=float)
    sst_k = np.asarray(_sst_to_kelvin(sst, sst_units), dtype=float)

    pi_arr, sst_k, t0_arr = np.broadcast_arrays(pi_arr, sst_k, t0_arr)
    lnCKCD = float(np.log(CKCD))

    efficiency = (sst_k - t0_arr) / t0_arr
    valid_eff = efficiency > 0
    valid_pi = pi_arr > 0

    lneff = np.full(efficiency.shape, np.nan, dtype=float)
    lneff[valid_eff] = np.log(efficiency[valid_eff])

    lnpi = np.full(pi_arr.shape, np.nan, dtype=float)
    lnpi[valid_pi] = 2.0 * np.log(pi_arr[valid_pi])

    lndiseq = np.full(pi_arr.shape, np.nan, dtype=float)
    valid = valid_eff & valid_pi
    lndiseq[valid] = lnpi[valid] - lneff[valid] - lnCKCD

    return (
        float(lnpi) if np.ndim(lnpi) == 0 else lnpi,
        float(lneff) if np.ndim(lneff) == 0 else lneff,
        float(lndiseq) if np.ndim(lndiseq) == 0 else lndiseq,
        lnCKCD,
    )


def _validate_gpi_xarray_inputs(
    func_name: str,
    sst: Any,
    psl: Any,
    pressure_levels: Any,
    temperature: Any,
    mixing_ratio: Any,
) -> None:
    """Validate that GPI xarray inputs do not mix NumPy arrays and DataArrays."""
    validate_all_xarray_dataarrays(
        func_name,
        {
            "pressure_levels": pressure_levels,
            "temperature": temperature,
            "mixing_ratio": mixing_ratio,
        },
    )
    allow_scalar_names = ("sst", "psl") if temperature.ndim == 1 else ()
    validate_all_xarray_dataarrays(
        func_name,
        {"sst": sst, "psl": psl},
        allow_scalar_names=allow_scalar_names,
    )


def pi_log_decomposition(
    sst: Any,
    psl: Any,
    pressure_levels: Any,
    temperature: Any,
    mixing_ratio: Any,
    CKCD: float = 0.9,
    *,
    outflow_source: str = "cape_star",
) -> Any:
    """Calculate PI plus the Wing et al. (2015) logarithmic decomposition.

    Automatically dispatches ``xarray.DataArray`` inputs to
    :func:`skyborn.calc.GPI.xarray.pi_log_decomposition` and routes NumPy array
    inputs directly to the compiled backend.

    Parameters
    ----------
    sst : float, ndarray, or xr.DataArray
        Sea surface temperature [K].
    psl : float, ndarray, or xr.DataArray
        Sea level pressure [Pa].
    pressure_levels : ndarray or xr.DataArray
        Atmospheric pressure levels [mb].
    temperature : ndarray or xr.DataArray
        Thermodynamic input field. Supported shapes are ``(level,)``,
        ``(level, y, x)``, and ``(time, level, y, x)``.
    mixing_ratio : ndarray or xr.DataArray
        Water vapor mixing ratio [kg/kg] with the same shape as
        ``temperature``.
    CKCD : float, default: 0.9
        Ratio of exchange coefficients.
    outflow_source : {"cape_star", "cape_env"}, default: "cape_star"
        Outflow branch used for the backend diagnostics.

    Returns
    -------
    dict or xr.Dataset
        For NumPy inputs, returns a ``dict`` with ``max_wind``, ``min_pressure``,
        ``error_flag``, ``t0``, ``otl``, ``lnpi``, ``lneff``, ``lndiseq``, and
        ``lnCKCD``. For ``xarray.DataArray`` inputs, returns an
        ``xarray.Dataset`` with preserved coordinates and metadata.
    """
    if any_xarray_dataarray(sst, psl, pressure_levels, temperature, mixing_ratio):
        _validate_gpi_xarray_inputs(
            "pi_log_decomposition",
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
        )
        _pi_log_decomposition_xarray = load_xarray_attr(
            "skyborn.calc.GPI", "pi_log_decomposition"
        )
        return _pi_log_decomposition_xarray(
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
            CKCD=CKCD,
            outflow_source=outflow_source,
        )

    kind = _detect_temperature_kind(temperature)
    prepared = _prepare_inputs(
        kind, sst, psl, pressure_levels, temperature, mixing_ratio
    )
    return _calc_potential_intensity(
        prepared,
        diagnostics=True,
        outflow_source=outflow_source,
        CKCD=CKCD,
    )


@overload
def potential_intensity(
    sst: "xr.DataArray | float",
    psl: "xr.DataArray | float",
    pressure_levels: "xr.DataArray",
    temperature: "xr.DataArray",
    mixing_ratio: "xr.DataArray",
    actual_levels: None = None,
) -> "xr.Dataset": ...


@overload
def potential_intensity(
    sst: np.ndarray | float,
    psl: np.ndarray | float,
    pressure_levels: np.ndarray,
    temperature: np.ndarray,
    mixing_ratio: np.ndarray,
    actual_levels: int | None = None,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | int]: ...


def potential_intensity(
    sst: Any,
    psl: Any,
    pressure_levels: Any,
    temperature: Any,
    mixing_ratio: Any,
    actual_levels: int | None = None,
) -> Any:
    """
    Calculate tropical cyclone potential intensity with automatic dimension detection.

    Automatically dispatches ``xarray.DataArray`` inputs to
    :func:`skyborn.calc.GPI.xarray.potential_intensity` and routes NumPy array
    inputs directly to the compiled backend.

    Parameters
    ----------
    sst : float, ndarray, or xr.DataArray
        Sea surface temperature [K]
    psl : float, ndarray, or xr.DataArray
        Sea level pressure [Pa]
    pressure_levels : ndarray or xr.DataArray
        Atmospheric pressure levels [mb]
    temperature : ndarray or xr.DataArray
        Temperature data [K]. Supported shapes are ``(level,)``,
        ``(level, y, x)``, and ``(time, level, y, x)``.
    mixing_ratio : ndarray or xr.DataArray
        Water vapor mixing ratio [kg/kg]
    actual_levels : int, optional
        Number of valid vertical levels to use for a 1D NumPy profile input.
        Ignored for gridded 3D and 4D NumPy inputs.

    Returns
    -------
    tuple or xr.Dataset
        For NumPy inputs, returns ``(min_pressure, max_wind, error_flag)``.
        For ``xarray.DataArray`` inputs, returns an ``xarray.Dataset`` with
        preserved coordinates and metadata.
    """
    if any_xarray_dataarray(sst, psl, pressure_levels, temperature, mixing_ratio):
        if actual_levels is not None:
            raise TypeError(
                "actual_levels is only supported for NumPy profile inputs, "
                "not xarray.DataArray inputs"
            )
        _validate_gpi_xarray_inputs(
            "potential_intensity",
            sst,
            psl,
            pressure_levels,
            temperature,
            mixing_ratio,
        )
        _potential_intensity_xarray = load_xarray_attr(
            "skyborn.calc.GPI", "potential_intensity"
        )
        return _potential_intensity_xarray(
            sst, psl, pressure_levels, temperature, mixing_ratio
        )

    kind = _detect_temperature_kind(temperature)
    prepared = _prepare_inputs(
        kind,
        sst,
        psl,
        pressure_levels,
        temperature,
        mixing_ratio,
        actual_levels=actual_levels,
    )
    return _calc_potential_intensity(prepared)
