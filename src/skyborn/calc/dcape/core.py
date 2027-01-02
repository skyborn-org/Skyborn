"""DCAPE calculations backed by the compiled Fortran/C extension."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import xarray as xr

from skyborn._units import attach_pint_units, normalize_input

__all__ = ["calculate_dcape", "dcape_profile", "dcape_grid"]


_BACKEND = import_module("skybornbackend.calc.dcape.dcape_core")


def _as_numpy(values):
    """Extract a NumPy array from xarray-like or array-like inputs."""

    return getattr(values, "values", values)


def _normalize_dcape_inputs(pressure, temperature, dewpoint):
    """Normalize DCAPE inputs to canonical (hPa, degC, degC)."""
    p_norm = normalize_input(pressure, "hPa", name="pressure")
    t_norm = normalize_input(temperature, "degC", name="temperature")
    td_norm = normalize_input(dewpoint, "degC", name="dewpoint")
    any_pint = p_norm.was_pint or t_norm.was_pint or td_norm.was_pint
    return p_norm.value, t_norm.value, td_norm.value, any_pint


def _as_grid_float_array(values, *, allow_f32_broadcast: bool = False) -> np.ndarray:
    """Convert input to float64, preserving float32 1D-broadcast views for Rust."""
    arr = np.asarray(_as_numpy(values))
    if (
        allow_f32_broadcast
        and arr.dtype == np.float32
        and arr.ndim == 3
        and arr.strides[1] == 0
        and arr.strides[2] == 0
    ):
        return arr
    if arr.dtype != np.float64:
        arr = np.asarray(arr, dtype=np.float64)
    return arr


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


def dcape_profile(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute DCAPE for a single vertical profile."""

    p_in, t_in, td_in, any_pint = _normalize_dcape_inputs(
        pressure, temperature, dewpoint
    )
    p = np.asarray(_as_numpy(p_in), dtype=np.float64)
    t = np.asarray(_as_numpy(t_in), dtype=np.float64)
    td = np.asarray(_as_numpy(td_in), dtype=np.float64)

    if p.ndim != 1:
        raise ValueError(f"pressure must be 1D, got shape {p.shape}")

    out = float(
        _BACKEND.dcape_profile(
            np.ascontiguousarray(p),
            np.ascontiguousarray(t),
            np.ascontiguousarray(td),
        )
    )
    return attach_pint_units(out, "J / kg") if any_pint else out


def dcape_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute DCAPE for a 3D grid of vertical profiles."""

    p_in, t_in, td_in, any_pint = _normalize_dcape_inputs(
        pressure, temperature, dewpoint
    )
    p = _as_grid_float_array(p_in, allow_f32_broadcast=True)
    t = _as_grid_float_array(t_in)
    td = _as_grid_float_array(td_in)

    if p.ndim != 3:
        raise ValueError(f"pressure must be 3D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")

    out = np.asarray(
        _BACKEND.dcape_grid(
            _pack_if_noncontiguous(p, allow_broadcast_1d=True),
            _pack_if_noncontiguous(t),
            _pack_if_noncontiguous(td),
        ),
        dtype=np.float64,
    )
    return attach_pint_units(out, "J / kg") if any_pint else out


def _wrap_xarray_result(pressure: xr.DataArray, values: np.ndarray) -> xr.DataArray:
    """Preserve xarray metadata for the DCAPE grid result."""

    dims = list(pressure.dims[-2:])
    coords = {}
    for dim in dims:
        if dim in pressure.coords:
            coords[dim] = pressure.coords[dim]

    return xr.DataArray(
        values,
        dims=dims or ["y", "x"],
        coords=coords,
        attrs={"units": "J kg-1", "long_name": "DCAPE"},
    )


def calculate_dcape(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """
    Calculate Downdraft Convective Available Potential Energy (DCAPE).

    This implementation uses the compiled Skyborn DCAPE backend. It finds the
    minimum theta-e layer between 700 and 500 hPa, computes the wet-bulb
    temperature along a pseudoadiabat down to the surface, and integrates the
    negative buoyancy.

    Parameters
    ----------
    pressure : np.ndarray or xr.DataArray
        Pressure (assumed hPa when unitless; Pa/hPa/mb/Pint converted automatically).
        Can be 1D (level,) for a single profile, or 3D (level, lat, lon) for a spatial grid.
    temperature : np.ndarray or xr.DataArray
        Temperature (assumed Celsius when unitless; K/degC/Pint converted automatically).
        Same shape as ``pressure``.
    dewpoint : np.ndarray or xr.DataArray
        Dewpoint temperature (assumed Celsius when unitless; K/degC/Pint converted automatically).
        Same shape as ``pressure``.

    Returns
    -------
    np.ndarray or xr.DataArray or float
        DCAPE in J kg^-1. For 3D input returns a 2D array (lat, lon).
        For 1D input returns a scalar float.

    Notes
    -----
    - The compiled backend is required; importing this module raises an
      ``ImportError`` if the extension is unavailable.
    - Profiles with fewer than 4 valid levels, or without a detectable
      theta-e minimum between 500--700 hPa, return NaN.
    """

    p_in, t_in, td_in, any_pint = _normalize_dcape_inputs(
        pressure, temperature, dewpoint
    )
    p = _as_numpy(p_in)
    t = _as_numpy(t_in)
    td = _as_numpy(td_in)
    is_xarray = hasattr(pressure, "attrs")

    if np.ndim(p) == 1:
        out = float(dcape_profile(p, t, td))
        return attach_pint_units(out, "J / kg") if any_pint else out

    if np.ndim(p) == 3:
        out = dcape_grid(p, t, td)
        if is_xarray:
            out = _wrap_xarray_result(pressure, out)
        return attach_pint_units(out, "J / kg") if any_pint else out

    raise ValueError(f"pressure must be 1D or 3D, got shape {np.shape(p)}")
