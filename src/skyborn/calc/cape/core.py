"""CAPE/CIN calculations backed by the compiled Fortran/C extension.

This module mirrors the ``skyborn.calc.dcape`` layout: a compiled backend
handles the per-profile numerics, while this Python layer handles shape
dispatch (1D profile -> scalars, 3D grid -> 2D fields) and optional
xarray metadata preservation.

Input convention (same as the DCAPE backend):

* ``pressure``    in hPa
* ``temperature`` in Celsius
* ``dewpoint``    in Celsius

Outputs:

* ``cape`` / ``cin``  in J kg^-1 (CIN is reported <= 0, matching metpy)
* ``lfc_p`` / ``el_p`` in hPa
* parcel profile temperatures in Celsius

The parcel is a surface-based parcel: dry adiabatic ascent to the
Bolton-approximation LCL, then a fixed-step RK4 moist pseudo-adiabat.
CAPE/CIN follow metpy's convention (``which_lfc='bottom'``,
``which_el='top'``), integrated against ln(p) with zero crossings
inserted by log-pressure linear interpolation.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np
import xarray as xr

from skyborn._units import attach_pint_units, normalize_input, normalize_scalar

__all__ = [
    "calculate_cape_cin",
    "cape_profile",
    "cape_grid",
    "calculate_parcel_profile",
    "parcel_profile",
    "parcel_profile_grid",
    "calculate_most_unstable_parcel",
    "most_unstable_parcel",
    "most_unstable_parcel_grid",
    "calculate_most_unstable_cape_cin",
    "most_unstable_cape_cin",
    "most_unstable_cape_cin_grid",
]

_BACKEND = import_module("skybornbackend.calc.cape.cape_core")

_CAPE_RESULT_UNITS = ("J / kg", "J / kg", "hPa", "hPa")
_CAPE_RESULT_ATTRS = (
    {"units": "J kg-1", "long_name": "CAPE"},
    {"units": "J kg-1", "long_name": "CIN"},
    {"units": "hPa", "long_name": "LFC pressure"},
    {"units": "hPa", "long_name": "EL pressure"},
)
_MUP_RESULT_UNITS = ("hPa", "degC", "degC")
_MUP_RESULT_ATTRS = (
    {"units": "hPa", "long_name": "most unstable parcel pressure"},
    {"units": "degree_Celsius", "long_name": "most unstable parcel temperature"},
    {"units": "degree_Celsius", "long_name": "most unstable parcel dewpoint"},
)


def _as_numpy(values):
    """Extract a NumPy array from xarray-like or array-like inputs."""
    return getattr(values, "values", values)


def _normalize_cape_inputs(pressure, temperature, dewpoint, depth=None):
    """Normalize CAPE/parcel inputs to canonical (hPa, degC, degC[, hPa])."""
    p_norm = normalize_input(pressure, "hPa", name="pressure")
    t_norm = normalize_input(temperature, "degC", name="temperature")
    td_norm = normalize_input(dewpoint, "degC", name="dewpoint")
    any_pint = p_norm.was_pint or t_norm.was_pint or td_norm.was_pint
    if depth is None:
        return p_norm.value, t_norm.value, td_norm.value, any_pint
    depth_val, depth_pint = normalize_scalar(depth, "hPa", name="depth")
    return p_norm.value, t_norm.value, td_norm.value, depth_val, any_pint or depth_pint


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


def _wrap_xarray_result(
    pressure: xr.DataArray,
    values: np.ndarray,
    *,
    attrs: dict[str, str] | None = None,
) -> xr.DataArray:
    """Preserve xarray metadata for a 2D CAPE result field."""
    dims = list(pressure.dims[-2:])
    coords = {}
    for dim in dims:
        if dim in pressure.coords:
            coords[dim] = pressure.coords[dim]
    return xr.DataArray(
        values,
        dims=dims or ["y", "x"],
        coords=coords,
        attrs=attrs or {"units": "J kg-1", "long_name": "CAPE/CIN"},
    )


def _wrap_xarray_3d(
    pressure: xr.DataArray,
    values: np.ndarray,
    *,
    attrs: dict[str, str] | None = None,
) -> xr.DataArray:
    """Preserve xarray metadata for a 3D parcel-profile field."""
    dims = list(pressure.dims)
    coords = {}
    for dim in dims:
        if dim in pressure.coords:
            coords[dim] = pressure.coords[dim]
    return xr.DataArray(
        values,
        dims=dims,
        coords=coords,
        attrs=attrs or {"units": "degree_Celsius", "long_name": "parcel temperature"},
    )


def cape_profile(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute (cape, cin, lfc_p, el_p) for a single vertical profile.

    Returns four Python floats (or Pint Quantities for Pint inputs): CAPE
    (J/kg), CIN (J/kg, <= 0), LFC pressure (hPa), and EL pressure (hPa).
    Missing levels return NaN.
    """
    p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint
    )
    p = np.asarray(_as_numpy(p_in), dtype=np.float64)
    t = np.asarray(_as_numpy(t_in), dtype=np.float64)
    td = np.asarray(_as_numpy(td_in), dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"pressure must be 1D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    out = tuple(
        float(v)
        for v in _BACKEND.cape_profile(
            np.ascontiguousarray(p),
            np.ascontiguousarray(t),
            np.ascontiguousarray(td),
        )
    )
    if any_pint:
        return tuple(
            attach_pint_units(val, unit) for val, unit in zip(out, _CAPE_RESULT_UNITS)
        )
    return out


def cape_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute (cape, cin, lfc_p, el_p) for a 3D grid of vertical profiles.

    Expects (level, lat, lon) layout; returns four 2D (lat, lon) arrays.
    """
    p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint
    )
    p = _as_grid_float_array(p_in, allow_f32_broadcast=True)
    t = _as_grid_float_array(t_in)
    td = _as_grid_float_array(td_in)
    if p.ndim != 3:
        raise ValueError(f"pressure must be 3D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    out = tuple(
        np.asarray(arr, dtype=np.float64)
        for arr in _BACKEND.cape_grid(
            _pack_if_noncontiguous(p, allow_broadcast_1d=True),
            _pack_if_noncontiguous(t),
            _pack_if_noncontiguous(td),
        )
    )
    if any_pint:
        return tuple(
            attach_pint_units(arr, unit) for arr, unit in zip(out, _CAPE_RESULT_UNITS)
        )
    return out


def parcel_profile(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute the surface-based parcel temperature profile (Celsius)."""
    p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint
    )
    p = np.asarray(_as_numpy(p_in), dtype=np.float64)
    t = np.asarray(_as_numpy(t_in), dtype=np.float64)
    td = np.asarray(_as_numpy(td_in), dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"pressure must be 1D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    out = np.asarray(
        _BACKEND.parcel_profile(
            np.ascontiguousarray(p),
            np.ascontiguousarray(t),
            np.ascontiguousarray(td),
        ),
        dtype=np.float64,
    )
    if any_pint:
        return attach_pint_units(out, "degC")
    return out


def parcel_profile_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute parcel temperature profiles for a 3D grid (level, lat, lon)."""
    p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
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
        _BACKEND.parcel_profile_grid(
            _pack_if_noncontiguous(p, allow_broadcast_1d=True),
            _pack_if_noncontiguous(t),
            _pack_if_noncontiguous(td),
        ),
        dtype=np.float64,
    )
    if any_pint:
        return attach_pint_units(out, "degC")
    return out


def calculate_cape_cin(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute surface-based CAPE and CIN.

    Parameters
    ----------
    pressure : np.ndarray or xr.DataArray
        Pressure (assumed hPa when unitless; Pa/hPa/mb/Pint converted automatically).
        Either 1D (level,) for a single profile, or 3D (level, lat, lon) for a spatial grid.
    temperature : np.ndarray or xr.DataArray
        Temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        same shape as ``pressure``.
    dewpoint : np.ndarray or xr.DataArray
        Dewpoint temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        same shape as ``pressure``.

    Returns
    -------
    tuple of (cape, cin, lfc_p, el_p)
        For 1D input: four floats (cape and cin in J/kg, lfc_p and el_p
        in hPa). For 3D input: four 2D arrays (lat, lon), wrapped as
        ``xr.DataArray`` when the input is an xarray object.
    """
    p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint
    )
    p = _as_numpy(p_in)
    t = _as_numpy(t_in)
    td = _as_numpy(td_in)
    is_xarray = hasattr(pressure, "attrs")

    if np.ndim(p) == 1:
        out = cape_profile(p, t, td)
        if any_pint:
            return tuple(
                attach_pint_units(val, unit)
                for val, unit in zip(out, _CAPE_RESULT_UNITS)
            )
        return out

    if np.ndim(p) == 3:
        out = cape_grid(p, t, td)
        if is_xarray:
            out = tuple(
                _wrap_xarray_result(pressure, arr, attrs=attrs)
                for arr, attrs in zip(out, _CAPE_RESULT_ATTRS)
            )
        if any_pint:
            out = tuple(
                attach_pint_units(item, unit)
                for item, unit in zip(out, _CAPE_RESULT_UNITS)
            )
        return out

    raise ValueError(f"pressure must be 1D or 3D, got shape {np.shape(p)}")


def calculate_parcel_profile(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute the surface-based parcel temperature profile.

    For 1D input returns a 1D array (Celsius); for 3D input returns a
    3D array (level, lat, lon), wrapped as ``xr.DataArray`` when the
    input is an xarray object.
    """
    p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint
    )
    p = _as_numpy(p_in)
    t = _as_numpy(t_in)
    td = _as_numpy(td_in)
    is_xarray = hasattr(pressure, "attrs")

    if np.ndim(p) == 1:
        out = parcel_profile(p, t, td)
        return attach_pint_units(out, "degC") if any_pint else out

    if np.ndim(p) == 3:
        out = parcel_profile_grid(p, t, td)
        if is_xarray:
            out = _wrap_xarray_3d(pressure, out)
        return attach_pint_units(out, "degC") if any_pint else out

    raise ValueError(f"pressure must be 1D or 3D, got shape {np.shape(p)}")


# ---------------------------------------------------------------------------
# Most unstable parcel
# ---------------------------------------------------------------------------
def most_unstable_parcel(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Find the most unstable parcel (maximum theta-e) within the bottom layer.

    Returns ``(mup_p, mup_t, mup_td, mup_idx)`` for a single profile:
    pressure (hPa), temperature (Celsius), dewpoint (Celsius) of the most
    unstable level, and its 0-based index within the cleaned (NaN-free,
    pressure-decreasing) profile. ``depth`` is the layer depth in hPa,
    matching metpy's default of 300 hPa.
    """
    p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint, depth
    )
    p = np.asarray(_as_numpy(p_in), dtype=np.float64)
    t = np.asarray(_as_numpy(t_in), dtype=np.float64)
    td = np.asarray(_as_numpy(td_in), dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"pressure must be 1D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    out = tuple(
        _BACKEND.most_unstable_parcel(
            np.ascontiguousarray(p),
            np.ascontiguousarray(t),
            np.ascontiguousarray(td),
            float(depth_val),
        )
    )
    if any_pint:
        return tuple(
            attach_pint_units(val, unit)
            for val, unit in zip(out[:3], _MUP_RESULT_UNITS)
        ) + (out[3],)
    return out


def most_unstable_parcel_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Most unstable parcel for every column of a 3D (level, lat, lon) grid.

    Returns four 3D arrays: most-unstable pressure, temperature, dewpoint,
    and level index (NaN / -1 where no unstable level exists). Only the
    level selected for each column is populated; other levels are NaN.
    """
    p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint, depth
    )
    p = _as_grid_float_array(p_in, allow_f32_broadcast=True)
    t = _as_grid_float_array(t_in)
    td = _as_grid_float_array(td_in)
    if p.ndim != 3:
        raise ValueError(f"pressure must be 3D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    out = tuple(
        np.asarray(arr)
        for arr in _BACKEND.most_unstable_parcel_grid(
            _pack_if_noncontiguous(p, allow_broadcast_1d=True),
            _pack_if_noncontiguous(t),
            _pack_if_noncontiguous(td),
            float(depth_val),
        )
    )
    if any_pint:
        return tuple(
            attach_pint_units(arr, unit)
            for arr, unit in zip(out[:3], _MUP_RESULT_UNITS)
        ) + (out[3],)
    return out


def most_unstable_cape_cin(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Most unstable CAPE/CIN for a single profile (parcel from the max-theta-e level)."""
    p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint, depth
    )
    p = np.asarray(_as_numpy(p_in), dtype=np.float64)
    t = np.asarray(_as_numpy(t_in), dtype=np.float64)
    td = np.asarray(_as_numpy(td_in), dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"pressure must be 1D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    out = tuple(
        float(v)
        for v in _BACKEND.mucape_profile(
            np.ascontiguousarray(p),
            np.ascontiguousarray(t),
            np.ascontiguousarray(td),
            float(depth_val),
        )
    )
    if any_pint:
        return tuple(
            attach_pint_units(val, unit) for val, unit in zip(out, _CAPE_RESULT_UNITS)
        )
    return out


def most_unstable_cape_cin_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Most unstable CAPE/CIN for a 3D grid; returns four 2D (lat, lon) arrays."""
    p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint, depth
    )
    p = _as_grid_float_array(p_in, allow_f32_broadcast=True)
    t = _as_grid_float_array(t_in)
    td = _as_grid_float_array(td_in)
    if p.ndim != 3:
        raise ValueError(f"pressure must be 3D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    out = tuple(
        np.asarray(arr, dtype=np.float64)
        for arr in _BACKEND.mucape_grid(
            _pack_if_noncontiguous(p, allow_broadcast_1d=True),
            _pack_if_noncontiguous(t),
            _pack_if_noncontiguous(td),
            float(depth_val),
        )
    )
    if any_pint:
        return tuple(
            attach_pint_units(arr, unit) for arr, unit in zip(out, _CAPE_RESULT_UNITS)
        )
    return out


def calculate_most_unstable_parcel(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Compute the most unstable parcel for 1D or 3D input.

    For 1D input returns ``(mup_p, mup_t, mup_td, mup_idx)`` floats. For 3D
    input returns four 3D arrays, wrapped as ``xr.DataArray`` when the input
    is an xarray object.
    """
    p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint, depth
    )
    p = _as_numpy(p_in)
    t = _as_numpy(t_in)
    td = _as_numpy(td_in)
    is_xarray = hasattr(pressure, "attrs")

    if np.ndim(p) == 1:
        out = most_unstable_parcel(p, t, td, depth_val)
        if any_pint:
            return tuple(
                attach_pint_units(val, unit)
                for val, unit in zip(out[:3], _MUP_RESULT_UNITS)
            ) + (out[3],)
        return out

    if np.ndim(p) == 3:
        out = most_unstable_parcel_grid(p, t, td, depth_val)
        if is_xarray:
            out = tuple(
                _wrap_xarray_3d(pressure, arr, attrs=attrs)
                for arr, attrs in zip(out[:3], _MUP_RESULT_ATTRS)
            ) + (out[3],)
        if any_pint:
            out = tuple(
                attach_pint_units(item, unit)
                for item, unit in zip(out[:3], _MUP_RESULT_UNITS)
            ) + (out[3],)
        return out

    raise ValueError(f"pressure must be 1D or 3D, got shape {np.shape(p)}")


def calculate_most_unstable_cape_cin(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Compute most unstable CAPE/CIN for 1D or 3D input.

    For 1D input returns ``(mucape, mucin, mulfc_p, muel_p)`` floats. For 3D
    input returns four 2D arrays (lat, lon), wrapped as ``xr.DataArray`` when
    the input is an xarray object.
    """
    p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint, depth
    )
    p = _as_numpy(p_in)
    t = _as_numpy(t_in)
    td = _as_numpy(td_in)
    is_xarray = hasattr(pressure, "attrs")

    if np.ndim(p) == 1:
        out = most_unstable_cape_cin(p, t, td, depth_val)
        if any_pint:
            return tuple(
                attach_pint_units(val, unit)
                for val, unit in zip(out, _CAPE_RESULT_UNITS)
            )
        return out

    if np.ndim(p) == 3:
        out = most_unstable_cape_cin_grid(p, t, td, depth_val)
        if is_xarray:
            out = tuple(
                _wrap_xarray_result(pressure, arr, attrs=attrs)
                for arr, attrs in zip(out, _CAPE_RESULT_ATTRS)
            )
        if any_pint:
            out = tuple(
                attach_pint_units(item, unit)
                for item, unit in zip(out, _CAPE_RESULT_UNITS)
            )
        return out

    raise ValueError(f"pressure must be 1D or 3D, got shape {np.shape(p)}")
