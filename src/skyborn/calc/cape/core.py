"""CAPE/CIN calculations backed by the compiled Rust extension.

This module mirrors the ``skyborn.calc.dcape`` layout: a compiled backend
handles the per-profile numerics, while this Python layer handles shape
dispatch (1D profile -> scalars, 3D grid -> 2D fields, including 1D shared
pressure coordinates broadcast zero-copy over 3D grids) and optional xarray
metadata preservation.

Input convention (same as the DCAPE backend):

* ``pressure``    in hPa
* ``temperature`` in Celsius
* ``dewpoint``    in Celsius

Outputs:

* ``cape`` / ``cin``  in J kg^-1 (CIN is reported <= 0, matching metpy)
* ``lfc_p`` / ``el_p`` in hPa
* parcel profile temperatures in Celsius

Surface-based, most-unstable, and mixed-layer parcels use dry adiabatic ascent
to the Bolton-approximation LCL, then a fixed-step RK4 moist pseudo-adiabat.
CAPE/CIN follow metpy's convention (``which_lfc='bottom'``,
``which_el='top'``), integrated against ln(p) with zero crossings inserted by
log-pressure linear interpolation.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

import numpy as np
import xarray as xr

from skyborn._units import attach_pint_units, normalize_input, normalize_scalar
from skyborn.calc._convective_helpers import (
    _as_grid_float_array,
    _as_numpy,
    _broadcast_vertical_coord,
    _flatten_grid_nd,
    _pack_if_noncontiguous,
    _select_xarray_template,
    _unflatten_profile_nd,
    _unflatten_surface_nd,
    _validate_convective_xarray_inputs,
    _wrap_xarray_nd,
    _wrap_xarray_result,
)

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
    "calculate_mixed_layer_cape_cin",
    "mixed_layer_cape_cin",
    "mixed_layer_cape_cin_grid",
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


def _prep_profile_arrays(pressure, temperature, dewpoint, depth=None):
    """Validate and pack 1D profile arrays for the compiled CAPE backend."""
    if depth is None:
        p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
            pressure, temperature, dewpoint
        )
        depth_val = None
    else:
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
    return (
        np.ascontiguousarray(p),
        np.ascontiguousarray(t),
        np.ascontiguousarray(td),
        depth_val,
        any_pint,
    )


def _prep_grid_arrays(pressure, temperature, dewpoint, depth=None):
    """Validate, broadcast 1D pressure if needed, and pack 3D grid arrays."""
    if depth is None:
        p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
            pressure, temperature, dewpoint
        )
        depth_val = None
    else:
        p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
            pressure, temperature, dewpoint, depth
        )
    p = _as_grid_float_array(p_in, allow_f32_broadcast=True)
    t = _as_grid_float_array(t_in)
    td = _as_grid_float_array(td_in)
    if p.ndim == 1 and t.ndim == 3:
        p = _broadcast_vertical_coord(p, t.shape, name="pressure")
    if p.ndim != 3:
        raise ValueError(f"pressure must be 3D, got shape {p.shape}")
    if t.shape != p.shape or td.shape != p.shape:
        raise ValueError("pressure, temperature, and dewpoint must share a shape")
    return (
        _pack_if_noncontiguous(p, allow_broadcast_1d=True),
        _pack_if_noncontiguous(t),
        _pack_if_noncontiguous(td),
        depth_val,
        any_pint,
    )


def _attach_tuple_units(
    values: tuple[Any, ...], units: tuple[str, ...], *, raw_tail: int = 0
) -> tuple[Any, ...]:
    """Attach Pint units to leading elements of a result tuple."""
    head_len = len(values) - raw_tail
    head = tuple(
        attach_pint_units(val, unit) for val, unit in zip(values[:head_len], units)
    )
    return head + values[head_len:] if raw_tail else head


def _wrap_xarray_3d(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    attrs: dict[str, str] | None = None,
) -> xr.DataArray:
    """Preserve xarray metadata for a 3D+ parcel-profile field."""
    return _wrap_xarray_nd(
        template,
        values,
        attrs=attrs or {"units": "degree_Celsius", "long_name": "parcel temperature"},
    )


def _dispatch_cape_tuple(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    *,
    profile_fn: Callable[..., tuple[Any, ...]],
    grid_fn: Callable[..., tuple[Any, ...]],
    units: tuple[str, ...],
    attrs: tuple[dict[str, str], ...],
    depth: float | None = None,
    wrap_3d: bool = False,
    raw_tail: int = 0,
):
    """Shared 1D/3D dispatcher for tuple-returning CAPE and parcel diagnostics."""
    if depth is None:
        p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
            pressure, temperature, dewpoint
        )
        extra: tuple[Any, ...] = ()
    else:
        p_in, t_in, td_in, depth_val, any_pint = _normalize_cape_inputs(
            pressure, temperature, dewpoint, depth
        )
        extra = (depth_val,)

    is_xarray = _validate_convective_xarray_inputs(
        profile_fn.__name__,
        {"pressure": pressure, "temperature": temperature, "dewpoint": dewpoint},
        allow_1d_numpy_coords=("pressure",),
    )
    p = np.asarray(_as_numpy(p_in))
    t = np.asarray(_as_numpy(t_in))
    td = np.asarray(_as_numpy(td_in))

    if t.ndim == 1:
        out = profile_fn(p, t, td, *extra)
        return _attach_tuple_units(out, units, raw_tail=raw_tail) if any_pint else out

    if t.ndim >= 3:
        if td.shape != t.shape:
            raise ValueError("pressure, temperature, and dewpoint must share a shape")
        if p.ndim == 1:
            lead_shape, core_shape, (t3, td3) = _flatten_grid_nd(t, td)
            p3 = p
        elif p.shape == t.shape:
            lead_shape, core_shape, (p3, t3, td3) = _flatten_grid_nd(p, t, td)
        else:
            raise ValueError("pressure, temperature, and dewpoint must share a shape")
        raw_out = grid_fn(p3, t3, td3, *extra)
        if lead_shape:
            if wrap_3d:
                out = tuple(
                    _unflatten_profile_nd(arr, lead_shape, core_shape)
                    for arr in raw_out
                )
            else:
                spatial_shape = (core_shape[1], core_shape[2])
                out = tuple(
                    _unflatten_surface_nd(arr, lead_shape, spatial_shape)
                    for arr in raw_out
                )
        else:
            out = raw_out
        if is_xarray:
            template = _select_xarray_template(temperature, pressure, dewpoint)
            if template is not None:
                head_len = len(out) - raw_tail
                wrapper = _wrap_xarray_3d if wrap_3d else _wrap_xarray_result
                wrapped = tuple(
                    wrapper(template, arr, attrs=item_attrs)
                    for arr, item_attrs in zip(out[:head_len], attrs)
                )
                out = wrapped + out[head_len:] if raw_tail else wrapped
        return _attach_tuple_units(out, units, raw_tail=raw_tail) if any_pint else out

    if p.ndim not in (1,) and p.ndim < 3:
        raise ValueError(f"pressure must be 1D or 3D+, got shape {np.shape(p)}")
    raise ValueError(f"temperature must be 1D or 3D+, got shape {np.shape(t)}")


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
    p, t, td, _, any_pint = _prep_profile_arrays(pressure, temperature, dewpoint)
    out = tuple(float(v) for v in _BACKEND.cape_profile(p, t, td))
    return _attach_tuple_units(out, _CAPE_RESULT_UNITS) if any_pint else out


def cape_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute (cape, cin, lfc_p, el_p) for a 3D grid of vertical profiles.

    Expects (level, lat, lon) layout (or 1D (level,) pressure with 3D
    temperature and dewpoint); returns four 2D (lat, lon) arrays.
    """
    p, t, td, _, any_pint = _prep_grid_arrays(pressure, temperature, dewpoint)
    out = tuple(
        np.asarray(arr, dtype=np.float64) for arr in _BACKEND.cape_grid(p, t, td)
    )
    return _attach_tuple_units(out, _CAPE_RESULT_UNITS) if any_pint else out


def parcel_profile(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute the surface-based parcel temperature profile (Celsius)."""
    p, t, td, _, any_pint = _prep_profile_arrays(pressure, temperature, dewpoint)
    out = np.asarray(_BACKEND.parcel_profile(p, t, td), dtype=np.float64)
    return attach_pint_units(out, "degC") if any_pint else out


def parcel_profile_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute parcel temperature profiles for a 3D grid (level, lat, lon)."""
    p, t, td, _, any_pint = _prep_grid_arrays(pressure, temperature, dewpoint)
    out = np.asarray(_BACKEND.parcel_profile_grid(p, t, td), dtype=np.float64)
    return attach_pint_units(out, "degC") if any_pint else out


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
        Either 1D (level,) for a single profile or shared isobaric levels on a 3D
        grid, or 3D (level, lat, lon) for a spatial grid.
    temperature : np.ndarray or xr.DataArray
        Temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        either 1D (level,) or 3D (level, lat, lon).
    dewpoint : np.ndarray or xr.DataArray
        Dewpoint temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        same shape as ``temperature``.

    Returns
    -------
    tuple of (cape, cin, lfc_p, el_p)
        For 1D input: four floats (cape and cin in J/kg, lfc_p and el_p
        in hPa). For 3D input: four 2D arrays (lat, lon), wrapped as
        ``xr.DataArray`` when given xarray input.
    """
    return _dispatch_cape_tuple(
        pressure,
        temperature,
        dewpoint,
        profile_fn=cape_profile,
        grid_fn=cape_grid,
        units=_CAPE_RESULT_UNITS,
        attrs=_CAPE_RESULT_ATTRS,
    )


def calculate_parcel_profile(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
):
    """Compute the surface-based parcel temperature profile.

    For 1D input returns a 1D array (Celsius); for 3D+ input ``(..., level, lat, lon)``
    returns an array of matching shape, wrapped as ``xr.DataArray`` when given
    xarray input. Accepts a 1D (level,) ``pressure`` coordinate with 3D+
    ``temperature`` and ``dewpoint``.
    """
    p_in, t_in, td_in, any_pint = _normalize_cape_inputs(
        pressure, temperature, dewpoint
    )
    is_xarray = _validate_convective_xarray_inputs(
        "calculate_parcel_profile",
        {"pressure": pressure, "temperature": temperature, "dewpoint": dewpoint},
        allow_1d_numpy_coords=("pressure",),
    )
    p = np.asarray(_as_numpy(p_in))
    t = np.asarray(_as_numpy(t_in))
    td = np.asarray(_as_numpy(td_in))

    if t.ndim == 1:
        out = parcel_profile(p, t, td)
        return attach_pint_units(out, "degC") if any_pint else out

    if t.ndim >= 3:
        if td.shape != t.shape:
            raise ValueError("pressure, temperature, and dewpoint must share a shape")
        if p.ndim == 1:
            lead_shape, core_shape, (t3, td3) = _flatten_grid_nd(t, td)
            p3 = p
        elif p.shape == t.shape:
            lead_shape, core_shape, (p3, t3, td3) = _flatten_grid_nd(p, t, td)
        else:
            raise ValueError("pressure, temperature, and dewpoint must share a shape")
        out = _unflatten_profile_nd(
            parcel_profile_grid(p3, t3, td3), lead_shape, core_shape
        )
        if is_xarray:
            template = _select_xarray_template(temperature, pressure, dewpoint)
            if template is not None:
                out = _wrap_xarray_3d(template, out)
        return attach_pint_units(out, "degC") if any_pint else out

    if p.ndim not in (1,) and p.ndim < 3:
        raise ValueError(f"pressure must be 1D or 3D+, got shape {np.shape(p)}")
    raise ValueError(f"temperature must be 1D or 3D+, got shape {np.shape(t)}")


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
    p, t, td, depth_val, any_pint = _prep_profile_arrays(
        pressure, temperature, dewpoint, depth
    )
    out = tuple(_BACKEND.most_unstable_parcel(p, t, td, float(depth_val)))
    return _attach_tuple_units(out, _MUP_RESULT_UNITS, raw_tail=1) if any_pint else out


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
    p, t, td, depth_val, any_pint = _prep_grid_arrays(
        pressure, temperature, dewpoint, depth
    )
    out = tuple(
        np.asarray(arr)
        for arr in _BACKEND.most_unstable_parcel_grid(p, t, td, float(depth_val))
    )
    return _attach_tuple_units(out, _MUP_RESULT_UNITS, raw_tail=1) if any_pint else out


def most_unstable_cape_cin(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Most unstable CAPE/CIN for a single profile (parcel from the max-theta-e level)."""
    p, t, td, depth_val, any_pint = _prep_profile_arrays(
        pressure, temperature, dewpoint, depth
    )
    out = tuple(float(v) for v in _BACKEND.mucape_profile(p, t, td, float(depth_val)))
    return _attach_tuple_units(out, _CAPE_RESULT_UNITS) if any_pint else out


def most_unstable_cape_cin_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Most unstable CAPE/CIN for a 3D grid; returns four 2D (lat, lon) arrays."""
    p, t, td, depth_val, any_pint = _prep_grid_arrays(
        pressure, temperature, dewpoint, depth
    )
    out = tuple(
        np.asarray(arr, dtype=np.float64)
        for arr in _BACKEND.mucape_grid(p, t, td, float(depth_val))
    )
    return _attach_tuple_units(out, _CAPE_RESULT_UNITS) if any_pint else out


def calculate_most_unstable_parcel(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Compute the most unstable parcel for 1D or 3D input.

    For 1D input returns ``(mup_p, mup_t, mup_td, mup_idx)`` floats. For 3D
    input returns four 3D arrays, wrapped as ``xr.DataArray`` when given
    xarray input.
    """
    return _dispatch_cape_tuple(
        pressure,
        temperature,
        dewpoint,
        profile_fn=most_unstable_parcel,
        grid_fn=most_unstable_parcel_grid,
        units=_MUP_RESULT_UNITS,
        attrs=_MUP_RESULT_ATTRS,
        depth=depth,
        wrap_3d=True,
        raw_tail=1,
    )


def calculate_most_unstable_cape_cin(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 300.0,
):
    """Compute most unstable CAPE/CIN for 1D or 3D+ input.

    Parameters
    ----------
    pressure : np.ndarray or xr.DataArray
        Pressure (assumed hPa when unitless; Pa/hPa/mb/Pint converted automatically).
        Either 1D ``(level,)`` for a single profile or 3D+ ``(..., level, lat, lon)``
        for a grid.
    temperature : np.ndarray or xr.DataArray
        Temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        same shape as ``pressure``.
    dewpoint : np.ndarray or xr.DataArray
        Dewpoint temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        same shape as ``pressure``.
    depth : float, default 300.0
        Bottom layer depth in hPa searched for the parcel with maximum equivalent
        potential temperature (theta-e).

    Returns
    -------
    tuple of (mucape, mucin, mulfc_p, muel_p)
        For 1D input: four floats (MUCAPE and MUCIN in J/kg, MULFC and MUEL
        pressure in hPa). For 3D+ input: four ``(..., lat, lon)`` arrays, wrapped
        as ``xr.DataArray`` when the input is an xarray object.
    """
    return _dispatch_cape_tuple(
        pressure,
        temperature,
        dewpoint,
        profile_fn=most_unstable_cape_cin,
        grid_fn=most_unstable_cape_cin_grid,
        units=_CAPE_RESULT_UNITS,
        attrs=_CAPE_RESULT_ATTRS,
        depth=depth,
    )


# ---------------------------------------------------------------------------
# Mixed-layer CAPE/CIN
# ---------------------------------------------------------------------------
def _mlcape_profile_fallback(
    p: np.ndarray, t: np.ndarray, td: np.ndarray, depth_hpa: float
) -> tuple[float, float, float, float]:
    """Fallback MLCAPE/MLCIN using existing _BACKEND.cape_profile for older backends."""
    nan_res = (float("nan"), float("nan"), float("nan"), float("nan"))
    if not np.isfinite(depth_hpa) or depth_hpa <= 0.0:
        return nan_res
    p64 = np.asarray(p, dtype=np.float64)
    t64 = np.asarray(t, dtype=np.float64)
    td64 = np.asarray(td, dtype=np.float64)
    mask = np.isfinite(p64) & np.isfinite(t64) & np.isfinite(td64) & (p64 > 0.0)
    if int(np.count_nonzero(mask)) < 2:
        return nan_res
    order = np.argsort(-p64[mask], kind="mergesort")
    pf = p64[mask][order]
    tf = t64[mask][order]
    tdf = td64[mask][order]
    p_bot = float(pf[0])
    p_top = p_bot - depth_hpa
    if p_top <= 0.0 or p_top < float(pf[-1]) - max(1.0e-5 * abs(p_top), 1.0e-8):
        return nan_res

    kappa = 287.05 / 1004.0
    eps = 0.622
    ln_p = np.log(pf)
    theta = (tf + 273.15) * (1000.0 / pf) ** kappa
    es = 6.112 * np.exp(17.67 * tdf / (tdf + 243.5))
    e_clamped = np.clip(es, 1.0e-10, 0.99 * pf)
    mixr = eps * e_clamped / (pf - e_clamped)

    tol = max(1.0e-5 * abs(p_top), 1.0e-8)
    in_layer = pf >= p_top - tol
    layer_p = list(pf[in_layer])
    layer_th = list(theta[in_layer])
    layer_r = list(mixr[in_layer])
    if layer_p[-1] > p_top + tol:
        idx = int(np.count_nonzero(in_layer))
        dlnp = float(ln_p[idx] - ln_p[idx - 1])
        w = (
            (float(np.log(p_top)) - float(ln_p[idx - 1])) / dlnp
            if abs(dlnp) > 1.0e-15
            else 0.0
        )
        layer_p.append(p_top)
        layer_th.append(float(theta[idx - 1] + w * (theta[idx] - theta[idx - 1])))
        layer_r.append(float(mixr[idx - 1] + w * (mixr[idx] - mixr[idx - 1])))

    lp = np.asarray(layer_p, dtype=np.float64)
    lth = np.asarray(layer_th, dtype=np.float64)
    lr = np.asarray(layer_r, dtype=np.float64)
    span = float(lp[-1] - lp[0])
    if abs(span) <= 1.0e-15:
        return nan_res
    dp = np.diff(lp)
    th_mean = float(np.sum(0.5 * (lth[:-1] + lth[1:]) * dp) / span)
    r_mean = float(np.sum(0.5 * (lr[:-1] + lr[1:]) * dp) / span)

    parcel_t = th_mean * (p_bot / 1000.0) ** kappa - 273.15
    e_parcel = p_bot * r_mean / (eps + r_mean)
    if not np.isfinite(e_parcel) or e_parcel <= 0.0:
        return nan_res
    ln_ratio = float(np.log(e_parcel / 6.112))
    denom = 17.67 - ln_ratio
    if abs(denom) <= 1.0e-12:
        return nan_res
    parcel_td = 243.5 * ln_ratio / denom
    if not (np.isfinite(parcel_t) and np.isfinite(parcel_td)):
        return nan_res

    above = pf < p_top - tol
    p_red = np.concatenate(([p_bot], pf[above]))
    t_red = np.concatenate(([parcel_t], tf[above]))
    td_red = np.concatenate(([parcel_td], tdf[above]))
    if p_red.size < 2:
        return nan_res
    raw = _BACKEND.cape_profile(
        np.ascontiguousarray(p_red, dtype=np.float64),
        np.ascontiguousarray(t_red, dtype=np.float64),
        np.ascontiguousarray(td_red, dtype=np.float64),
    )
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _mlcape_grid_fallback(
    p: np.ndarray, t: np.ndarray, td: np.ndarray, depth_hpa: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Grid fallback for MLCAPE/MLCIN when backend lacks mlcape_grid."""
    _, nlat, nlon = t.shape
    cape = np.empty((nlat, nlon), dtype=np.float64)
    cin = np.empty((nlat, nlon), dtype=np.float64)
    lfc = np.empty((nlat, nlon), dtype=np.float64)
    el = np.empty((nlat, nlon), dtype=np.float64)
    for i in range(nlat):
        for j in range(nlon):
            c, ci, lf, e = _mlcape_profile_fallback(
                p[:, i, j], t[:, i, j], td[:, i, j], depth_hpa
            )
            cape[i, j] = c
            cin[i, j] = ci
            lfc[i, j] = lf
            el[i, j] = e
    return cape, cin, lfc, el


def mixed_layer_cape_cin(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 100.0,
):
    """Compute mixed-layer CAPE/CIN for a single profile.

    Averages potential temperature and mixing ratio over the lowest ``depth``
    hPa (default 100 hPa, matching MetPy ``mixed_layer_cape_cin``), replaces
    levels within the mixed layer with the mixed parcel, and returns
    ``(mlcape, mlcin, mllfc_p, mlel_p)``.
    """
    p, t, td, depth_val, any_pint = _prep_profile_arrays(
        pressure, temperature, dewpoint, depth
    )
    mlcape_fn = getattr(_BACKEND, "mlcape_profile", None)
    if mlcape_fn is not None:
        out = tuple(float(v) for v in mlcape_fn(p, t, td, float(depth_val)))
    else:
        out = _mlcape_profile_fallback(p, t, td, float(depth_val))
    return _attach_tuple_units(out, _CAPE_RESULT_UNITS) if any_pint else out


def mixed_layer_cape_cin_grid(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 100.0,
):
    """Compute mixed-layer CAPE/CIN for a 3D grid; returns four 2D (lat, lon) arrays."""
    p, t, td, depth_val, any_pint = _prep_grid_arrays(
        pressure, temperature, dewpoint, depth
    )
    mlcape_grid_fn = getattr(_BACKEND, "mlcape_grid", None)
    if mlcape_grid_fn is not None:
        out = tuple(
            np.asarray(arr, dtype=np.float64)
            for arr in mlcape_grid_fn(p, t, td, float(depth_val))
        )
    else:
        out = _mlcape_grid_fallback(p, t, td, float(depth_val))
    return _attach_tuple_units(out, _CAPE_RESULT_UNITS) if any_pint else out


def calculate_mixed_layer_cape_cin(
    pressure: np.ndarray | xr.DataArray,
    temperature: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
    depth: float = 100.0,
):
    """Compute mixed-layer CAPE and CIN for 1D or 3D input.

    Parameters
    ----------
    pressure : np.ndarray or xr.DataArray
        Pressure (assumed hPa when unitless; Pa/hPa/mb/Pint converted automatically).
        Either 1D (level,) for a single profile or shared isobaric levels on a 3D
        grid, or 3D (level, lat, lon) for a spatial grid.
    temperature : np.ndarray or xr.DataArray
        Temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        either 1D (level,) or 3D (level, lat, lon).
    dewpoint : np.ndarray or xr.DataArray
        Dewpoint temperature (assumed Celsius when unitless; K/degC/Pint converted automatically),
        same shape as ``temperature``.
    depth : float, optional
        Depth of the mixed layer in hPa (assumed hPa when unitless; Pint
        quantities supported; default 100.0).

    Returns
    -------
    tuple of (mlcape, mlcin, mllfc_p, mlel_p)
        For 1D input: four floats (cape and cin in J/kg, lfc_p and el_p
        in hPa). For 3D input: four 2D arrays (lat, lon), wrapped as
        ``xr.DataArray`` when given xarray input.
    """
    return _dispatch_cape_tuple(
        pressure,
        temperature,
        dewpoint,
        profile_fn=mixed_layer_cape_cin,
        grid_fn=mixed_layer_cape_cin_grid,
        units=_CAPE_RESULT_UNITS,
        attrs=_CAPE_RESULT_ATTRS,
        depth=depth,
    )
