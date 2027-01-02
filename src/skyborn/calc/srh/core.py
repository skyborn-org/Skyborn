"""Storm-relative helicity and Bunkers storm motion backed by Rust.

Inputs (plain floats/arrays, all MKS or angle-free):

* ``height`` in meters (converted to AGL internally)
* ``pressure`` in hPa (for Bunkers storm motion)
* ``u``, ``v`` in m/s
* ``depth`` in meters (layer depth, required for SRH)
* ``bottom`` in meters AGL (default 0)
* ``storm_u``, ``storm_v`` in m/s (scalar or 2D ``(lat, lon)`` array for grids;
  default 0)

Outputs:

* SRH (m^2/s^2): positive SRH, negative SRH, and total SRH following MetPy's
  ``storm_relative_helicity``.
* Bunkers storm motion (m/s): ``((rm_u, rm_v), (lm_u, lm_v), (mean_u, mean_v))``
  following MetPy's ``bunkers_storm_motion``.

1D input returns scalar floats; 3D input ``(level, lat, lon)`` (with 1D or 3D
vertical coordinates) returns 2D ``(lat, lon)`` fields, wrapped as xarray
DataArrays when given xarray input.
"""

from __future__ import annotations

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
    _unflatten_surface_nd,
    _validate_convective_xarray_inputs,
    _wrap_xarray_result,
)

__all__ = [
    "calculate_storm_relative_helicity",
    "srh_profile",
    "srh_grid",
    "calculate_bunkers_storm_motion",
    "bunkers_storm_motion",
    "bunkers_storm_motion_grid",
]

_BACKEND = import_module("skybornbackend.calc.srh.srh_core")

_BUNKERS_ATTRS = (
    (
        {"units": "m s-1", "long_name": "Bunkers right-mover storm motion u-component"},
        {"units": "m s-1", "long_name": "Bunkers right-mover storm motion v-component"},
    ),
    (
        {"units": "m s-1", "long_name": "Bunkers left-mover storm motion u-component"},
        {"units": "m s-1", "long_name": "Bunkers left-mover storm motion v-component"},
    ),
    (
        {"units": "m s-1", "long_name": "0-6 km mean wind u-component"},
        {"units": "m s-1", "long_name": "0-6 km mean wind v-component"},
    ),
)


def _normalize_storm_component(
    value: Any, *, name: str
) -> tuple[float | np.ndarray, bool]:
    """Normalize scalar or 2D storm motion component to canonical m/s."""
    if isinstance(value, (int, float, np.number)):
        return float(value), False
    norm = normalize_input(value, "m/s", name=name)
    arr = np.asarray(_as_numpy(norm.value), dtype=np.float64)
    if arr.ndim == 0:
        return float(arr.item()), norm.was_pint
    if arr.ndim == 2:
        return arr, norm.was_pint
    raise ValueError(f"{name} must be a scalar or 2D array, got shape {arr.shape}")


def _normalize_srh_inputs(height, u, v, depth, bottom, storm_u, storm_v):
    """Normalize SRH array and scalar/2D storm-motion inputs to (m, m/s)."""
    h_norm = normalize_input(height, "m", name="height")
    u_norm = normalize_input(u, "m/s", name="u")
    v_norm = normalize_input(v, "m/s", name="v")
    depth_val, depth_pint = normalize_scalar(depth, "m", name="depth")
    bottom_val, bottom_pint = normalize_scalar(bottom, "m", name="bottom")
    su_val, su_pint = _normalize_storm_component(storm_u, name="storm_u")
    sv_val, sv_pint = _normalize_storm_component(storm_v, name="storm_v")
    any_pint = (
        h_norm.was_pint
        or u_norm.was_pint
        or v_norm.was_pint
        or depth_pint
        or bottom_pint
        or su_pint
        or sv_pint
    )
    return (
        h_norm.value,
        u_norm.value,
        v_norm.value,
        depth_val,
        bottom_val,
        su_val,
        sv_val,
        any_pint,
    )


def _prepare_grid_storm_component(
    value: float | np.ndarray, spatial_shape: tuple[int, int], *, name: str
) -> float | np.ndarray:
    """Validate and pack a scalar or 2D storm motion input for srh_grid."""
    if isinstance(value, np.ndarray):
        if value.shape != spatial_shape:
            raise ValueError(
                f"{name} must have shape {spatial_shape}, got {value.shape}"
            )
        return _pack_if_noncontiguous(value)
    return float(value)


def srh_profile(
    height: np.ndarray | xr.DataArray,
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    depth: float,
    bottom: float = 0.0,
    storm_u: float = 0.0,
    storm_v: float = 0.0,
):
    """Compute (positive, negative, total) SRH for a single profile."""
    h_in, u_in, v_in, depth_val, bottom_val, su_val, sv_val, any_pint = (
        _normalize_srh_inputs(height, u, v, depth, bottom, storm_u, storm_v)
    )
    if isinstance(su_val, np.ndarray) or isinstance(sv_val, np.ndarray):
        raise ValueError("storm_u and storm_v must be scalars for 1D profiles")
    h = np.asarray(_as_numpy(h_in), dtype=np.float64)
    ua = np.asarray(_as_numpy(u_in), dtype=np.float64)
    va = np.asarray(_as_numpy(v_in), dtype=np.float64)
    if h.ndim != 1:
        raise ValueError(f"height must be 1D, got shape {h.shape}")
    if ua.shape != h.shape or va.shape != h.shape:
        raise ValueError("height, u, and v must share a shape")
    out = tuple(
        float(x)
        for x in _BACKEND.srh_profile(
            np.ascontiguousarray(h),
            np.ascontiguousarray(ua),
            np.ascontiguousarray(va),
            float(depth_val),
            float(bottom_val),
            float(su_val),
            float(sv_val),
        )
    )
    if any_pint:
        return tuple(attach_pint_units(x, "m**2 / s**2") for x in out)
    return out


def srh_grid(
    height: np.ndarray | xr.DataArray,
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    depth: float,
    bottom: float = 0.0,
    storm_u: float | np.ndarray | xr.DataArray = 0.0,
    storm_v: float | np.ndarray | xr.DataArray = 0.0,
):
    """Compute (positive, negative, total) SRH for a 3D grid of profiles.

    Accepts 1D ``(level,)`` or 3D ``(level, lat, lon)`` ``height`` with 3D
    ``u`` and ``v``, and either scalar or 2D ``(lat, lon)`` ``storm_u`` and
    ``storm_v``.
    """
    h_in, u_in, v_in, depth_val, bottom_val, su_val, sv_val, any_pint = (
        _normalize_srh_inputs(height, u, v, depth, bottom, storm_u, storm_v)
    )
    h = _as_grid_float_array(h_in, allow_f32_broadcast=True)
    ua = _as_grid_float_array(u_in)
    va = _as_grid_float_array(v_in)
    if h.ndim == 1 and ua.ndim == 3:
        h = _broadcast_vertical_coord(h, ua.shape, name="height")
    if h.ndim != 3:
        raise ValueError(f"height must be 3D, got shape {h.shape}")
    if ua.shape != h.shape or va.shape != h.shape:
        raise ValueError("height, u, and v must share a shape")
    spatial_shape = (ua.shape[1], ua.shape[2])
    su_arg = _prepare_grid_storm_component(su_val, spatial_shape, name="storm_u")
    sv_arg = _prepare_grid_storm_component(sv_val, spatial_shape, name="storm_v")
    has_2d_storm = isinstance(su_arg, np.ndarray) or isinstance(sv_arg, np.ndarray)
    try:
        out = tuple(
            np.asarray(arr, dtype=np.float64)
            for arr in _BACKEND.srh_grid(
                _pack_if_noncontiguous(h, allow_broadcast_1d=True),
                _pack_if_noncontiguous(ua),
                _pack_if_noncontiguous(va),
                float(depth_val),
                float(bottom_val),
                su_arg,
                sv_arg,
            )
        )
    except TypeError:
        if not has_2d_storm:
            raise
        nlat, nlon = spatial_shape
        pos = np.empty((nlat, nlon), dtype=np.float64)
        neg = np.empty((nlat, nlon), dtype=np.float64)
        tot = np.empty((nlat, nlon), dtype=np.float64)
        for i in range(nlat):
            for j in range(nlon):
                su_ij = (
                    float(su_arg[i, j]) if isinstance(su_arg, np.ndarray) else su_arg
                )
                sv_ij = (
                    float(sv_arg[i, j]) if isinstance(sv_arg, np.ndarray) else sv_arg
                )
                p_ij, n_ij, t_ij = _BACKEND.srh_profile(
                    np.ascontiguousarray(h[:, i, j], dtype=np.float64),
                    np.ascontiguousarray(ua[:, i, j], dtype=np.float64),
                    np.ascontiguousarray(va[:, i, j], dtype=np.float64),
                    float(depth_val),
                    float(bottom_val),
                    su_ij,
                    sv_ij,
                )
                pos[i, j] = float(p_ij)
                neg[i, j] = float(n_ij)
                tot[i, j] = float(t_ij)
        out = (pos, neg, tot)
    if any_pint:
        return tuple(attach_pint_units(arr, "m**2 / s**2") for arr in out)
    return out


def calculate_storm_relative_helicity(
    height: np.ndarray | xr.DataArray,
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    depth: float,
    *,
    bottom: float = 0.0,
    storm_u: float | np.ndarray | xr.DataArray = 0.0,
    storm_v: float | np.ndarray | xr.DataArray = 0.0,
):
    """Calculate storm-relative helicity.

    Parameters
    ----------
    height : np.ndarray or xr.DataArray
        Atmospheric height (assumed meters when unitless; km/m/Pint
        converted automatically). Either 1D (level,) for a single profile or
        shared height levels on a 3D grid, or 3D (level, lat, lon).
    u : np.ndarray or xr.DataArray
        U-component wind (assumed m/s when unitless; kt/m s-1/Pint
        converted automatically), either 1D (level,) or 3D (level, lat, lon).
    v : np.ndarray or xr.DataArray
        V-component wind (assumed m/s when unitless; kt/m s-1/Pint
        converted automatically), same shape as ``u``.
    depth : float
        Depth of the layer (assumed meters when unitless; Pint quantities supported).
    bottom : float, optional
        Height of the layer bottom AGL (assumed meters when unitless; default 0).
    storm_u, storm_v : float or 2D array-like, optional
        U/V components of storm motion (assumed m/s when unitless; scalar or
        2D ``(lat, lon)`` array for 3D grids; default 0).

    Returns
    -------
    tuple of (positive_srh, negative_srh, total_srh)
        For 1D input: three floats in m^2/s^2. For 3D input: three 2D arrays
        (lat, lon), wrapped as ``xr.DataArray`` for xarray input.
    """
    h_in, u_in, v_in, depth_val, bottom_val, su_val, sv_val, any_pint = (
        _normalize_srh_inputs(height, u, v, depth, bottom, storm_u, storm_v)
    )
    is_xarray = _validate_convective_xarray_inputs(
        "calculate_storm_relative_helicity",
        {"height": height, "u": u, "v": v},
        allow_1d_numpy_coords=("height",),
    )
    h = np.asarray(_as_numpy(h_in))
    ua = np.asarray(_as_numpy(u_in))
    va = np.asarray(_as_numpy(v_in))

    if ua.ndim == 1:
        out = srh_profile(h, ua, va, depth_val, bottom_val, su_val, sv_val)
        if any_pint:
            return tuple(attach_pint_units(x, "m**2 / s**2") for x in out)
        return out

    if ua.ndim >= 3:
        if va.shape != ua.shape:
            raise ValueError("height, u, and v must share a shape")
        if h.ndim == 1:
            lead_shape, core_shape, (u3, v3) = _flatten_grid_nd(ua, va)
            h3 = h
        elif h.shape == ua.shape:
            lead_shape, core_shape, (h3, u3, v3) = _flatten_grid_nd(h, ua, va)
        else:
            raise ValueError("height, u, and v must share a shape")
        spatial_shape = (core_shape[1], core_shape[2])
        su_grid = (
            np.broadcast_to(
                np.asarray(su_val), (*lead_shape, *np.shape(su_val))
            ).reshape(spatial_shape)
            if lead_shape and np.ndim(su_val) == 2
            else su_val
        )
        sv_grid = (
            np.broadcast_to(
                np.asarray(sv_val), (*lead_shape, *np.shape(sv_val))
            ).reshape(spatial_shape)
            if lead_shape and np.ndim(sv_val) == 2
            else sv_val
        )
        out = tuple(
            _unflatten_surface_nd(arr, lead_shape, spatial_shape)
            for arr in srh_grid(h3, u3, v3, depth_val, bottom_val, su_grid, sv_grid)
        )
        if is_xarray:
            template = _select_xarray_template(u, height, v)
            if template is not None:
                out = tuple(
                    _wrap_xarray_result(
                        template,
                        arr,
                        units="m2 s-2",
                        long_name="storm-relative helicity",
                    )
                    for arr in out
                )
        if any_pint:
            out = tuple(attach_pint_units(item, "m**2 / s**2") for item in out)
        return out

    if h.ndim not in (1,) and h.ndim < 3:
        raise ValueError(f"height must be 1D or 3D+, got shape {np.shape(h)}")
    raise ValueError(f"u must be 1D or 3D+, got shape {np.shape(ua)}")


# ---------------------------------------------------------------------------
# Bunkers storm motion
# ---------------------------------------------------------------------------
def _normalize_bunkers_inputs(pressure, u, v, height):
    """Normalize Bunkers inputs to canonical (hPa, m/s, m/s, m)."""
    p_norm = normalize_input(pressure, "hPa", name="pressure")
    u_norm = normalize_input(u, "m/s", name="u")
    v_norm = normalize_input(v, "m/s", name="v")
    h_norm = normalize_input(height, "m", name="height")
    any_pint = p_norm.was_pint or u_norm.was_pint or v_norm.was_pint or h_norm.was_pint
    return p_norm.value, u_norm.value, v_norm.value, h_norm.value, any_pint


def _attach_bunkers_units(result: tuple[tuple[Any, Any], ...]):
    """Attach m/s Pint units to a 3-tuple of (u, v) storm-motion pairs."""
    return tuple(
        (attach_pint_units(u_val, "m / s"), attach_pint_units(v_val, "m / s"))
        for u_val, v_val in result
    )


def _bunkers_layer_mean(
    pf: np.ndarray,
    ln_p: np.ndarray,
    uf: np.ndarray,
    vf: np.ndarray,
    h_agl: np.ndarray,
    bot_m: float,
    top_m: float,
) -> tuple[float, float]:
    """Pressure-weighted continuous mean wind over [bot_m, top_m] AGL."""
    nan_pair = (float("nan"), float("nan"))
    h_min = float(h_agl[0])
    h_max = float(h_agl[-1])
    if bot_m < h_min - 1.0e-6 or top_m > h_max + 1.0e-6 or top_m <= bot_m:
        return nan_pair
    p_bot = float(np.interp(bot_m, h_agl, pf))
    p_top = float(np.interp(top_m, h_agl, pf))
    if p_bot <= 0.0 or p_top <= 0.0 or abs(p_top - p_bot) <= 1.0e-12:
        return nan_pair

    # Ascending ln(p) for np.interp
    ln_asc = ln_p[::-1]
    u_asc = uf[::-1]
    v_asc = vf[::-1]
    ln_bot = float(np.log(p_bot))
    ln_top = float(np.log(p_top))
    u_bot = float(np.interp(ln_bot, ln_asc, u_asc))
    v_bot = float(np.interp(ln_bot, ln_asc, v_asc))
    u_top = float(np.interp(ln_top, ln_asc, u_asc))
    v_top = float(np.interp(ln_top, ln_asc, v_asc))

    tol_bot = max(1.0e-5 * abs(p_bot), 1.0e-8)
    tol_top = max(1.0e-5 * abs(p_top), 1.0e-8)
    interior = (pf < p_bot - tol_bot) & (pf > p_top + tol_top)
    lp = np.concatenate(([p_bot], pf[interior], [p_top]))
    lu = np.concatenate(([u_bot], uf[interior], [u_top]))
    lv = np.concatenate(([v_bot], vf[interior], [v_top]))
    dp = np.diff(lp)
    span = float(lp[-1] - lp[0])
    u_mean = float(np.sum(0.5 * (lu[:-1] + lu[1:]) * dp) / span)
    v_mean = float(np.sum(0.5 * (lv[:-1] + lv[1:]) * dp) / span)
    return u_mean, v_mean


def _bunkers_profile_fallback(
    p: np.ndarray, u: np.ndarray, v: np.ndarray, h: np.ndarray
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Pure-NumPy Bunkers storm motion fallback for older skyborn-backend wheels."""
    nan = float("nan")
    nan_all = ((nan, nan), (nan, nan), (nan, nan))
    p64 = np.asarray(p, dtype=np.float64)
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    h64 = np.asarray(h, dtype=np.float64)
    mask = (
        np.isfinite(p64)
        & np.isfinite(u64)
        & np.isfinite(v64)
        & np.isfinite(h64)
        & (p64 > 0.0)
    )
    if int(np.count_nonzero(mask)) < 2:
        return nan_all
    order = np.argsort(-p64[mask], kind="mergesort")
    pf = p64[mask][order]
    uf = u64[mask][order]
    vf = v64[mask][order]
    hf = h64[mask][order]
    h_agl = hf - hf[0]
    ln_p = np.log(pf)

    mean_u, mean_v = _bunkers_layer_mean(pf, ln_p, uf, vf, h_agl, 0.0, 6000.0)
    low_u, low_v = _bunkers_layer_mean(pf, ln_p, uf, vf, h_agl, 0.0, 500.0)
    high_u, high_v = _bunkers_layer_mean(pf, ln_p, uf, vf, h_agl, 5500.0, 6000.0)
    if not (np.isfinite(mean_u) and np.isfinite(mean_v)):
        return nan_all
    shear_u = high_u - low_u
    shear_v = high_v - low_v
    mag = float(np.hypot(shear_u, shear_v))
    if not np.isfinite(mag) or mag == 0.0:
        return ((nan, nan), (nan, nan), (mean_u, mean_v))
    dev_u = 7.5 * shear_v / mag
    dev_v = -7.5 * shear_u / mag
    return (
        (mean_u + dev_u, mean_v + dev_v),
        (mean_u - dev_u, mean_v - dev_v),
        (mean_u, mean_v),
    )


def _bunkers_grid_fallback(
    p: np.ndarray, u: np.ndarray, v: np.ndarray, h: np.ndarray
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Grid fallback for Bunkers storm motion when backend lacks bunkers_grid."""
    _, nlat, nlon = u.shape
    rm_u = np.empty((nlat, nlon), dtype=np.float64)
    rm_v = np.empty((nlat, nlon), dtype=np.float64)
    lm_u = np.empty((nlat, nlon), dtype=np.float64)
    lm_v = np.empty((nlat, nlon), dtype=np.float64)
    mn_u = np.empty((nlat, nlon), dtype=np.float64)
    mn_v = np.empty((nlat, nlon), dtype=np.float64)
    for i in range(nlat):
        for j in range(nlon):
            rm, lm, mn = _bunkers_profile_fallback(
                p[:, i, j], u[:, i, j], v[:, i, j], h[:, i, j]
            )
            rm_u[i, j], rm_v[i, j] = rm
            lm_u[i, j], lm_v[i, j] = lm
            mn_u[i, j], mn_v[i, j] = mn
    return ((rm_u, rm_v), (lm_u, lm_v), (mn_u, mn_v))


def bunkers_storm_motion(
    pressure: np.ndarray | xr.DataArray,
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    height: np.ndarray | xr.DataArray,
):
    """Compute Bunkers storm motion for a 1D profile.

    Returns ``((rm_u, rm_v), (lm_u, lm_v), (mean_u, mean_v))`` in m/s.
    """
    p_in, u_in, v_in, h_in, any_pint = _normalize_bunkers_inputs(pressure, u, v, height)
    p = np.asarray(_as_numpy(p_in), dtype=np.float64)
    ua = np.asarray(_as_numpy(u_in), dtype=np.float64)
    va = np.asarray(_as_numpy(v_in), dtype=np.float64)
    h = np.asarray(_as_numpy(h_in), dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"pressure must be 1D, got shape {p.shape}")
    if ua.shape != p.shape or va.shape != p.shape or h.shape != p.shape:
        raise ValueError("pressure, u, v, and height must share a shape")
    bunkers_fn = getattr(_BACKEND, "bunkers_profile", None)
    if bunkers_fn is not None:
        raw = bunkers_fn(
            np.ascontiguousarray(p),
            np.ascontiguousarray(ua),
            np.ascontiguousarray(va),
            np.ascontiguousarray(h),
        )
        out = tuple((float(pair[0]), float(pair[1])) for pair in raw)
    else:
        out = _bunkers_profile_fallback(p, ua, va, h)
    return _attach_bunkers_units(out) if any_pint else out


def bunkers_storm_motion_grid(
    pressure: np.ndarray | xr.DataArray,
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    height: np.ndarray | xr.DataArray,
):
    """Compute Bunkers storm motion for a 3D grid of profiles.

    Accepts 1D ``(level,)`` or 3D ``(level, lat, lon)`` ``pressure`` and
    ``height`` paired with 3D ``u`` and ``v``. Returns
    ``((rm_u, rm_v), (lm_u, lm_v), (mean_u, mean_v))`` of 2D ``(lat, lon)`` arrays.
    """
    p_in, u_in, v_in, h_in, any_pint = _normalize_bunkers_inputs(pressure, u, v, height)
    p = _as_grid_float_array(p_in, allow_f32_broadcast=True)
    ua = _as_grid_float_array(u_in)
    va = _as_grid_float_array(v_in)
    h = _as_grid_float_array(h_in, allow_f32_broadcast=True)
    if p.ndim == 1 and ua.ndim == 3:
        p = _broadcast_vertical_coord(p, ua.shape, name="pressure")
    if h.ndim == 1 and ua.ndim == 3:
        h = _broadcast_vertical_coord(h, ua.shape, name="height")
    if p.ndim != 3:
        raise ValueError(f"pressure must be 3D, got shape {p.shape}")
    if h.ndim != 3:
        raise ValueError(f"height must be 3D, got shape {h.shape}")
    if ua.shape != p.shape or va.shape != p.shape or h.shape != p.shape:
        raise ValueError("pressure, u, v, and height must share a shape")
    bunkers_grid_fn = getattr(_BACKEND, "bunkers_grid", None)
    if bunkers_grid_fn is not None:
        raw = bunkers_grid_fn(
            _pack_if_noncontiguous(p, allow_broadcast_1d=True),
            _pack_if_noncontiguous(ua),
            _pack_if_noncontiguous(va),
            _pack_if_noncontiguous(h, allow_broadcast_1d=True),
        )
        out = tuple(
            (
                np.asarray(pair[0], dtype=np.float64),
                np.asarray(pair[1], dtype=np.float64),
            )
            for pair in raw
        )
    else:
        out = _bunkers_grid_fallback(p, ua, va, h)
    return _attach_bunkers_units(out) if any_pint else out


def calculate_bunkers_storm_motion(
    pressure: np.ndarray | xr.DataArray,
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    height: np.ndarray | xr.DataArray,
):
    """Calculate Bunkers right-mover, left-mover, and 0--6 km mean wind.

    Parameters
    ----------
    pressure : np.ndarray or xr.DataArray
        Atmospheric pressure (assumed hPa when unitless; Pa/hPa/mb/Pint
        converted automatically). Either 1D (level,) or 3D (level, lat, lon).
    u : np.ndarray or xr.DataArray
        U-component wind (assumed m/s when unitless; kt/m s-1/Pint
        converted automatically), either 1D (level,) or 3D (level, lat, lon).
    v : np.ndarray or xr.DataArray
        V-component wind (assumed m/s when unitless; kt/m s-1/Pint
        converted automatically), same shape as ``u``.
    height : np.ndarray or xr.DataArray
        Atmospheric height (assumed meters when unitless; km/m/Pint
        converted automatically). Either 1D (level,) or 3D (level, lat, lon).

    Returns
    -------
    tuple of ((rm_u, rm_v), (lm_u, lm_v), (mean_u, mean_v))
        For 1D input: three 2-tuples of floats in m/s. For 3D input: three
        2-tuples of 2D arrays ``(lat, lon)``, wrapped as ``xr.DataArray``
        when given xarray input.
    """
    p_in, u_in, v_in, h_in, any_pint = _normalize_bunkers_inputs(pressure, u, v, height)
    p = _as_numpy(p_in)
    ua = _as_numpy(u_in)
    va = _as_numpy(v_in)
    h = _as_numpy(h_in)
    u_ndim = np.ndim(ua)

    if u_ndim == 1:
        out = bunkers_storm_motion(p, ua, va, h)
        return _attach_bunkers_units(out) if any_pint else out

    if u_ndim == 3:
        out = bunkers_storm_motion_grid(p, ua, va, h)
        template = _select_xarray_template(u, v, height, pressure)
        if template is not None:
            out = tuple(
                (
                    _wrap_xarray_result(template, pair[0], attrs=attrs_pair[0]),
                    _wrap_xarray_result(template, pair[1], attrs=attrs_pair[1]),
                )
                for pair, attrs_pair in zip(out, _BUNKERS_ATTRS)
            )
        return _attach_bunkers_units(out) if any_pint else out

    raise ValueError(
        f"pressure, u, v, and height must be 1D or 3D, got u shape {np.shape(ua)}"
    )
