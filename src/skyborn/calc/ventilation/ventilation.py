"""Ventilation index calculations for tropical cyclone research.

Implements the ventilated potential intensity (vPI) framework and the
ventilated genesis potential index (GPIv) following Chavas, Camargo &
Tippett (2025).

All functions accept and return ``xarray.DataArray`` objects for seamless
integration with gridded climate datasets (ERA5, CMIP6, etc.).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import xarray as xr

from skyborn._optional import import_optional_dependency
from skyborn._param_compat import resolve_deprecated_kwargs
from skyborn._units import (
    attach_pint_units,
    convert_level_to_coord_units,
    normalize_input,
)
from skyborn.calc._xarray_coords import detect_axis_indices

VI_MAX = 0.145  # Maximum ventilation index for nonzero vPI

# Thermodynamic constants used by the Chavas et al. (2025) entropy deficit.
DRY_AIR_CP = 1005.7  # J kg^-1 K^-1
DRY_AIR_GAS_CONSTANT = 287.04  # J kg^-1 K^-1
WATER_VAPOR_GAS_CONSTANT = 461.5  # J kg^-1 K^-1
LATENT_HEAT_VAPORIZATION = 2.501e6  # J kg^-1
TRIPLE_POINT_TEMPERATURE = 273.15  # K
REFERENCE_PRESSURE = 100000.0  # Pa
PRESSURE_600_HPA = 60000.0  # Pa

# Exact Ambaum (2020) / MetPy thermodynamic constants for unitless NumPy evaluation.
_SAT_PRESSURE_0C = 611.2
_TRIPLE_T0 = 273.16
_CP_L = 4219.400000000001
_CP_V = 1860.078011865639
_RV = 461.52311572606084
_LV0 = 2500840.0
_EPSILON = 0.6219569100577033
_CP_LIQUID_VAPOR_DIFF = _CP_L - _CP_V
_HEAT_POWER = _CP_LIQUID_VAPOR_DIFF / _RV
_LV0_OVER_RV_T0 = _LV0 / (_RV * _TRIPLE_T0)


def _drop_scalar_coord(da: xr.DataArray, coord_name: str) -> xr.DataArray:
    """Remove scalar coordinate left by ``.sel(...)``."""
    if coord_name in da.coords and coord_name not in da.dims:
        dropped: xr.DataArray = da.drop_vars(coord_name)
        return dropped
    return da


def _resolve_ventilation_dim_name(
    ref_da: xr.DataArray,
    dim: int | str | None,
    *,
    kind: str,
    default_name: str,
    param_name: str,
) -> str:
    """Resolve a canonical dimension spec (``int``, ``str``, or ``None``) to a name."""
    if dim is None:
        xdim, ydim, zdim, _ = detect_axis_indices(ref_da)
        detected = {"lon": xdim, "lat": ydim, "lev": zdim}[kind]
        if detected is not None:
            return str(ref_da.dims[detected])
        return default_name
    if isinstance(dim, str):
        return dim
    if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool):
        idx = int(dim)
        if idx < -ref_da.ndim or idx >= ref_da.ndim:
            raise ValueError(
                f"{param_name}={idx} is out of bounds for {ref_da.ndim}D DataArray."
            )
        return str(ref_da.dims[idx % ref_da.ndim])
    raise TypeError(
        f"{param_name} must be a dimension name (str), axis index (int), or None, "
        f"got {type(dim).__name__}."
    )


def _get_metpy_calc():
    """Lazy import of metpy.calc to avoid loading MetPy at module import time."""
    return import_optional_dependency(
        "metpy.calc",
        extra="meteo",
        feature="absolute_vorticity_850",
    )


def _with_default_units(da: xr.DataArray, units: str) -> xr.DataArray:
    """Return a shallow copy with default units when metadata is missing."""
    if "units" in da.attrs:
        return da

    da_with_units: xr.DataArray = da.copy(deep=False)
    da_with_units.attrs = {**da.attrs, "units": units}
    return da_with_units


def _temperature_to_kelvin(da: xr.DataArray) -> xr.DataArray:
    """Return temperature in Kelvin, assuming Kelvin when units are missing."""
    return cast(xr.DataArray, normalize_input(da, "K", name="temperature").value)


def _mixing_ratio_from_specific_humidity(q: xr.DataArray) -> xr.DataArray:
    """Convert specific humidity [kg/kg] to water-vapor mixing ratio [kg/kg]."""
    q_kg = cast(
        xr.DataArray, normalize_input(q, "kg/kg", name="specific_humidity").value
    )
    mixing_ratio: xr.DataArray = q_kg / (1.0 - q_kg)
    return mixing_ratio


def _saturation_vapor_pressure(temperature: xr.DataArray) -> xr.DataArray:
    """Calculate saturation vapor pressure over liquid water [Pa] (Ambaum 2020)."""
    t_k = _temperature_to_kelvin(temperature)
    latent_heat = _LV0 - _CP_LIQUID_VAPOR_DIFF * (t_k - _TRIPLE_T0)
    exp_term = _LV0_OVER_RV_T0 - latent_heat / (_RV * t_k)
    es: xr.DataArray = (
        _SAT_PRESSURE_0C * (_TRIPLE_T0 / t_k) ** _HEAT_POWER * np.exp(exp_term)
    )
    return es


def _moist_entropy(
    pressure: float,
    temperature: xr.DataArray,
    mixing_ratio: xr.DataArray,
    *,
    saturation_pressure: xr.DataArray | None = None,
) -> xr.DataArray:
    """Calculate moist entropy [J kg^-1 K^-1]."""
    t_k = _temperature_to_kelvin(temperature)
    vapor_pressure = pressure * mixing_ratio / (_EPSILON + mixing_ratio)
    sat_pressure = (
        _saturation_vapor_pressure(t_k)
        if saturation_pressure is None
        else saturation_pressure
    )
    relative_humidity = (vapor_pressure / sat_pressure).clip(min=1e-10)
    dry_air_pressure = pressure - vapor_pressure

    entropy = (
        DRY_AIR_CP * np.log(t_k / TRIPLE_POINT_TEMPERATURE)
        - DRY_AIR_GAS_CONSTANT * np.log(dry_air_pressure / REFERENCE_PRESSURE)
        + LATENT_HEAT_VAPORIZATION * mixing_ratio / t_k
        - WATER_VAPOR_GAS_CONSTANT * mixing_ratio * np.log(relative_humidity)
    )
    return cast(xr.DataArray, entropy)  # type: ignore[redundant-cast, unused-ignore]


def _saturation_entropy(
    pressure: float,
    temperature: xr.DataArray,
    *,
    saturation_pressure: xr.DataArray | None = None,
) -> xr.DataArray:
    """Calculate saturation moist entropy [J kg^-1 K^-1]."""
    t_k = _temperature_to_kelvin(temperature)
    sat_pressure = (
        _saturation_vapor_pressure(t_k)
        if saturation_pressure is None
        else saturation_pressure
    )
    saturation_mixing_ratio = _EPSILON * sat_pressure / (pressure - sat_pressure)
    dry_air_pressure = pressure - sat_pressure

    sat_entropy = (
        DRY_AIR_CP * np.log(t_k / TRIPLE_POINT_TEMPERATURE)
        - DRY_AIR_GAS_CONSTANT * np.log(dry_air_pressure / REFERENCE_PRESSURE)
        + LATENT_HEAT_VAPORIZATION * saturation_mixing_ratio / t_k
    )
    return cast(xr.DataArray, sat_entropy)  # type: ignore[redundant-cast, unused-ignore]


def _ventilated_pi_ratio(vi_values: np.ndarray, vi_max: float) -> np.ndarray:
    """Calculate vPI/PI from VI values."""
    vi_values = np.asarray(vi_values, dtype=float)

    # Normalized ventilation ratio.
    r = vi_values / vi_max

    # Solve the cubic y³ - y + 2r/(3√3) = 0 for y = vPI / PI
    # using np.lib.scimath for type-safe complex intermediate values.
    with np.errstate(divide="ignore", invalid="ignore"):
        term1 = np.lib.scimath.sqrt(r**2 - 1.0)
        term2 = np.lib.scimath.power(term1 - r, 1.0 / 3.0)
        x = (1.0 / np.sqrt(3.0)) * term2
        ratio = np.real(x + 1.0 / (3.0 * x))

    mask = np.isfinite(vi_values) & (vi_values > 0) & (vi_values <= vi_max)
    return np.asarray(np.where(mask, ratio, np.nan), dtype=float)


def vertical_wind_shear(
    ds: xr.Dataset,
    u_var: str = "U",
    v_var: str = "V",
    lev_dim: int | str | None = None,
    **legacy_kwargs: Any,
) -> xr.DataArray:
    """Calculate the 200–850 hPa vertical wind shear.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing wind components with a pressure-level coordinate.
    u_var : str
        Name of the zonal wind variable (default ``"U"``).
    v_var : str
        Name of the meridional wind variable (default ``"V"``).
    lev_dim : int or str, optional
        Pressure-level dimension name or axis index. When ``None`` (default),
        auto-detected from CF metadata, falling back to ``"level"``.

    Notes
    -----
    Compatibility: the legacy ``level_coord`` keyword argument is deprecated
    and scheduled for removal in Skyborn 1.0; use ``lev_dim`` instead.

    Returns
    -------
    xr.DataArray
        Wind shear magnitude in m/s with pressure-level dimension removed.
    """
    resolved = resolve_deprecated_kwargs(
        "vertical_wind_shear",
        {"lev_dim": lev_dim},
        {"level_coord": "lev_dim"},
        legacy_kwargs,
    )
    level_name = _resolve_ventilation_dim_name(
        ds[u_var],
        resolved["lev_dim"],
        kind="lev",
        default_name="level",
        param_name="lev_dim",
    )
    level_da = ds[level_name]
    lev_200 = convert_level_to_coord_units(200.0, "hPa", level_da, name=level_name)
    lev_850 = convert_level_to_coord_units(850.0, "hPa", level_da, name=level_name)

    u200_n = normalize_input(
        _drop_scalar_coord(ds[u_var].sel({level_name: lev_200}), level_name),
        "m/s",
        name=u_var,
    )
    u850_n = normalize_input(
        _drop_scalar_coord(ds[u_var].sel({level_name: lev_850}), level_name),
        "m/s",
        name=u_var,
    )
    v200_n = normalize_input(
        _drop_scalar_coord(ds[v_var].sel({level_name: lev_200}), level_name),
        "m/s",
        name=v_var,
    )
    v850_n = normalize_input(
        _drop_scalar_coord(ds[v_var].sel({level_name: lev_850}), level_name),
        "m/s",
        name=v_var,
    )
    any_pint = u200_n.was_pint or u850_n.was_pint or v200_n.was_pint or v850_n.was_pint

    vws = np.hypot(u200_n.value - u850_n.value, v200_n.value - v850_n.value)
    vws.attrs = {
        "long_name": "Vertical Wind Shear (200-850 hPa)",
        "units": "m/s",
    }
    from typing import cast

    return cast(xr.DataArray, attach_pint_units(vws, "m / s") if any_pint else vws)


def entropy_deficit(
    ds: xr.Dataset,
    air_sea_disequilibrium: xr.DataArray,
    t_var: str = "T",
    q_var: str = "Q",
    lev_dim: int | str | None = None,
    **legacy_kwargs: Any,
) -> xr.DataArray:
    """Calculate the entropy deficit parameter (Chi) at 600 hPa.

    Follows Chavas et al. (2025), Eq. (3)::

        χ = (s*_m(600) − s_m(600)) / (s*_SST − s_b)

    where the numerator is computed from 600-hPa temperature and
    specific humidity, and ``air_sea_disequilibrium`` supplies the
    denominator from the potential-intensity calculation.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with temperature and humidity variables on pressure levels.
    air_sea_disequilibrium : xr.DataArray
        Air-sea entropy disequilibrium term [J kg^-1 K^-1].
    t_var : str
        Name of the temperature variable in Kelvin (default ``"T"``).
    q_var : str
        Name of the specific humidity variable in kg/kg (default ``"Q"``).
    lev_dim : int or str, optional
        Pressure-level dimension name or axis index. When ``None`` (default),
        auto-detected from CF metadata, falling back to ``"level"``.

    Notes
    -----
    Compatibility: the legacy ``level_coord`` keyword argument is deprecated
    and scheduled for removal in Skyborn 1.0; use ``lev_dim`` instead.

    Returns
    -------
    xr.DataArray
        Dimensionless entropy deficit.
    """
    resolved = resolve_deprecated_kwargs(
        "entropy_deficit",
        {"lev_dim": lev_dim},
        {"level_coord": "lev_dim"},
        legacy_kwargs,
    )
    level_name = _resolve_ventilation_dim_name(
        ds[t_var],
        resolved["lev_dim"],
        kind="lev",
        default_name="level",
        param_name="lev_dim",
    )
    lev_600 = convert_level_to_coord_units(
        600.0, "hPa", ds[level_name], name=level_name
    )
    t600_n = normalize_input(
        _drop_scalar_coord(ds[t_var].sel({level_name: lev_600}), level_name),
        "K",
        name=t_var,
    )
    q600_n = normalize_input(
        _drop_scalar_coord(ds[q_var].sel({level_name: lev_600}), level_name),
        "kg/kg",
        name=q_var,
    )
    asdeq_n = normalize_input(
        air_sea_disequilibrium,
        "J / (kg * K)",
        name="air_sea_disequilibrium",
    )
    any_pint = t600_n.was_pint or q600_n.was_pint or asdeq_n.was_pint

    t600 = t600_n.value
    q600 = q600_n.value
    mixing_ratio_600 = q600 / (1.0 - q600)

    sat_pressure_600 = _saturation_vapor_pressure(t600)
    moist_entropy_600 = _moist_entropy(
        PRESSURE_600_HPA, t600, mixing_ratio_600, saturation_pressure=sat_pressure_600
    )
    saturation_entropy_600 = _saturation_entropy(
        PRESSURE_600_HPA, t600, saturation_pressure=sat_pressure_600
    )
    chi = (saturation_entropy_600 - moist_entropy_600) / asdeq_n.value

    chi = chi.where(np.isfinite(chi) & (chi > 0))
    chi = chi.clip(max=10.0)
    chi.attrs = {"long_name": "Entropy Deficit (Chi)", "units": "1"}
    from typing import cast

    return cast(
        xr.DataArray, attach_pint_units(chi, "dimensionless") if any_pint else chi
    )


def ventilation_index(
    vws: xr.DataArray,
    chi: xr.DataArray,
    pi: xr.DataArray,
) -> xr.DataArray:
    """Calculate the ventilation index (VI).

    VI = VWS * Chi / PI  (Tang & Emanuel 2012, Eq. (2))

    Parameters
    ----------
    vws : xr.DataArray
        Vertical wind shear [m/s].
    chi : xr.DataArray
        Entropy deficit [dimensionless].
    pi : xr.DataArray
        Potential intensity [m/s].

    Returns
    -------
    xr.DataArray
        Ventilation index (dimensionless), NaN where <= 0.
    """
    vi = vws * chi / pi
    vi = vi.where(np.isfinite(vi) & (vi > 0))
    vi.attrs = {"long_name": "Ventilation Index", "units": "1"}
    result: xr.DataArray = vi
    return result


def air_sea_disequilibrium(
    pi: xr.DataArray,
    sst: xr.DataArray,
    outflow_temperature: xr.DataArray,
    ckcd: float = 0.9,
) -> xr.DataArray:
    """Calculate the air-sea entropy disequilibrium term used by ``Chi``.

    This inverts the Emanuel PI relationship using the PI diagnostics already
    produced by :mod:`skyborn.calc.GPI.xarray`.

    Parameters
    ----------
    pi : xr.DataArray
        Potential intensity [m/s].
    sst : xr.DataArray
        Sea-surface temperature [K] or [degC] if a units attribute is present.
    outflow_temperature : xr.DataArray
        Outflow temperature [K] or [degC] if a units attribute is present.
    ckcd : float
        Exchange coefficient ratio (default 0.9).

    Returns
    -------
    xr.DataArray
        Air-sea entropy disequilibrium [J kg^-1 K^-1].
    """
    pi_n = normalize_input(pi, "m/s", name="pi")
    sst_n = normalize_input(sst, "K", name="sst")
    outflow_n = normalize_input(outflow_temperature, "K", name="outflow_temperature")
    any_pint = pi_n.was_pint or sst_n.was_pint or outflow_n.was_pint

    sst_k = sst_n.value
    outflow_temperature_k = outflow_n.value
    asdeq = pi_n.value**2 * (1.0 / ckcd) * outflow_temperature_k
    asdeq = asdeq / (sst_k * (sst_k - outflow_temperature_k))
    asdeq = asdeq.where(np.isfinite(asdeq) & (asdeq > 0))
    asdeq.attrs = {
        "long_name": "Air-Sea Entropy Disequilibrium",
        "units": "J kg^-1 K^-1",
    }
    from typing import cast

    return cast(
        xr.DataArray, attach_pint_units(asdeq, "J / (kg * K)") if any_pint else asdeq
    )


def ventilated_pi(
    pi: xr.DataArray,
    vi: xr.DataArray,
    vi_max: float = VI_MAX,
) -> xr.DataArray:
    """Calculate the ventilated potential intensity (vPI).

    Solves the cubic equation for normalized vPI using the analytic
    Cardano formula, matching Eqs. (5)-(6) of Chavas et al. (2025) and
    the reference implementation in tcvpigpiv v0.3.x.

    Boundary behaviour:

    - VI → 0⁺:  vPI → PI  (no reduction)
    - VI = VI_max:  vPI = PI / √3 ≈ 0.5774 × PI
    - VI ≤ 0 or VI > VI_max:  vPI = NaN  (genesis impossible)

    Parameters
    ----------
    pi : xr.DataArray
        Potential intensity [m/s].
    vi : xr.DataArray
        Ventilation index [dimensionless].
    vi_max : float
        Maximum VI for nonzero vPI (default 0.145).

    Returns
    -------
    xr.DataArray
        Ventilated potential intensity [m/s].
    """
    ratio_da = xr.apply_ufunc(
        _ventilated_pi_ratio,
        vi,
        kwargs={"vi_max": vi_max},
        dask="parallelized",
        output_dtypes=[float],
        keep_attrs=False,
    )
    vpi = pi * ratio_da
    vpi = vpi.where(np.isfinite(vpi) & (vpi > 0))
    from typing import cast

    vpi.attrs = {"long_name": "Ventilated Potential Intensity", "units": "m/s"}
    return cast(xr.DataArray, vpi)


def ventilation_components(
    ds: xr.Dataset,
    sst_var: str = "SSTK",
    psl_var: str = "SP",
    t_var: str = "T",
    q_var: str = "Q",
    u_var: str = "U",
    v_var: str = "V",
    lev_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    lon_dim: int | str | None = None,
    ckcd: float = 0.9,
    vi_max: float = VI_MAX,
    vorticity_cap: float = 3.7e-5,
    dx: float = 2.0,
    dy: float = 2.0,
    **legacy_kwargs: Any,
) -> xr.Dataset:
    """Calculate PI, ventilation metrics, and GPIv from one dataset.

    This high-level pipeline reuses the existing Skyborn GPI xarray backend for
    potential intensity diagnostics, then applies the ventilation framework.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing SST, surface pressure, temperature, humidity, and
        wind components.
    sst_var, psl_var, t_var, q_var, u_var, v_var : str
        Variable names in ``ds``.
    lev_dim : int or str, optional
        Pressure-level dimension name or axis index. Auto-detected from CF
        metadata when ``None``, falling back to ``"level"``.
    lat_dim : int or str, optional
        Latitude dimension name or axis index. Auto-detected from CF metadata
        when ``None``, falling back to ``"latitude"``.
    lon_dim : int or str, optional
        Longitude dimension name or axis index. Auto-detected from CF metadata
        when ``None``, falling back to ``"longitude"``.
    ckcd : float
        Exchange coefficient ratio passed to the GPI diagnostics.
    vi_max : float
        Maximum VI for nonzero vPI.
    vorticity_cap : float
        Upper bound for capped 850-hPa absolute vorticity.
    dx, dy : float
        Grid spacing in degrees for the final GPIv area factor.

    Notes
    -----
    Compatibility: the legacy ``level_coord``, ``lat_coord``, and ``lon_coord``
    keyword arguments are deprecated and scheduled for removal in Skyborn 1.0;
    use ``lev_dim``, ``lat_dim``, and ``lon_dim`` instead.

    Returns
    -------
    xr.Dataset
        Dataset with PI diagnostics and ventilation components.
    """
    from skyborn.calc.GPI.xarray import pi_log_decomposition

    resolved = resolve_deprecated_kwargs(
        "ventilation_components",
        {"lev_dim": lev_dim, "lat_dim": lat_dim, "lon_dim": lon_dim},
        {
            "level_coord": "lev_dim",
            "lat_coord": "lat_dim",
            "lon_coord": "lon_dim",
        },
        legacy_kwargs,
    )
    ref_da = ds[u_var]
    level_name = _resolve_ventilation_dim_name(
        ref_da,
        resolved["lev_dim"],
        kind="lev",
        default_name="level",
        param_name="lev_dim",
    )
    lat_name = _resolve_ventilation_dim_name(
        ref_da,
        resolved["lat_dim"],
        kind="lat",
        default_name="latitude",
        param_name="lat_dim",
    )
    lon_name = _resolve_ventilation_dim_name(
        ref_da,
        resolved["lon_dim"],
        kind="lon",
        default_name="longitude",
        param_name="lon_dim",
    )

    mixing_ratio = _mixing_ratio_from_specific_humidity(ds[q_var])
    mixing_ratio.attrs = {**ds[q_var].attrs, "units": "kg/kg"}

    pi_diagnostics = pi_log_decomposition(
        ds[sst_var],
        ds[psl_var],
        ds[level_name],
        ds[t_var],
        mixing_ratio,
        CKCD=ckcd,
    )

    pi = pi_diagnostics["pi"]
    asdeq = air_sea_disequilibrium(pi, ds[sst_var], pi_diagnostics["t0"], ckcd=ckcd)
    vws = vertical_wind_shear(
        ds,
        u_var=u_var,
        v_var=v_var,
        lev_dim=level_name,
    )
    chi = entropy_deficit(
        ds,
        asdeq,
        t_var=t_var,
        q_var=q_var,
        lev_dim=level_name,
    )
    vi = ventilation_index(vws, chi, pi)
    vpi = ventilated_pi(pi, vi, vi_max=vi_max)
    eta_c = absolute_vorticity_850(
        ds,
        u_var=u_var,
        v_var=v_var,
        lev_dim=level_name,
        lat_dim=lat_name,
        lon_dim=lon_name,
        cap=vorticity_cap,
    )
    gpi_v = genesis_potential_index(vpi, eta_c, dx=dx, dy=dy, lat_dim=lat_name)

    result = xr.Dataset(
        data_vars={
            "PI": pi,
            "vPI": vpi,
            "VWS": vws,
            "Chi": chi,
            "ventilation_index": vi,
            "eta_c": eta_c,
            "GPIv": gpi_v,
            "air_sea_disequilibrium": asdeq,
            "min_pressure": pi_diagnostics["min_pressure"],
            "error_flag": pi_diagnostics["error_flag"],
            "t0": pi_diagnostics["t0"],
        },
        attrs={
            "title": "Ventilated Genesis Potential Index Components",
            "method": "Chavas et al. (2025) ventilated PI/GPIv",
        },
    )
    return result


def absolute_vorticity_850(
    ds: xr.Dataset,
    u_var: str = "U",
    v_var: str = "V",
    lev_dim: int | str | None = None,
    lat_dim: int | str | None = None,
    lon_dim: int | str | None = None,
    cap: float = 3.7e-5,
    **legacy_kwargs: Any,
) -> xr.DataArray:
    """Calculate the clipped 850-hPa absolute vorticity.

    Following Chavas et al. (2025), Eq. (7):

    .. math::
       \\eta_c =
       \\begin{cases}
         \\text{cap} & \\text{if } |f + \\zeta_{850}| > \\text{cap} \\\\
         f + \\zeta_{850} & \\text{otherwise}
       \\end{cases}

    where *f* is the Coriolis parameter, ζ₈₅₀ is the 850-hPa relative
    vorticity, and ``f + ζ₈₅₀`` is calculated with MetPy on the
    latitude-longitude grid.  Large-magnitude values are set to the positive
    cap, and non-positive values are masked out (NaN), matching the
    reference implementation used for Chavas et al. (2025).

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with wind components on pressure levels.
    u_var, v_var : str
        Variable names for zonal and meridional wind.
    lev_dim : int or str, optional
        Pressure-level dimension name or axis index. Auto-detected from CF
        metadata when ``None``, falling back to ``"level"``.
    lat_dim : int or str, optional
        Latitude dimension name or axis index. Auto-detected from CF metadata
        when ``None``, falling back to ``"latitude"``.
    lon_dim : int or str, optional
        Longitude dimension name or axis index. Auto-detected from CF metadata
        when ``None``, falling back to ``"longitude"``.
    cap : float
        Upper bound on absolute vorticity (default 3.7e-5 s^-1).

    Notes
    -----
    Compatibility: the legacy ``level_coord``, ``lat_coord``, and ``lon_coord``
    keyword arguments are deprecated and scheduled for removal in Skyborn 1.0;
    use ``lev_dim``, ``lat_dim``, and ``lon_dim`` instead.

    Returns
    -------
    xr.DataArray
        Clipped absolute vorticity [s^-1], NaN where non-positive.
    """
    resolved = resolve_deprecated_kwargs(
        "absolute_vorticity_850",
        {"lev_dim": lev_dim, "lat_dim": lat_dim, "lon_dim": lon_dim},
        {
            "level_coord": "lev_dim",
            "lat_coord": "lat_dim",
            "lon_coord": "lon_dim",
        },
        legacy_kwargs,
    )
    ref_da = ds[u_var]
    level_name = _resolve_ventilation_dim_name(
        ref_da,
        resolved["lev_dim"],
        kind="lev",
        default_name="level",
        param_name="lev_dim",
    )
    lat_name = _resolve_ventilation_dim_name(
        ref_da,
        resolved["lat_dim"],
        kind="lat",
        default_name="latitude",
        param_name="lat_dim",
    )
    lon_name = _resolve_ventilation_dim_name(
        ref_da,
        resolved["lon_dim"],
        kind="lon",
        default_name="longitude",
        param_name="lon_dim",
    )

    u = _drop_scalar_coord(ds[u_var].sel({level_name: 850}), level_name)
    v = _drop_scalar_coord(ds[v_var].sel({level_name: 850}), level_name)

    mpcalc = _get_metpy_calc()
    u_for_vorticity = _with_default_units(u, "m/s").metpy.quantify()
    v_for_vorticity = _with_default_units(v, "m/s").metpy.quantify()
    eta = mpcalc.absolute_vorticity(
        u_for_vorticity,
        v_for_vorticity,
        latitude=ds[lat_name],
        longitude=ds[lon_name],
        x_dim=u.get_axis_num(lon_name),
        y_dim=u.get_axis_num(lat_name),
    ).metpy.dequantify()
    eta = eta.rename("absolute_vorticity")
    eta = eta.assign_coords(
        {
            coord: u.coords[coord]
            for coord in u.coords
            if coord in eta.coords and coord != "metpy_crs"
        }
    )
    if "metpy_crs" in eta.coords:
        eta = eta.drop_vars("metpy_crs")

    # Clip: set large-magnitude absolute vorticity to the positive cap.
    eta_c = xr.where(np.abs(eta) > cap, cap, eta)
    eta_c = eta_c.where(eta_c > 0)  # Remove non-positive values

    from typing import cast

    eta_c.attrs = {
        "long_name": "Capped 850-hPa Absolute Vorticity",
        "units": "s^-1",
    }
    return cast(xr.DataArray, eta_c)


def genesis_potential_index(
    vpi: xr.DataArray,
    eta_c: xr.DataArray,
    dx: float = 2.0,
    dy: float = 2.0,
    lat_dim: int | str | None = None,
    **legacy_kwargs: Any,
) -> xr.DataArray:
    """Calculate the ventilated genesis potential index (GPIv).

    Following Chavas et al. (2025), Eq. (8):

    .. math::
       \\mathrm{GPI}_v = (102.1 \\times \\mathrm{vPI} \\times \\eta_c)^{4.90}
       \\times \\cos\\varphi \\times \\Delta x \\times \\Delta y

    Parameters
    ----------
    vpi : xr.DataArray
        Ventilated potential intensity [m/s].
    eta_c : xr.DataArray
        Clipped absolute vorticity [s^-1].
    dx, dy : float
        Grid spacing in degrees (default 2.0, matching the paper).
    lat_dim : int or str, optional
        Latitude dimension name or axis index. Auto-detected from CF metadata
        when ``None``, falling back to ``"latitude"``.

    Notes
    -----
    Compatibility: the legacy ``lat_coord`` keyword argument is deprecated and
    scheduled for removal in Skyborn 1.0; use ``lat_dim`` instead.

    Returns
    -------
    xr.DataArray
        Ventilated genesis potential index.
    """
    resolved = resolve_deprecated_kwargs(
        "genesis_potential_index",
        {"lat_dim": lat_dim},
        {"lat_coord": "lat_dim"},
        legacy_kwargs,
    )
    lat_name = _resolve_ventilation_dim_name(
        vpi,
        resolved["lat_dim"],
        kind="lat",
        default_name="latitude",
        param_name="lat_dim",
    )
    cos_lat = np.cos(np.deg2rad(vpi[lat_name]))
    gpi_v = (102.1 * vpi * eta_c) ** 4.90 * cos_lat * dx * dy
    gpi_v = gpi_v.where(np.isfinite(gpi_v) & (gpi_v > 0))
    gpi_v.attrs = {
        "long_name": "Ventilated Genesis Potential Index",
        "units": "arbitrary",
    }
    result: xr.DataArray = gpi_v
    return result
