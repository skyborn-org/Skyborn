"""Offline, deterministic synthetic datasets for Skyborn tutorials and tests.

All generators in :mod:`skyborn.datasets` construct CF-1.8 annotated
:class:`xarray.Dataset` objects procedurally in memory using fixed random seeds.
No network access or external NetCDF files are required, making every quickstart
and migration snippet runnable immediately after ``pip install skyborn``.

Available generators
--------------------
- :func:`example_wind`: Global zonal wind (``u``), meridional wind (``v``),
  and geopotential (``z``) on a regular ``(latitude, longitude)`` grid for
  ``skyborn.windspharm``, ``skyborn.spharm``, and ``skyborn.plot.curly_vector``.
- :func:`example_masked_field`: Global surface temperature (``temperature``) and
  wind components (``u``, ``v``) with deterministic missing-value swaths for
  ``skyborn.gridfill``.
- :func:`example_monthly_series`: Monthly gridded precipitation (``precip``) and
  near-surface air temperature (``t2m``) with planted trends and seasonal cycles
  for ``skyborn.calc.mann_kendall``.
- :func:`example_emergent_constraint`: Synthetic CMIP6-like multi-model ensemble
  table (``historical_metric``, ``ecs``, ``obs_mean``, ``obs_std``) for
  ``skyborn.calc.emergent_constraints``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

__all__ = [
    "example_emergent_constraint",
    "example_masked_field",
    "example_monthly_series",
    "example_wind",
    "list_datasets",
    "load_dataset",
]


def _make_lat_lon_coords(
    nlat: int,
    nlon: int,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Build CF-annotated regular global latitude and longitude coordinates."""
    if nlat < 5:
        raise ValueError(f"nlat must be >= 5 for a global grid, got {nlat}")
    if nlon < 8:
        raise ValueError(f"nlon must be >= 8 for a global grid, got {nlon}")

    lat_vals = np.linspace(-90.0, 90.0, nlat, dtype=np.float64)
    lon_vals = np.linspace(0.0, 360.0, nlon, endpoint=False, dtype=np.float64)

    latitude = xr.DataArray(
        lat_vals,
        dims=("latitude",),
        attrs={
            "standard_name": "latitude",
            "long_name": "Latitude",
            "units": "degrees_north",
            "axis": "Y",
        },
    )
    longitude = xr.DataArray(
        lon_vals,
        dims=("longitude",),
        attrs={
            "standard_name": "longitude",
            "long_name": "Longitude",
            "units": "degrees_east",
            "axis": "X",
        },
    )
    return latitude, longitude


def example_wind(
    nlat: int = 37,
    nlon: int = 72,
    *,
    seed: int = 42,
) -> xr.Dataset:
    """Generate a synthetic CF-annotated global 200 hPa wind and geopotential dataset.

    Constructs an idealized mid-latitude westerly jet stream modulated by
    stationary Rossby waves (zonal wavenumbers 2 and 4) plus a small
    deterministic perturbation. The output is directly compatible with
    ``skyborn.windspharm.xarray.VectorWind``, ``skyborn.spharm.SpharmTransform``,
    and ``skyborn.plot.curly_vector``.

    Parameters
    ----------
    nlat : int, default 37
        Number of regular latitude points spanning ``-90`` to ``90`` degrees
        north (default ``37`` gives a 5-degree global grid).
    nlon : int, default 72
        Number of regular longitude points spanning ``0`` to ``360`` degrees
        east (endpoint excluded; default ``72`` gives 5-degree spacing).
    seed : int, default 42
        Fixed random seed for deterministic perturbations.

    Returns
    -------
    xarray.Dataset
        CF-1.8 annotated dataset with coordinates ``latitude (nlat,)`` and
        ``longitude (nlon,)`` and data variables:

        - ``u`` (``m s-1``): Eastward wind on ``(latitude, longitude)``.
        - ``v`` (``m s-1``): Northward wind on ``(latitude, longitude)``.
        - ``z`` (``m2 s-2``): Geopotential on ``(latitude, longitude)``.

    Notes
    -----
    Recommended tutorials: ``windspharm_tutorial``, ``spharm_tutorial``, and
    ``skyborn_plot_gallery``.

    Examples
    --------
    >>> import skyborn
    >>> ds = skyborn.datasets.example_wind()
    >>> list(ds.data_vars)
    ['u', 'v', 'z']
    """
    latitude, longitude = _make_lat_lon_coords(nlat, nlon)
    lat_rad = np.deg2rad(latitude.values)[:, np.newaxis]
    lon_rad = np.deg2rad(longitude.values)[np.newaxis, :]

    rng = np.random.default_rng(seed)

    # Idealized subtropical/mid-latitude westerly jets in both hemispheres
    cos_lat = np.cos(lat_rad)
    jet_nh = 32.0 * np.exp(-(((latitude.values[:, np.newaxis] - 38.0) / 14.0) ** 2))
    jet_sh = 28.0 * np.exp(-(((latitude.values[:, np.newaxis] + 45.0) / 15.0) ** 2))
    trades = -8.0 * np.exp(-((latitude.values[:, np.newaxis] / 18.0) ** 2))

    # Planetary wave modulation that vanishes smoothly at the poles
    wave_u = (
        6.0 * np.cos(2.0 * lon_rad - 0.6) + 3.5 * np.sin(4.0 * lon_rad + 0.3)
    ) * (cos_lat**2)
    wave_v = (
        7.5 * np.sin(2.0 * lon_rad - 0.6) + 4.5 * np.cos(4.0 * lon_rad + 0.3)
    ) * (cos_lat**2) * np.sin(2.0 * lat_rad)

    noise_u = rng.normal(0.0, 0.35, size=(nlat, nlon)) * cos_lat
    noise_v = rng.normal(0.0, 0.35, size=(nlat, nlon)) * cos_lat

    u_vals = (jet_nh + jet_sh + trades + wave_u + noise_u).astype(np.float64)
    v_vals = (wave_v + noise_v).astype(np.float64)

    # Geopotential height (~200 hPa, ~11800 gpm -> ~1.16e5 m2 s-2)
    z_base = 1.18e5 - 9.5e3 * (np.sin(lat_rad) ** 2)
    z_wave = (
        2.2e3 * np.sin(2.0 * lon_rad - 0.4) + 1.1e3 * np.cos(4.0 * lon_rad + 0.2)
    ) * (cos_lat**2)
    z_vals = (z_base + z_wave).astype(np.float64)

    return xr.Dataset(
        data_vars={
            "u": (
                ("latitude", "longitude"),
                u_vals,
                {
                    "standard_name": "eastward_wind",
                    "long_name": "Eastward wind component at 200 hPa",
                    "units": "m s-1",
                },
            ),
            "v": (
                ("latitude", "longitude"),
                v_vals,
                {
                    "standard_name": "northward_wind",
                    "long_name": "Northward wind component at 200 hPa",
                    "units": "m s-1",
                },
            ),
            "z": (
                ("latitude", "longitude"),
                z_vals,
                {
                    "standard_name": "geopotential",
                    "long_name": "Geopotential at 200 hPa",
                    "units": "m2 s-2",
                },
            ),
        },
        coords={"latitude": latitude, "longitude": longitude},
        attrs={
            "Conventions": "CF-1.8",
            "title": "Skyborn synthetic global 200 hPa wind and geopotential",
            "source": "skyborn.datasets.example_wind",
            "pressure_level_hPa": 200.0,
            "seed": seed,
        },
    )


def example_masked_field(
    nlat: int = 37,
    nlon: int = 72,
    *,
    seed: int = 42,
) -> xr.Dataset:
    """Generate a synthetic global dataset with deterministic missing-value gaps.

    Provides a smooth global surface temperature field (``temperature``) and
    paired wind components (``u``, ``v``) with satellite-swath and rectangular
    ``NaN`` gaps, ready for ``skyborn.gridfill.xarray.gridfill`` and
    ``skyborn.gridfill.xarray.gridfill_vector``.

    Parameters
    ----------
    nlat : int, default 37
        Number of regular latitude points spanning ``-90`` to ``90`` degrees
        north.
    nlon : int, default 72
        Number of regular longitude points spanning ``0`` to ``360`` degrees
        east (endpoint excluded).
    seed : int, default 42
        Fixed random seed for deterministic perturbations.

    Returns
    -------
    xarray.Dataset
        CF-1.8 annotated dataset with coordinates ``latitude (nlat,)`` and
        ``longitude (nlon,)`` and data variables:

        - ``temperature`` (``K``): Surface air temperature with ``NaN`` gaps.
        - ``u`` (``m s-1``): Eastward wind with ``NaN`` gaps.
        - ``v`` (``m s-1``): Northward wind with ``NaN`` gaps.
        - ``missing_mask`` (``1``): Boolean mask where ``True`` marks missing cells.

    Notes
    -----
    Recommended tutorial: ``gridfill_tutorial``.

    Examples
    --------
    >>> import skyborn
    >>> ds = skyborn.datasets.example_masked_field()
    >>> int(ds["missing_mask"].sum()) > 0
    True
    """
    wind_ds = example_wind(nlat=nlat, nlon=nlon, seed=seed)
    latitude = wind_ds.coords["latitude"]
    longitude = wind_ds.coords["longitude"]

    lat_deg = latitude.values[:, np.newaxis]
    lon_rad = np.deg2rad(longitude.values)[np.newaxis, :]
    lat_rad = np.deg2rad(lat_deg)

    rng = np.random.default_rng(seed + 101)
    temp_vals = (
        273.15
        + 26.0 * (np.cos(lat_rad) ** 1.4)
        - 16.0 * (np.sin(lat_rad) ** 2)
        + 3.2 * np.cos(lon_rad - 0.5) * np.cos(lat_rad)
        + rng.normal(0.0, 0.25, size=(nlat, nlon))
    ).astype(np.float64)

    # Create deterministic missing-value patches and a diagonal swath
    lat_grid, lon_grid = np.meshgrid(latitude.values, longitude.values, indexing="ij")
    patch_1 = (
        (lat_grid >= -15.0)
        & (lat_grid <= 15.0)
        & (lon_grid >= 110.0)
        & (lon_grid <= 150.0)
    )
    patch_2 = (
        (lat_grid >= 25.0)
        & (lat_grid <= 45.0)
        & (lon_grid >= 230.0)
        & (lon_grid <= 270.0)
    )
    swath = np.abs((lon_grid - 35.0) - 0.8 * lat_grid) <= 8.0
    missing_mask = (patch_1 | patch_2 | swath) & (np.abs(lat_grid) < 75.0)

    temp_masked = temp_vals.copy()
    temp_masked[missing_mask] = np.nan

    u_masked = wind_ds["u"].values.copy()
    v_masked = wind_ds["v"].values.copy()
    u_masked[missing_mask] = np.nan
    v_masked[missing_mask] = np.nan

    return xr.Dataset(
        data_vars={
            "temperature": (
                ("latitude", "longitude"),
                temp_masked,
                {
                    "standard_name": "air_temperature",
                    "long_name": "Surface air temperature with missing-value gaps",
                    "units": "K",
                },
            ),
            "u": (
                ("latitude", "longitude"),
                u_masked,
                {
                    "standard_name": "eastward_wind",
                    "long_name": "Eastward wind with missing-value gaps",
                    "units": "m s-1",
                },
            ),
            "v": (
                ("latitude", "longitude"),
                v_masked,
                {
                    "standard_name": "northward_wind",
                    "long_name": "Northward wind with missing-value gaps",
                    "units": "m s-1",
                },
            ),
            "missing_mask": (
                ("latitude", "longitude"),
                missing_mask,
                {
                    "long_name": "Boolean mask indicating missing grid cells",
                    "units": "1",
                },
            ),
        },
        coords={"latitude": latitude, "longitude": longitude},
        attrs={
            "Conventions": "CF-1.8",
            "title": "Skyborn synthetic masked fields for gridfill workflows",
            "source": "skyborn.datasets.example_masked_field",
            "seed": seed,
        },
    )


def example_monthly_series(
    n_years: int = 20,
    nlat: int = 19,
    nlon: int = 36,
    *,
    seed: int = 42,
) -> xr.Dataset:
    """Generate a synthetic monthly gridded time series for Mann-Kendall trends.

    Creates ``n_years * 12`` monthly time steps of precipitation (``precip``)
    and 2-meter air temperature (``t2m``) with realistic latitude-dependent
    climatology, seasonal cycles, spatially coherent linear trends, and
    deterministic noise. Designed for ``skyborn.calc.mann_kendall``.

    Parameters
    ----------
    n_years : int, default 20
        Number of years of monthly data (must be ``>= 2``; default ``20`` gives
        ``240`` monthly steps starting at ``2000-01-01``).
    nlat : int, default 19
        Number of regular latitude points spanning ``-90`` to ``90`` degrees
        north (default ``19`` gives 10-degree spacing).
    nlon : int, default 36
        Number of regular longitude points spanning ``0`` to ``360`` degrees
        east (endpoint excluded; default ``36`` gives 10-degree spacing).
    seed : int, default 42
        Fixed random seed for deterministic noise.

    Returns
    -------
    xarray.Dataset
        CF-1.8 annotated dataset with coordinates ``time (n_years * 12,)``,
        ``latitude (nlat,)``, and ``longitude (nlon,)`` and data variables:

        - ``precip`` (``mm day-1``): Monthly mean precipitation rate.
        - ``t2m`` (``K``): Monthly mean 2-meter air temperature.

    Notes
    -----
    Recommended tutorial: ``mann_kendall_tutorial``.

    Examples
    --------
    >>> import skyborn
    >>> ds = skyborn.datasets.example_monthly_series()
    >>> ds["precip"].dims
    ('time', 'latitude', 'longitude')
    """
    if n_years < 2:
        raise ValueError(f"n_years must be >= 2 for trend analysis, got {n_years}")

    latitude, longitude = _make_lat_lon_coords(nlat, nlon)
    n_months = n_years * 12
    time_index = pd.date_range("2000-01-01", periods=n_months, freq="MS")
    time_coord = xr.DataArray(
        time_index,
        dims=("time",),
        attrs={
            "standard_name": "time",
            "long_name": "Time",
            "axis": "T",
        },
    )

    t_years = np.arange(n_months, dtype=np.float64)[:, np.newaxis, np.newaxis] / 12.0
    month_phase = 2.0 * np.pi * t_years
    lat_rad = np.deg2rad(latitude.values)[np.newaxis, :, np.newaxis]
    lon_rad = np.deg2rad(longitude.values)[np.newaxis, np.newaxis, :]

    rng = np.random.default_rng(seed)

    # Precipitation: ITCZ maximum + seasonal migration + planted regional trend
    precip_clim = 1.2 + 5.8 * np.exp(-((lat_rad / 0.35) ** 2))
    precip_season = 1.6 * np.sin(month_phase) * np.sin(lat_rad)
    precip_trend = (
        0.045 * np.cos(2.0 * lon_rad) * np.cos(lat_rad) + 0.015
    ) * t_years
    precip_noise = rng.normal(0.0, 0.35, size=(n_months, nlat, nlon))
    precip_vals = np.clip(
        precip_clim + precip_season + precip_trend + precip_noise,
        0.0,
        None,
    ).astype(np.float64)

    # Surface temperature: pole-to-equator gradient + seasonal cycle + warming trend
    t2m_clim = 299.0 - 42.0 * (np.sin(lat_rad) ** 2)
    t2m_season = -11.0 * np.cos(month_phase) * np.sin(lat_rad)
    t2m_trend = (0.025 + 0.02 * (np.sin(lat_rad) ** 2)) * t_years
    t2m_noise = rng.normal(0.0, 0.45, size=(n_months, nlat, nlon))
    t2m_vals = (t2m_clim + t2m_season + t2m_trend + t2m_noise).astype(np.float64)

    return xr.Dataset(
        data_vars={
            "precip": (
                ("time", "latitude", "longitude"),
                precip_vals,
                {
                    "standard_name": "precipitation_flux",
                    "long_name": "Synthetic monthly precipitation rate",
                    "units": "mm day-1",
                },
            ),
            "t2m": (
                ("time", "latitude", "longitude"),
                t2m_vals,
                {
                    "standard_name": "air_temperature",
                    "long_name": "Synthetic monthly 2-meter air temperature",
                    "units": "K",
                },
            ),
        },
        coords={
            "time": time_coord,
            "latitude": latitude,
            "longitude": longitude,
        },
        attrs={
            "Conventions": "CF-1.8",
            "title": "Skyborn synthetic monthly gridded climate time series",
            "source": "skyborn.datasets.example_monthly_series",
            "seed": seed,
        },
    )


def example_emergent_constraint(
    n_models: int = 24,
    *,
    seed: int = 42,
) -> xr.Dataset:
    """Generate a synthetic CMIP6-like multi-model ensemble for emergent constraints.

    Produces a correlated ensemble of historical observable metrics
    (``historical_metric``) and future Equilibrium Climate Sensitivity targets
    (``ecs``) together with an observational mean and standard deviation
    (``obs_mean``, ``obs_std``). Directly compatible with
    ``skyborn.calc.emergent_constraints``.

    Parameters
    ----------
    n_models : int, default 24
        Number of climate models in the synthetic ensemble (must be ``>= 3``).
    seed : int, default 42
        Fixed random seed for deterministic ensemble generation.

    Returns
    -------
    xarray.Dataset
        CF-1.8 annotated dataset indexed by ``model (n_models,)`` containing:

        - ``historical_metric`` (``K``): Inter-model historical temperature
          variability metric used as the emergent constraint predictor.
        - ``ecs`` (``K``): Equilibrium Climate Sensitivity target across models.
        - ``obs_mean`` (``K``): Scalar observational mean of the constraint metric.
        - ``obs_std`` (``K``): Scalar observational 1-sigma uncertainty.

    Notes
    -----
    Recommended tutorial: ``ecs_emergent_constraints``.

    Examples
    --------
    >>> import skyborn
    >>> ds = skyborn.datasets.example_emergent_constraint()
    >>> ds.sizes["model"]
    24
    """
    if n_models < 3:
        raise ValueError(
            f"n_models must be >= 3 for emergent constraints, got {n_models}"
        )

    rng = np.random.default_rng(seed)
    model_names = np.array([f"MODEL-{idx + 1:02d}" for idx in range(n_models)])

    historical_metric = np.sort(rng.normal(loc=0.72, scale=0.18, size=n_models))
    ecs_vals = (
        1.45 + 3.25 * historical_metric + rng.normal(loc=0.0, scale=0.28, size=n_models)
    )
    obs_mean = 0.62
    obs_std = 0.08

    model_coord = xr.DataArray(
        model_names,
        dims=("model",),
        attrs={"long_name": "Climate model identifier"},
    )

    return xr.Dataset(
        data_vars={
            "historical_metric": (
                ("model",),
                historical_metric.astype(np.float64),
                {
                    "long_name": "Historical temperature variability metric",
                    "units": "K",
                },
            ),
            "ecs": (
                ("model",),
                ecs_vals.astype(np.float64),
                {
                    "long_name": "Equilibrium Climate Sensitivity",
                    "units": "K",
                },
            ),
            "obs_mean": (
                (),
                np.float64(obs_mean),
                {
                    "long_name": "Observational mean of historical metric",
                    "units": "K",
                },
            ),
            "obs_std": (
                (),
                np.float64(obs_std),
                {
                    "long_name": "Observational 1-sigma uncertainty of metric",
                    "units": "K",
                },
            ),
        },
        coords={"model": model_coord},
        attrs={
            "Conventions": "CF-1.8",
            "title": "Skyborn synthetic multi-model emergent constraint ensemble",
            "source": "skyborn.datasets.example_emergent_constraint",
            "seed": seed,
        },
    )


_DATASET_BUILDERS: dict[str, Callable[..., xr.Dataset]] = {
    "example_emergent_constraint": example_emergent_constraint,
    "example_masked_field": example_masked_field,
    "example_monthly_series": example_monthly_series,
    "example_wind": example_wind,
}


def list_datasets() -> list[str]:
    """Return sorted names of all built-in offline synthetic datasets.

    Returns
    -------
    list of str
        Sorted list of generator names accepted by :func:`load_dataset`.

    Examples
    --------
    >>> import skyborn
    >>> "example_wind" in skyborn.datasets.list_datasets()
    True
    """
    return sorted(_DATASET_BUILDERS)


def load_dataset(name: str, **kwargs: Any) -> xr.Dataset:
    """Load a built-in synthetic dataset by name.

    Parameters
    ----------
    name : str
        Dataset name from :func:`list_datasets` (e.g. ``"example_wind"``).
    **kwargs : Any
        Optional keyword arguments forwarded to the underlying generator.

    Returns
    -------
    xarray.Dataset
        CF-1.8 annotated synthetic dataset.

    Raises
    ------
    ValueError
        If ``name`` is not a registered dataset.
    """
    builder = _DATASET_BUILDERS.get(name)
    if builder is None:
        available = ", ".join(sorted(_DATASET_BUILDERS))
        raise ValueError(
            f"Unknown dataset {name!r}. Available datasets: {available}"
        )
    return builder(**kwargs)
