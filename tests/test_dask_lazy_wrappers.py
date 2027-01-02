"""Tests for lazy Dask wrappers in vertical interpolation and Mann-Kendall."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from skyborn.calc.mann_kendall import mann_kendall_xarray
from skyborn.interp.interpolation import (
    delta_pressure_hybrid,
    geopotential_height_at_hybrid_levels,
    interp_hybrid_to_pressure,
    interp_pressure_1d,
    interp_sigma_to_hybrid,
    interp_to_isentropic,
    pressure_at_hybrid_levels,
)

dask = pytest.importorskip("dask")
da = pytest.importorskip("dask.array")
from dask.callbacks import Callback  # noqa: E402


class _ComputeCounter(Callback):
    """Dask scheduler callback that counts how many computations were triggered."""

    def __init__(self) -> None:
        self.count = 0

    def _start(self, dsk) -> None:
        self.count += 1


def _assert_dataarray_matches(lazy_result: xr.DataArray, eager_result: xr.DataArray):
    assert isinstance(lazy_result, xr.DataArray)
    assert lazy_result.chunks is not None
    assert lazy_result.dims == eager_result.dims
    assert lazy_result.shape == eager_result.shape
    assert lazy_result.name == eager_result.name
    assert lazy_result.attrs == eager_result.attrs
    assert set(lazy_result.coords) == set(eager_result.coords)
    for coord_name in eager_result.coords:
        np.testing.assert_allclose(
            np.asarray(lazy_result.coords[coord_name].values),
            np.asarray(eager_result.coords[coord_name].values),
            equal_nan=True,
        )
    computed = lazy_result.compute()
    assert computed.dtype == eager_result.dtype
    np.testing.assert_allclose(
        computed.values,
        eager_result.values,
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


def _hybrid_fixture():
    rng = np.random.default_rng(2027)
    ntime, nlev, nlat, nlon = 4, 5, 4, 6
    hyai = xr.DataArray(
        np.array([0.0, 0.05, 0.15, 0.25, 0.15, 0.0], dtype=np.float64),
        dims=("ilev",),
        coords={"ilev": np.arange(nlev + 1)},
    )
    hybi = xr.DataArray(
        np.array([0.0, 0.05, 0.2, 0.45, 0.75, 1.0], dtype=np.float64),
        dims=("ilev",),
        coords={"ilev": np.arange(nlev + 1)},
    )
    hyam = xr.DataArray(
        0.5 * (hyai.values[:-1] + hyai.values[1:]),
        dims=("lev",),
        coords={"lev": np.arange(nlev)},
    )
    hybm = xr.DataArray(
        0.5 * (hybi.values[:-1] + hybi.values[1:]),
        dims=("lev",),
        coords={"lev": np.arange(nlev)},
    )
    coords = {
        "time": np.arange(ntime),
        "lev": np.arange(nlev),
        "lat": np.linspace(-30.0, 30.0, nlat),
        "lon": np.linspace(0.0, 300.0, nlon),
    }
    ps = xr.DataArray(
        98000.0 + 3000.0 * rng.random((ntime, nlat, nlon)),
        dims=("time", "lat", "lon"),
        coords={k: coords[k] for k in ("time", "lat", "lon")},
        attrs={"units": "Pa"},
    )
    phis = xr.DataArray(
        1000.0 * rng.random((ntime, nlat, nlon)),
        dims=("time", "lat", "lon"),
        coords={k: coords[k] for k in ("time", "lat", "lon")},
        attrs={"units": "m**2 / s**2"},
    )
    temp_profile = np.linspace(210.0, 295.0, nlev)[None, :, None, None]
    temperature = xr.DataArray(
        temp_profile + rng.normal(scale=2.0, size=(ntime, nlev, nlat, nlon)),
        dims=("time", "lev", "lat", "lon"),
        coords=coords,
        name="T",
        attrs={"units": "K", "long_name": "air temperature"},
    )
    q = xr.DataArray(
        0.005 + 0.002 * rng.random((ntime, nlev, nlat, nlon)),
        dims=("time", "lev", "lat", "lon"),
        coords=coords,
        name="Q",
        attrs={"units": "kg/kg"},
    )
    return hyai, hybi, hyam, hybm, ps, phis, temperature, q


class TestLazyDaskVerticalInterpolation:
    """Verify lazy Dask execution across all seven vertical interpolation APIs."""

    def test_interp_pressure_1d_lazy_and_warns_when_chunked(self):
        p_in = xr.DataArray(
            np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 100.0]),
            dims=("plev",),
            name="p_in",
        )
        data = xr.DataArray(
            np.array([290.0, 280.0, 268.0, 250.0, 230.0, 200.0]),
            dims=("plev",),
            name="temp",
            attrs={"units": "K"},
        )
        p_out = xr.DataArray(
            np.array([925.0, 600.0, 200.0]),
            dims=("out_p",),
            attrs={"units": "hPa"},
        )

        eager = interp_pressure_1d(data, p_in, p_out, method="log")

        counter = _ComputeCounter()
        with counter:
            lazy = interp_pressure_1d(
                data.chunk({"plev": -1}),
                p_in.chunk({"plev": -1}),
                p_out,
                method="log",
            )
        assert counter.count == 0
        _assert_dataarray_matches(lazy, eager)

        counter_warn = _ComputeCounter()
        with counter_warn, pytest.warns(UserWarning, match="chunked along core"):
            lazy_rechunked = interp_pressure_1d(
                data.chunk({"plev": 2}),
                p_in.chunk({"plev": 3}),
                p_out,
                method="log",
            )
        assert counter_warn.count == 0
        _assert_dataarray_matches(lazy_rechunked, eager)

    def test_pressure_at_hybrid_levels_lazy(self):
        _, _, hyam, hybm, ps, _, _, _ = _hybrid_fixture()
        eager = pressure_at_hybrid_levels(ps, hyam, hybm, p0=100000.0)

        counter = _ComputeCounter()
        with counter:
            lazy = pressure_at_hybrid_levels(
                ps.chunk({"time": 2, "lat": 2, "lon": 3}),
                hyam,
                hybm,
                p0=100000.0,
            )
        assert counter.count == 0
        _assert_dataarray_matches(lazy, eager)

    def test_delta_pressure_hybrid_lazy(self):
        hyai, hybi, _, _, ps, _, _, _ = _hybrid_fixture()
        eager = delta_pressure_hybrid(ps, hyai, hybi, p0=100000.0)

        counter = _ComputeCounter()
        with counter:
            lazy = delta_pressure_hybrid(
                ps.chunk({"time": 2, "lat": 2, "lon": 3}),
                hyai,
                hybi,
                p0=100000.0,
            )
        assert counter.count == 0
        _assert_dataarray_matches(lazy, eager)

    def test_geopotential_height_at_hybrid_levels_lazy_and_warns_split_lev(self):
        hyai, hybi, hyam, hybm, ps, phis, temperature, q = _hybrid_fixture()
        eager = geopotential_height_at_hybrid_levels(
            temperature, q, ps, phis, hyai, hybi, hyam, hybm, p0=100000.0
        )

        counter = _ComputeCounter()
        with counter:
            lazy = geopotential_height_at_hybrid_levels(
                temperature.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                q.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                ps.chunk({"time": 2, "lat": 2, "lon": 3}),
                phis.chunk({"time": 2, "lat": 2, "lon": 3}),
                hyai,
                hybi,
                hyam,
                hybm,
                p0=100000.0,
            )
        assert counter.count == 0
        _assert_dataarray_matches(lazy, eager)

        counter_warn = _ComputeCounter()
        with counter_warn, pytest.warns(UserWarning, match="'lev'"):
            lazy_split = geopotential_height_at_hybrid_levels(
                temperature.chunk({"time": 2, "lev": 2, "lat": 2, "lon": 3}),
                q.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                ps.chunk({"time": 2, "lat": 2, "lon": 3}),
                phis,
                hyai,
                hybi,
                hyam,
                hybm,
                p0=100000.0,
            )
        assert counter_warn.count == 0
        _assert_dataarray_matches(lazy_split, eager)

    @pytest.mark.parametrize(
        ("extrapolate", "variable"),
        [
            (False, None),
            (True, "other"),
            (True, "temperature"),
            (True, "geopotential"),
        ],
    )
    def test_interp_hybrid_to_pressure_lazy_and_extrapolation(
        self, extrapolate, variable
    ):
        _, _, hyam, hybm, ps, phis, temperature, _ = _hybrid_fixture()
        new_levels = np.array([100000.0, 85000.0, 50000.0, 20000.0])
        t_bot = temperature.isel(lev=-1, drop=True)
        kwargs = dict(
            hyam=hyam,
            hybm=hybm,
            p0=100000.0,
            new_levels=new_levels,
            lev_dim="lev",
            method="log",
            extrapolate=extrapolate,
            variable=variable,
        )
        if variable in ("temperature", "geopotential"):
            kwargs["t_bot"] = t_bot
            kwargs["phi_sfc"] = phis

        eager = interp_hybrid_to_pressure(temperature, ps, **kwargs)

        lazy_kwargs = dict(kwargs)
        if "t_bot" in lazy_kwargs:
            lazy_kwargs["t_bot"] = t_bot.chunk({"time": 2, "lat": 2, "lon": 3})
            lazy_kwargs["phi_sfc"] = phis.chunk({"time": 2, "lat": 2, "lon": 3})

        counter = _ComputeCounter()
        with counter:
            lazy = interp_hybrid_to_pressure(
                temperature.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                ps.chunk({"time": 2, "lat": 2, "lon": 3}),
                **lazy_kwargs,
            )
        assert counter.count == 0
        _assert_dataarray_matches(lazy, eager)

    def test_interp_to_isentropic_lazy_and_warns_split_lev(self):
        _, _, hyam, hybm, ps, _, temperature, q = _hybrid_fixture()
        pressure = pressure_at_hybrid_levels(ps, hyam, hybm, p0=100000.0)
        theta_levels = np.array([300.0, 320.0, 340.0])

        eager = interp_to_isentropic(
            q, temperature, pressure, theta_levels, lev_dim="lev"
        )

        counter = _ComputeCounter()
        with counter:
            lazy = interp_to_isentropic(
                q.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                temperature.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                pressure.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                theta_levels,
                lev_dim="lev",
            )
        assert counter.count == 0
        _assert_dataarray_matches(lazy, eager)

        counter_warn = _ComputeCounter()
        with counter_warn, pytest.warns(UserWarning, match="'lev'"):
            lazy_split = interp_to_isentropic(
                q.chunk({"time": 2, "lev": 2, "lat": 2, "lon": 3}),
                temperature.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                pressure.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                theta_levels,
                lev_dim="lev",
            )
        assert counter_warn.count == 0
        _assert_dataarray_matches(lazy_split, eager)

    def test_interp_sigma_to_hybrid_lazy_and_warns_split_lev(self):
        _, _, hyam, hybm, ps, _, temperature, _ = _hybrid_fixture()
        sig_coords = xr.DataArray(
            np.array([0.1, 0.3, 0.5, 0.75, 0.95], dtype=np.float64),
            dims=("lev",),
        )
        eager = interp_sigma_to_hybrid(
            temperature, sig_coords, ps, hyam, hybm, p0=100000.0, lev_dim="lev"
        )

        counter = _ComputeCounter()
        with counter:
            lazy = interp_sigma_to_hybrid(
                temperature.chunk({"time": 2, "lev": -1, "lat": 2, "lon": 3}),
                sig_coords,
                ps.chunk({"time": 2, "lat": 2, "lon": 3}),
                hyam,
                hybm,
                p0=100000.0,
                lev_dim="lev",
            )
        assert counter.count == 0
        _assert_dataarray_matches(lazy, eager)

        counter_warn = _ComputeCounter()
        with counter_warn, pytest.warns(UserWarning, match="'lev'"):
            lazy_split = interp_sigma_to_hybrid(
                temperature.chunk({"time": 2, "lev": 2, "lat": 2, "lon": 3}),
                sig_coords,
                ps.chunk({"time": 2, "lat": 2, "lon": 3}),
                hyam,
                hybm,
                p0=100000.0,
                lev_dim="lev",
            )
        assert counter_warn.count == 0
        _assert_dataarray_matches(lazy_split, eager)

    def test_eager_inputs_stay_eager(self):
        _, _, hyam, hybm, ps, _, temperature, _ = _hybrid_fixture()
        res = interp_hybrid_to_pressure(
            temperature,
            ps,
            hyam,
            hybm,
            new_levels=np.array([85000.0, 50000.0]),
            lev_dim="lev",
        )
        assert res.chunks is None


class TestLazyDaskMannKendall:
    """Verify lazy Dask execution for ungrouped and grouped Mann-Kendall tests."""

    @pytest.mark.parametrize("method", ["theilslopes", "linregress"])
    def test_mann_kendall_xarray_lazy_ungrouped_zero_compute(self, method):
        rng = np.random.default_rng(42)
        arr = rng.normal(size=(24, 6, 8)) + np.linspace(0.0, 2.0, 24)[:, None, None]
        arr[2, 1, 3] = np.nan
        data = xr.DataArray(
            arr,
            dims=("time", "lat", "lon"),
            coords={"time": np.arange(24), "lat": np.arange(6), "lon": np.arange(8)},
        )

        eager = mann_kendall_xarray(data, dim="time", method=method, use_dask=False)

        counter = _ComputeCounter()
        with counter:
            lazy = mann_kendall_xarray(
                data.chunk({"time": -1, "lat": 3, "lon": 4}),
                dim="time",
                method=method,
                use_dask=True,
            )
        assert counter.count == 0
        assert isinstance(lazy, xr.Dataset)
        for var_name in ("trend", "h", "p", "z", "tau", "std_error"):
            assert lazy[var_name].chunks is not None

        computed = lazy.compute()
        assert computed["h"].dtype == bool
        np.testing.assert_array_equal(computed["h"].values, eager["h"].values)
        for var_name in ("trend", "p", "z", "tau", "std_error"):
            np.testing.assert_allclose(
                computed[var_name].values,
                eager[var_name].values,
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )

    def test_mann_kendall_xarray_warns_when_time_chunked(self):
        rng = np.random.default_rng(99)
        arr = rng.normal(size=(16, 4, 4)) + np.linspace(0.0, 1.5, 16)[:, None, None]
        data = xr.DataArray(arr, dims=("time", "lat", "lon"))

        eager = mann_kendall_xarray(data, dim="time", use_dask=False)
        counter = _ComputeCounter()
        with counter, pytest.warns(UserWarning, match="'time'"):
            lazy = mann_kendall_xarray(
                data.chunk({"time": 4, "lat": 2, "lon": 2}),
                dim="time",
                use_dask=True,
            )
        assert counter.count == 0
        computed = lazy.compute()
        np.testing.assert_array_equal(computed["h"].values, eager["h"].values)
        np.testing.assert_allclose(
            computed["trend"].values, eager["trend"].values, atol=1e-12, equal_nan=True
        )

    @pytest.mark.parametrize(
        "test_name", ["multivariate", "regional", "correlated_multivariate"]
    )
    def test_mann_kendall_xarray_grouped_lazy_and_matches_eager(self, test_name):
        rng = np.random.default_rng(7)
        arr = (
            rng.normal(size=(14, 3, 4, 6))
            + np.linspace(0.0, 1.8, 14)[:, None, None, None]
        )
        data = xr.DataArray(
            arr,
            dims=("time", "member", "lat", "lon"),
            coords={
                "time": np.arange(14),
                "member": ["a", "b", "c"],
                "lat": np.arange(4),
                "lon": np.arange(6),
            },
        )

        eager = mann_kendall_xarray(
            data, dim="time", group_dim="member", test=test_name, use_dask=False
        )

        counter = _ComputeCounter()
        with counter:
            lazy = mann_kendall_xarray(
                data.chunk({"time": -1, "member": -1, "lat": 2, "lon": 3}),
                dim="time",
                group_dim="member",
                test=test_name,
                use_dask=True,
            )
        assert counter.count == 0
        for var_name in ("trend", "h", "p", "z", "tau", "std_error"):
            assert lazy[var_name].chunks is not None

        computed = lazy.compute()
        assert computed.attrs == eager.attrs
        assert computed["h"].dtype == bool
        np.testing.assert_array_equal(computed["h"].values, eager["h"].values)
        for var_name in ("trend", "p", "z", "tau", "std_error"):
            np.testing.assert_allclose(
                computed[var_name].values,
                eager[var_name].values,
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )

    def test_mann_kendall_xarray_grouped_scalar_and_split_group_dim_warns(self):
        rng = np.random.default_rng(11)
        arr = rng.normal(size=(12, 4)) + np.linspace(0.0, 1.5, 12)[:, None]
        data = xr.DataArray(
            arr,
            dims=("time", "station"),
            coords={"time": np.arange(12), "station": np.arange(4)},
        )

        eager = mann_kendall_xarray(
            data, dim="time", group_dim="station", test="regional", use_dask=False
        )

        counter = _ComputeCounter()
        with counter, pytest.warns(UserWarning, match="'station'"):
            lazy = mann_kendall_xarray(
                data.chunk({"time": -1, "station": 2}),
                dim="time",
                group_dim="station",
                test="regional",
                use_dask=True,
            )
        assert counter.count == 0
        for var_name in ("trend", "h", "p", "z", "tau", "std_error"):
            assert lazy[var_name].chunks is not None
            assert lazy[var_name].dims == ()

        computed = lazy.compute()
        assert bool(computed["h"].values) == bool(eager["h"].values)
        for var_name in ("trend", "p", "z", "tau", "std_error"):
            np.testing.assert_allclose(
                computed[var_name].values,
                eager[var_name].values,
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )
