"""Tests for unified type-aware xarray auto-dispatch across core entry points."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import numpy.ma as ma
import pytest
import xarray as xr

import skyborn
from skyborn._xarray_dispatch import any_xarray_dataarray, is_xarray_dataarray


class TestLazyImportAndDispatchHelper:
    """Ensure top-level import stays lightweight and dispatch helpers work."""

    def test_import_skyborn_does_not_import_xarray_in_fresh_subprocess(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys, skyborn; "
                    "assert 'xarray' not in sys.modules, "
                    "'xarray was eagerly imported'; "
                    "from skyborn._xarray_dispatch import "
                    "is_xarray_dataarray, any_xarray_dataarray; "
                    "assert not is_xarray_dataarray([1, 2, 3]); "
                    "assert not any_xarray_dataarray(1, 'a'); "
                    "assert 'xarray' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_dispatch_helper_detects_dataarray(self):
        da = xr.DataArray([1.0, 2.0], dims=["x"])
        arr = np.array([1.0, 2.0])
        assert is_xarray_dataarray(da) is True
        assert is_xarray_dataarray(arr) is False
        assert any_xarray_dataarray(arr, da) is True
        assert any_xarray_dataarray(arr, 1.0) is False


class TestPotentialIntensityAutoDispatch:
    """Verify skyborn.potential_intensity auto-dispatches NumPy and xarray inputs."""

    @staticmethod
    def _sample_profile():
        p_levels = np.array(
            [1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0],
            dtype=np.float64,
        )
        temperature = np.array(
            [300.0, 295.0, 290.0, 280.0, 265.0, 240.0, 220.0, 200.0],
            dtype=np.float64,
        )
        mixing_ratio = np.array(
            [0.018, 0.015, 0.012, 0.008, 0.004, 0.001, 0.0002, 0.00005],
            dtype=np.float64,
        )
        return 302.0, 101325.0, p_levels, temperature, mixing_ratio

    def test_profile_numpy_and_xarray_dispatch(self):
        sst, psl, p_levels, temp, mixr = self._sample_profile()

        np_res = skyborn.potential_intensity(sst, psl, p_levels, temp, mixr)
        assert isinstance(np_res, tuple)
        assert len(np_res) == 3

        p_da = xr.DataArray(p_levels, dims=["level"], coords={"level": p_levels})
        t_da = xr.DataArray(temp, dims=["level"], coords={"level": p_levels})
        q_da = xr.DataArray(mixr, dims=["level"], coords={"level": p_levels})
        sst_da = xr.DataArray(sst)
        psl_da = xr.DataArray(psl)

        xr_res = skyborn.potential_intensity(sst_da, psl_da, p_da, t_da, q_da)
        assert isinstance(xr_res, xr.Dataset)
        assert np.isclose(float(xr_res["min_pressure"]), float(np_res[0]))
        assert np.isclose(float(xr_res["pi"]), float(np_res[1]))

        # Scalar sst/psl with 1D profile DataArrays also works
        xr_scalar_res = skyborn.calc.potential_intensity(sst, psl, p_da, t_da, q_da)
        assert isinstance(xr_scalar_res, xr.Dataset)

    def test_gridded_3d_xarray_preserves_coords(self):
        sst, psl, p_levels, temp, mixr = self._sample_profile()
        lats = np.array([15.0, 20.0])
        lons = np.array([120.0, 125.0, 130.0])

        sst_3d = np.full((2, 3), sst)
        psl_3d = np.full((2, 3), psl)
        temp_3d = np.broadcast_to(temp[:, None, None], (len(p_levels), 2, 3)).copy()
        mixr_3d = np.broadcast_to(mixr[:, None, None], (len(p_levels), 2, 3)).copy()

        sst_da = xr.DataArray(
            sst_3d, dims=["lat", "lon"], coords={"lat": lats, "lon": lons}
        )
        psl_da = xr.DataArray(
            psl_3d, dims=["lat", "lon"], coords={"lat": lats, "lon": lons}
        )
        p_da = xr.DataArray(p_levels, dims=["level"], coords={"level": p_levels})
        t_da = xr.DataArray(
            temp_3d,
            dims=["level", "lat", "lon"],
            coords={"level": p_levels, "lat": lats, "lon": lons},
        )
        q_da = xr.DataArray(
            mixr_3d,
            dims=["level", "lat", "lon"],
            coords={"level": p_levels, "lat": lats, "lon": lons},
        )

        ds = skyborn.potential_intensity(sst_da, psl_da, p_da, t_da, q_da)
        assert isinstance(ds, xr.Dataset)
        assert ds["pi"].dims == ("lat", "lon")
        np.testing.assert_array_equal(ds.coords["lat"].values, lats)
        np.testing.assert_array_equal(ds.coords["lon"].values, lons)

    def test_mixed_invalid_arguments_raise_type_error(self):
        sst, psl, p_levels, temp, mixr = self._sample_profile()
        t_da = xr.DataArray(temp, dims=["level"], coords={"level": p_levels})
        p_da = xr.DataArray(p_levels, dims=["level"], coords={"level": p_levels})
        q_da = xr.DataArray(mixr, dims=["level"], coords={"level": p_levels})

        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            skyborn.potential_intensity(sst, psl, p_levels, t_da, mixr)

        with pytest.raises(TypeError, match="actual_levels is only supported"):
            skyborn.potential_intensity(sst, psl, p_da, t_da, q_da, actual_levels=5)


class TestGridfillAutoDispatch:
    """Verify skyborn.fill auto-dispatches MaskedArray and xarray.DataArray inputs."""

    @staticmethod
    def _sample_grid():
        lat = np.linspace(-30.0, 30.0, 8)
        lon = np.linspace(0.0, 35.0, 10)
        data = np.outer(np.cos(np.radians(lat)), np.sin(np.radians(lon))) + 2.0
        mask = np.zeros_like(data, dtype=bool)
        mask[3:5, 4:6] = True
        masked = ma.array(data, mask=mask)
        data_nan = data.copy()
        data_nan[mask] = np.nan
        da = xr.DataArray(
            data_nan,
            dims=["lat", "lon"],
            coords={"lat": lat, "lon": lon},
            attrs={"units": "K", "long_name": "Temperature"},
        )
        return masked, da

    def test_numpy_and_xarray_dispatch(self):
        masked, da = self._sample_grid()

        filled_np, converged = skyborn.fill(masked, 1, 0, 1e-4)
        assert isinstance(filled_np, np.ndarray)
        assert isinstance(converged, np.ndarray)
        assert bool(converged[0]) is True

        filled_kw = skyborn.fill(da, eps=1e-4)
        assert isinstance(filled_kw, xr.DataArray)
        assert filled_kw.dims == da.dims
        assert filled_kw.attrs["units"] == "K"
        np.testing.assert_allclose(filled_kw.values, filled_np, atol=1e-6)

        filled_pos = skyborn.fill(da, 1e-4)
        assert isinstance(filled_pos, xr.DataArray)
        np.testing.assert_allclose(filled_pos.values, filled_np, atol=1e-6)

        filled_pos_dims = skyborn.fill(da, 1e-4, "lon", "lat")
        assert isinstance(filled_pos_dims, xr.DataArray)
        np.testing.assert_allclose(filled_pos_dims.values, filled_np, atol=1e-6)

        filled_int_dims = skyborn.fill(da, 1, 0, 1e-4)
        assert isinstance(filled_int_dims, xr.DataArray)
        np.testing.assert_allclose(filled_int_dims.values, filled_np, atol=1e-6)

    def test_invalid_arguments_raise_type_error(self):
        masked, da = self._sample_grid()

        with pytest.raises(TypeError, match="missing required argument"):
            skyborn.fill(da)

        with pytest.raises(TypeError, match="multiple values for argument 'eps'"):
            skyborn.fill(da, 1e-4, eps=1e-3)

        with pytest.raises(TypeError, match="missing required arguments"):
            skyborn.fill(masked, 1, 0)

        with pytest.raises(TypeError, match="x_dim and y_dim are only supported"):
            skyborn.fill(masked, 1, 0, 1e-4, x_dim="lon")


class TestGeostrophicAutoDispatchAndExport:
    """Verify geostrophic_wind auto-dispatch and geostrophic.xarray submodule export."""

    @pytest.fixture(autouse=True)
    def _real_geostrophic_backend(self, monkeypatch):
        from importlib import import_module

        real_backend = import_module("skybornbackend.calc.geostrophic.geostrophicwind")
        monkeypatch.setitem(sys.modules, "geostrophicwind", real_backend)

    def test_geostrophic_xarray_submodule_exported(self):
        import skyborn.calc.geostrophic as geo

        assert hasattr(geo, "xarray")
        assert hasattr(geo.xarray, "geostrophic_wind")

    def test_geostrophic_wind_numpy_and_xarray_dispatch(self):
        lat = np.linspace(20.0, 60.0, 9)
        lon = np.linspace(0.0, 80.0, 11)
        lon2d, lat2d = np.meshgrid(lon, lat)
        z_np = 5500.0 - 15.0 * (lat2d - 40.0) + 5.0 * np.sin(np.radians(lon2d))

        ug_np, vg_np = skyborn.calc.geostrophic_wind(z_np, lon, lat, "yx")
        assert isinstance(ug_np, np.ndarray)
        assert isinstance(vg_np, np.ndarray)

        z_da = xr.DataArray(
            z_np,
            dims=["lat", "lon"],
            coords={"lat": lat, "lon": lon},
            attrs={"units": "m"},
        )
        ds = skyborn.calc.geostrophic_wind(z_da)
        assert isinstance(ds, xr.Dataset)
        assert ds["ug"].dims == ("lat", "lon")
        np.testing.assert_array_equal(ds.coords["lat"].values, lat)
        np.testing.assert_array_equal(ds.coords["lon"].values, lon)
        np.testing.assert_allclose(ds["ug"].values, ug_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ds["vg"].values, vg_np, rtol=1e-5, atol=1e-5)

        # Positional missing_value matching geostrophic.xarray.geostrophic_wind
        ds_pos = skyborn.calc.geostrophic_wind(z_da, -9999.0, False)
        assert isinstance(ds_pos, xr.Dataset)
        assert ds_pos.attrs["missing_value"] == -9999.0
        assert np.isnan(ds.attrs["missing_value"])

        # Reject duplicate positional and keyword missing_value
        with pytest.raises(
            TypeError, match="multiple values for argument 'missing_value'"
        ):
            skyborn.calc.geostrophic_wind(z_da, -9999.0, missing_value=-999.0)

        # Reject redundant NumPy coordinates for xarray input
        with pytest.raises(TypeError, match="automatically"):
            skyborn.calc.geostrophic_wind(z_da, lon, lat, "yx")

        # Reject missing NumPy required arguments
        with pytest.raises(TypeError, match="missing required arguments"):
            skyborn.calc.geostrophic_wind(z_np)


class TestTroposphereAutoDispatch:
    """Verify skyborn.calc.trop_wmo auto-dispatches NumPy and xarray inputs."""

    def test_trop_wmo_numpy_and_xarray_dispatch(self):
        levels = np.array(
            [10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 700.0, 850.0, 1000.0]
        )
        profile = np.array(
            [225.0, 220.0, 212.0, 205.0, 218.0, 232.0, 255.0, 272.0, 282.0, 290.0]
        )
        lat = np.array([20.0, 30.0])
        lon = np.array([100.0, 110.0, 120.0])
        temp_3d = np.broadcast_to(profile[:, None, None], (len(levels), 2, 3)).copy()
        temp_3d[:, 0, 0] = np.nan

        res_np = skyborn.calc.trop_wmo(temp_3d, levels, xdim=2, ydim=1, levdim=0)
        assert isinstance(res_np, dict)
        assert res_np["pressure"].shape == (2, 3)
        assert res_np["pressure"][0, 0] == -999.0

        temp_da = xr.DataArray(
            temp_3d,
            dims=["level", "lat", "lon"],
            coords={"level": levels, "lat": lat, "lon": lon},
            attrs={"units": "K"},
        )
        res_xr = skyborn.calc.trop_wmo(temp_da)
        assert isinstance(res_xr, xr.Dataset)
        assert res_xr["pressure"].dims == ("lat", "lon")
        np.testing.assert_array_equal(res_xr.coords["lat"].values, lat)
        np.testing.assert_array_equal(res_xr.coords["lon"].values, lon)
        assert np.isnan(res_xr.attrs["missing_value"])
        assert np.isnan(res_xr["pressure"].values[0, 0])
        np.testing.assert_allclose(
            res_xr["pressure"].values[1, :], res_np["pressure"][1, :]
        )

        res_xr_sentinel = skyborn.calc.trop_wmo(temp_da, missing_value=-999.0)
        np.testing.assert_allclose(
            res_xr_sentinel["pressure"].values, res_np["pressure"]
        )

        # Mixed invalid arguments
        p_da = xr.DataArray(levels, dims=["level"], coords={"level": levels})
        with pytest.raises(TypeError, match="Mixed NumPy temperature"):
            skyborn.calc.trop_wmo(temp_3d, p_da, xdim=2, ydim=1, levdim=0)

        with pytest.raises(TypeError, match="missing required arguments"):
            skyborn.calc.trop_wmo(temp_3d)


class TestCalculationsCoordinatePreservation:
    """Verify linear_regression and spatial_correlation preserve xarray coordinates."""

    def test_linear_regression_and_spatial_correlation_xarray_vs_numpy(self):
        rng = np.random.default_rng(42)
        t = np.arange(20, dtype=float)
        lat = np.array([-10.0, 0.0, 10.0])
        lon = np.array([100.0, 110.0, 120.0, 130.0])
        predictor_np = np.linspace(-1.0, 1.0, 20)
        data_np = 2.0 * predictor_np[:, None, None] + 0.1 * rng.standard_normal(
            (20, 3, 4)
        )

        # NumPy outputs remain np.ndarray
        slope_np, p_lr_np = skyborn.linear_regression(data_np, predictor_np)
        corr_np, p_sc_np = skyborn.spatial_correlation(data_np, predictor_np)
        assert isinstance(slope_np, np.ndarray)
        assert isinstance(p_lr_np, np.ndarray)
        assert isinstance(corr_np, np.ndarray)
        assert isinstance(p_sc_np, np.ndarray)

        # Xarray inputs preserve non-reduced dims, dimension coords, and scalar coords
        data_xr = xr.DataArray(
            data_np,
            dims=["time", "lat", "lon"],
            coords={"time": t, "lat": lat, "lon": lon, "level": 500.0},
        )
        pred_xr = xr.DataArray(predictor_np, dims=["time"], coords={"time": t})

        slope_xr, p_lr_xr = skyborn.linear_regression(data_xr, pred_xr)
        corr_xr, p_sc_xr = skyborn.spatial_correlation(data_xr, pred_xr)

        for da_out, arr_ref in (
            (slope_xr, slope_np),
            (p_lr_xr, p_lr_np),
            (corr_xr, corr_np),
            (p_sc_xr, p_sc_np),
        ):
            assert isinstance(da_out, xr.DataArray)
            assert da_out.dims == ("lat", "lon")
            assert "time" not in da_out.coords
            np.testing.assert_array_equal(da_out.coords["lat"].values, lat)
            np.testing.assert_array_equal(da_out.coords["lon"].values, lon)
            assert float(da_out.coords["level"]) == 500.0
            np.testing.assert_allclose(da_out.values, arr_ref)

        # Early-return all-NaN path also returns xr.DataArray with intact coords
        const_pred = np.ones(20)
        slope_nan, p_nan = skyborn.linear_regression(data_xr, const_pred)
        corr_nan, p_sc_nan = skyborn.spatial_correlation(data_xr, const_pred)
        assert isinstance(slope_nan, xr.DataArray) and slope_nan.dims == ("lat", "lon")
        assert isinstance(p_nan, xr.DataArray) and p_nan.dims == ("lat", "lon")
        assert isinstance(corr_nan, xr.DataArray) and corr_nan.dims == ("lat", "lon")
        assert isinstance(p_sc_nan, xr.DataArray) and p_sc_nan.dims == ("lat", "lon")


class TestGradientsXarraySupport:
    """Verify gradient functions preserve xarray metadata and resolve coords."""

    def test_all_four_gradient_functions_xarray_and_numpy(self):
        plev = np.array([100000.0, 85000.0, 50000.0, 20000.0])
        lat = np.linspace(-30.0, 30.0, 7)
        lon = np.linspace(0.0, 60.0, 9)
        p3, lat3, lon3 = np.meshgrid(plev, lat, lon, indexing="ij")
        field_np = 300.0 + 1e-4 * p3 + 0.5 * lat3 + 0.25 * lon3

        field_da = xr.DataArray(
            field_np,
            dims=["plev", "lat", "lon"],
            coords={"plev": plev, "lat": lat, "lon": lon},
            attrs={"units": "K", "long_name": "Air Temperature"},
            name="temperature",
        )

        # 1. calculate_gradient (auto-resolved coord + dim name)
        g_np = skyborn.calculate_gradient(field_np, lon, axis=-1)
        g_xr = skyborn.calculate_gradient(field_da, axis="lon")
        assert isinstance(g_np, np.ndarray)
        assert isinstance(g_xr, xr.DataArray)
        assert g_xr.dims == field_da.dims
        assert g_xr.attrs == field_da.attrs
        assert g_xr.name == "temperature"
        np.testing.assert_allclose(g_xr.values, g_np)

        # 2. calculate_meridional_gradient (auto-detected lat axis and coord)
        gm_np = skyborn.calculate_meridional_gradient(field_np, lat)
        gm_xr = skyborn.calculate_meridional_gradient(field_da)
        assert isinstance(gm_np, np.ndarray)
        assert isinstance(gm_xr, xr.DataArray)
        assert gm_xr.dims == field_da.dims
        assert gm_xr.attrs == field_da.attrs
        np.testing.assert_allclose(gm_xr.values, gm_np)

        # 3. calculate_vertical_gradient (auto-detected vertical axis and coord)
        gv_np = skyborn.calculate_vertical_gradient(field_np, plev)
        gv_xr = skyborn.calculate_vertical_gradient(field_da)
        assert isinstance(gv_np, np.ndarray)
        assert isinstance(gv_xr, xr.DataArray)
        assert gv_xr.dims == field_da.dims
        assert gv_xr.attrs == field_da.attrs
        np.testing.assert_allclose(gv_xr.values, gv_np)

        # 4. calculate_zonal_gradient (auto-detected lon & lat axes and coords)
        gz_np = skyborn.calculate_zonal_gradient(field_np, lon, lat)
        gz_xr = skyborn.calculate_zonal_gradient(field_da)
        assert isinstance(gz_np, np.ndarray)
        assert isinstance(gz_xr, xr.DataArray)
        assert gz_xr.dims == field_da.dims
        assert gz_xr.attrs == field_da.attrs
        np.testing.assert_allclose(gz_xr.values, gz_np)

    def test_gradients_missing_or_invalid_args(self):
        arr = np.ones((3, 4))
        with pytest.raises(TypeError, match="coordinates is required"):
            skyborn.calculate_gradient(arr)
        with pytest.raises(TypeError, match="latitudes is required"):
            skyborn.calculate_meridional_gradient(arr)
        with pytest.raises(TypeError, match="pressure is required"):
            skyborn.calculate_vertical_gradient(arr)
        with pytest.raises(TypeError, match="longitudes and latitudes are required"):
            skyborn.calculate_zonal_gradient(arr)

        da_no_coords = xr.DataArray(arr, dims=["a", "b"])
        with pytest.raises(ValueError, match="Could not find coordinates"):
            skyborn.calculate_gradient(da_no_coords)


class TestMannKendallAutoDispatch:
    """Verify Mann-Kendall entry points auto-dispatch xarray inputs."""

    def test_mann_kendall_test_auto_dispatch_and_alias(self):
        t = np.arange(25, dtype=float)
        y_1d = 0.2 * t + 0.01 * np.sin(t)

        res_np = skyborn.mann_kendall_test(y_1d)
        assert isinstance(res_np, dict)

        da_1d = xr.DataArray(y_1d, dims=["year"], coords={"year": t})
        res_xr_1d = skyborn.mann_kendall_test(da_1d)
        assert isinstance(res_xr_1d, xr.Dataset)
        assert np.isclose(float(res_xr_1d["trend"]), float(res_np["trend"]))

        lat = np.array([10.0, 20.0])
        lon = np.array([30.0, 40.0, 50.0])
        y_3d = np.broadcast_to(y_1d[:, None, None], (25, 2, 3)).copy()
        da_3d = xr.DataArray(
            y_3d,
            dims=["time", "lat", "lon"],
            coords={"time": t, "lat": lat, "lon": lon},
        )

        res_xr_3d = skyborn.mann_kendall_test(da_3d)
        res_alias = skyborn.mann_kendall_xarray(da_3d, dim="time")
        assert isinstance(res_xr_3d, xr.Dataset)
        assert res_xr_3d["trend"].dims == ("lat", "lon")
        np.testing.assert_array_equal(res_xr_3d.coords["lat"].values, lat)
        np.testing.assert_array_equal(res_xr_3d.coords["lon"].values, lon)
        np.testing.assert_allclose(res_xr_3d["trend"].values, res_alias["trend"].values)

    def test_partial_mann_kendall_test_auto_dispatch_and_alias(self):
        t = np.arange(25, dtype=float)
        cov_1d = np.sin(t * 0.4)
        y_1d = 0.25 * t + 0.3 * cov_1d

        res_np = skyborn.calc.partial_mann_kendall_test(y_1d, cov_1d)
        assert isinstance(res_np, dict)

        lat = np.array([10.0, 20.0])
        y_2d = np.stack([y_1d, y_1d * 1.1], axis=1)
        da_y = xr.DataArray(y_2d, dims=["time", "lat"], coords={"time": t, "lat": lat})
        da_cov = xr.DataArray(cov_1d, dims=["time"], coords={"time": t})

        res_xr = skyborn.calc.partial_mann_kendall_test(da_y, da_cov)
        res_alias = skyborn.calc.partial_mann_kendall_xarray(da_y, da_cov, dim="time")
        assert isinstance(res_xr, xr.Dataset)
        assert res_xr["trend"].dims == ("lat",)
        np.testing.assert_array_equal(res_xr.coords["lat"].values, lat)
        np.testing.assert_allclose(res_xr["trend"].values, res_alias["trend"].values)

        # Mixed invalid arguments
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            skyborn.calc.partial_mann_kendall_test(da_y, cov_1d)


class TestLazyPackageXarrayImports:
    """Verify importing core packages does not eagerly load xarray."""

    @pytest.mark.parametrize(
        "module_name",
        [
            "skyborn.gridfill",
            "skyborn.calc.GPI",
            "skyborn.calc.geostrophic",
            "skyborn.windspharm",
        ],
    )
    def test_importing_core_package_does_not_load_xarray(self, module_name: str):
        code = (
            f"import importlib, sys; "
            f"mod = importlib.import_module({module_name!r}); "
            f"assert 'xarray' not in sys.modules, "
            f"'xarray was eagerly imported by {module_name}'; "
            f"xr_sub = mod.xarray; "
            f"assert xr_sub.__name__ == '{module_name}.xarray'; "
            f"assert 'xarray' in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_dispatch_helpers_validation_and_kwargs(self):
        from skyborn._xarray_dispatch import (
            is_real_scalar,
            load_xarray_attr,
            reject_unsupported_kwargs,
            validate_all_xarray_dataarrays,
        )

        da = xr.DataArray([1.0, 2.0], dims=["x"])
        arr = np.array([1.0, 2.0])

        assert is_real_scalar(1) is True
        assert is_real_scalar(np.float64(2.5)) is True
        assert is_real_scalar(True) is False
        assert is_real_scalar(np.bool_(True)) is False
        assert is_real_scalar(arr) is False

        validate_all_xarray_dataarrays("demo", {"a": da, "b": da})
        validate_all_xarray_dataarrays(
            "demo", {"a": da, "s": 300.0}, allow_scalar_names=("s",)
        )
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            validate_all_xarray_dataarrays("demo", {"a": da, "b": arr})

        reject_unsupported_kwargs("demo", {"ok": 1}, ("bad",), context="NumPy inputs")
        with pytest.raises(TypeError, match="unsupported keyword argument"):
            reject_unsupported_kwargs(
                "demo", {"bad": 1}, ("bad",), context="NumPy inputs"
            )

        assert callable(load_xarray_attr("skyborn.gridfill", "gridfill"))


class TestSphericalGridfillAutoDispatch:
    """Verify skyborn.gridfill.gridfill and gridfill_vector xarray auto-dispatch."""

    @staticmethod
    def _sample_spherical_fields():
        lats = np.linspace(90.0, -90.0, 19)
        lons = np.linspace(0.0, 360.0, 36, endpoint=False)
        lon2d, lat2d = np.meshgrid(lons, lats)
        u_np = 10.0 * np.cos(np.radians(lat2d)) * np.sin(np.radians(lon2d))
        v_np = 5.0 * np.cos(np.radians(lat2d)) * np.cos(np.radians(lon2d))
        u_np[8:11, 15:18] = np.nan
        v_np[8:11, 15:18] = np.nan

        u_da = xr.DataArray(
            u_np.copy(),
            dims=["lat", "lon"],
            coords={"lat": lats, "lon": lons},
            attrs={"units": "m s-1", "long_name": "Zonal wind"},
            name="u",
        )
        v_da = xr.DataArray(
            v_np.copy(),
            dims=["lat", "lon"],
            coords={"lat": lats, "lon": lons},
            attrs={"units": "m s-1", "long_name": "Meridional wind"},
            name="v",
        )
        return lats, u_np, v_np, u_da, v_da

    def test_gridfill_numpy_and_xarray_dispatch(self):
        import importlib

        import skyborn.gridfill as gf
        from skyborn.gridfill import GridFillInfo, gridfill
        from skyborn.gridfill.xarray import gridfill as xr_gridfill

        lats, u_np, _, u_da, _ = self._sample_spherical_fields()

        # NumPy path
        filled_np, info_np = gridfill(u_np, lat=lats, return_info=True)
        assert isinstance(filled_np, np.ndarray)
        assert isinstance(info_np, GridFillInfo)
        assert np.isfinite(filled_np).all()

        # Xarray path matches skyborn.gridfill.xarray.gridfill
        filled_da, info_da = gridfill(u_da, return_info=True)
        expected_da, _ = xr_gridfill(u_da, return_info=True)
        assert isinstance(filled_da, xr.DataArray)
        assert isinstance(info_da, GridFillInfo)
        assert filled_da.dims == u_da.dims
        assert filled_da.attrs == u_da.attrs
        assert filled_da.name == u_da.name
        np.testing.assert_allclose(filled_da.values, expected_da.values)

        # _GUARDED_EXPORTS protects skyborn.gridfill.gridfill from shadowing
        submod = importlib.import_module("skyborn.gridfill.gridfill")
        assert gf.gridfill is gridfill
        assert gf.gridfill is not submod
        assert callable(gf.gridfill)

        # Unsupported kwargs raise clear TypeError
        with pytest.raises(TypeError, match="unsupported keyword argument"):
            gridfill(u_np, lat=lats, keep_attrs=True)
        with pytest.raises(TypeError, match="unsupported keyword argument"):
            gridfill(u_da, inplace=True)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            gridfill(
                u_np, lat=lats, mask=xr.DataArray(np.isnan(u_np), dims=["lat", "lon"])
            )

    def test_gridfill_vector_numpy_and_xarray_dispatch(self):
        from skyborn.gridfill import GridFillInfo, gridfill_vector
        from skyborn.gridfill.xarray import gridfill_vector as xr_gridfill_vector

        lats, u_np, v_np, u_da, v_da = self._sample_spherical_fields()

        # NumPy path
        u_f_np, v_f_np, info_np = gridfill_vector(
            u_np, v_np, lat=lats, return_info=True
        )
        assert isinstance(u_f_np, np.ndarray)
        assert isinstance(v_f_np, np.ndarray)
        assert isinstance(info_np, GridFillInfo)

        # Xarray path matches skyborn.gridfill.xarray.gridfill_vector
        u_f_da, v_f_da, info_da = gridfill_vector(u_da, v_da, return_info=True)
        u_exp, v_exp, _ = xr_gridfill_vector(u_da, v_da, return_info=True)
        assert isinstance(u_f_da, xr.DataArray)
        assert isinstance(v_f_da, xr.DataArray)
        assert isinstance(info_da, GridFillInfo)
        assert u_f_da.attrs == u_da.attrs
        assert v_f_da.attrs == v_da.attrs
        np.testing.assert_allclose(u_f_da.values, u_exp.values)
        np.testing.assert_allclose(v_f_da.values, v_exp.values)

        # Mixed inputs and unsupported kwargs raise clear TypeError
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            gridfill_vector(u_da, v_np)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            gridfill_vector(u_np, v_da)
        with pytest.raises(TypeError, match="unsupported keyword argument"):
            gridfill_vector(u_np, v_np, lat=lats, x_dim="lon")
        with pytest.raises(TypeError, match="unsupported keyword argument"):
            gridfill_vector(u_da, v_da, layout="c")


class TestPiLogDecompositionAutoDispatch:
    """Verify skyborn.calc.GPI.pi_log_decomposition auto-dispatches xarray inputs."""

    def test_profile_and_gridded_xarray_dispatch(self):
        from skyborn.calc.GPI import pi_log_decomposition
        from skyborn.calc.GPI.xarray import (
            pi_log_decomposition as xr_pi_log_decomposition,
        )

        sst, psl, p_levels, temp, mixr = (
            TestPotentialIntensityAutoDispatch._sample_profile()
        )

        # NumPy path returns dict
        np_res = pi_log_decomposition(sst, psl, p_levels, temp, mixr)
        assert isinstance(np_res, dict)
        assert "lnpi" in np_res

        # 1D profile DataArrays (both DataArray and scalar sst/psl)
        p_da = xr.DataArray(p_levels, dims=["level"], coords={"level": p_levels})
        t_da = xr.DataArray(temp, dims=["level"], coords={"level": p_levels})
        q_da = xr.DataArray(mixr, dims=["level"], coords={"level": p_levels})
        sst_da = xr.DataArray(sst)
        psl_da = xr.DataArray(psl)

        xr_res = pi_log_decomposition(sst_da, psl_da, p_da, t_da, q_da)
        xr_expected = xr_pi_log_decomposition(sst_da, psl_da, p_da, t_da, q_da)
        assert isinstance(xr_res, xr.Dataset)
        for var in ("min_pressure", "pi", "t0", "otl", "lnpi", "lneff", "lndiseq"):
            np.testing.assert_allclose(
                xr_res[var].values, xr_expected[var].values, equal_nan=True
            )

        xr_scalar = pi_log_decomposition(sst, psl, p_da, t_da, q_da)
        assert isinstance(xr_scalar, xr.Dataset)

        # 3D gridded DataArrays preserve coordinates
        lats = np.array([15.0, 20.0])
        lons = np.array([120.0, 125.0, 130.0])
        sst_3d = xr.DataArray(
            np.full((2, 3), sst), dims=["lat", "lon"], coords={"lat": lats, "lon": lons}
        )
        psl_3d = xr.DataArray(
            np.full((2, 3), psl), dims=["lat", "lon"], coords={"lat": lats, "lon": lons}
        )
        t_3d = xr.DataArray(
            np.broadcast_to(temp[:, None, None], (len(p_levels), 2, 3)).copy(),
            dims=["level", "lat", "lon"],
            coords={"level": p_levels, "lat": lats, "lon": lons},
        )
        q_3d = xr.DataArray(
            np.broadcast_to(mixr[:, None, None], (len(p_levels), 2, 3)).copy(),
            dims=["level", "lat", "lon"],
            coords={"level": p_levels, "lat": lats, "lon": lons},
        )
        ds_3d = pi_log_decomposition(sst_3d, psl_3d, p_da, t_3d, q_3d)
        assert isinstance(ds_3d, xr.Dataset)
        assert ds_3d["lnpi"].dims == ("lat", "lon")
        np.testing.assert_array_equal(ds_3d.coords["lat"].values, lats)
        np.testing.assert_array_equal(ds_3d.coords["lon"].values, lons)

        # Mixed inputs raise TypeError
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            pi_log_decomposition(sst, psl, p_levels, t_da, mixr)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            pi_log_decomposition(sst, psl_3d, p_da, t_3d, q_3d)


class TestGeostrophicClassAndConvenienceAutoDispatch:
    """Verify GeostrophicWind, geostrophic_uv, and geostrophic_speed xarray dispatch."""

    @pytest.fixture(autouse=True)
    def _real_geostrophic_backend(self, monkeypatch):
        from importlib import import_module

        real_backend = import_module("skybornbackend.calc.geostrophic.geostrophicwind")
        monkeypatch.setitem(sys.modules, "geostrophicwind", real_backend)

    def test_geostrophic_class_uv_and_speed_dispatch(self):
        from skyborn.calc.geostrophic import (
            GeostrophicWind,
            geostrophic_speed,
            geostrophic_uv,
        )
        from skyborn.calc.geostrophic.xarray import GeostrophicWind as XrGeostrophicWind

        lat = np.linspace(20.0, 60.0, 9)
        lon = np.linspace(0.0, 80.0, 11)
        lon2d, lat2d = np.meshgrid(lon, lat)
        z_np = 5500.0 - 15.0 * (lat2d - 40.0) + 5.0 * np.sin(np.radians(lon2d))
        z_da = xr.DataArray(
            z_np,
            dims=["lat", "lon"],
            coords={"lat": lat, "lon": lon},
            attrs={"units": "m"},
        )

        # NumPy path
        gw_np = GeostrophicWind(z_np, lon, lat, "yx")
        assert isinstance(gw_np, GeostrophicWind)
        assert not isinstance(gw_np, XrGeostrophicWind)
        ug_np, vg_np = geostrophic_uv(z_np, lon, lat, "yx")
        spd_np = geostrophic_speed(z_np, lon, lat, "yx")
        assert isinstance(ug_np, np.ndarray)
        assert isinstance(spd_np, np.ndarray)

        # Xarray path without glon, glat, dim_order
        gw_xr = GeostrophicWind(z_da)
        assert isinstance(gw_xr, GeostrophicWind)
        assert isinstance(gw_xr, XrGeostrophicWind)
        ug_xr, vg_xr = gw_xr.uv_components()
        spd_xr = gw_xr.speed()
        assert isinstance(ug_xr, xr.DataArray)
        assert isinstance(vg_xr, xr.DataArray)
        assert isinstance(spd_xr, xr.DataArray)
        assert ug_xr.dims == ("lat", "lon")
        np.testing.assert_array_equal(ug_xr.coords["lat"].values, lat)
        np.testing.assert_allclose(ug_xr.values, ug_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(vg_xr.values, vg_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(spd_xr.values, spd_np, rtol=1e-5, atol=1e-5)

        ug_fn, vg_fn = geostrophic_uv(z_da)
        spd_fn = geostrophic_speed(z_da)
        assert isinstance(ug_fn, xr.DataArray)
        assert isinstance(spd_fn, xr.DataArray)
        np.testing.assert_allclose(ug_fn.values, ug_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(spd_fn.values, spd_np, rtol=1e-5, atol=1e-5)

        # Positional missing_value / keep_attrs for xarray
        gw_pos = GeostrophicWind(z_da, -9999.0, False)
        assert isinstance(gw_pos, GeostrophicWind)
        assert isinstance(gw_pos, XrGeostrophicWind)

        # Error cases
        with pytest.raises(TypeError, match="missing required arguments"):
            geostrophic_uv(z_np)
        with pytest.raises(TypeError, match="missing required arguments"):
            geostrophic_speed(z_np)
        with pytest.raises(TypeError, match="missing required arguments"):
            GeostrophicWind(z_np)
        with pytest.raises(TypeError, match="automatically"):
            geostrophic_uv(z_da, lon, lat, "yx")
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            geostrophic_uv(z_np, z_da.coords["lon"], lat, "yx")


class TestVectorWindAutoDispatch:
    """Verify skyborn.windspharm.VectorWind xarray auto-dispatch and arg order."""

    @staticmethod
    def _sample_s2n_winds():
        # South-to-north regular latitude grid
        lat = np.linspace(-90.0, 90.0, 13)
        lon = np.linspace(0.0, 360.0, 24, endpoint=False)
        lat_rad = np.deg2rad(lat)[:, None]
        lon_rad = np.deg2rad(lon)[None, :]
        u_s2n = 10.0 * np.cos(lat_rad) * np.cos(lon_rad)
        v_s2n = 5.0 * np.cos(lat_rad) * np.sin(lon_rad)
        u_da = xr.DataArray(
            u_s2n,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "m s-1"},
        )
        v_da = xr.DataArray(
            v_s2n,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "m s-1"},
        )
        return u_s2n[::-1].copy(), v_s2n[::-1].copy(), u_da, v_da

    def test_vectorwind_numpy_and_s2n_xarray_dispatch(self):
        from skyborn.windspharm import VectorWind
        from skyborn.windspharm.standard import VectorWind as StdVectorWind
        from skyborn.windspharm.xarray import VectorWind as XrVectorWind

        u_n2s, v_n2s, u_da, v_da = self._sample_s2n_winds()

        # NumPy path instantiates standard.VectorWind
        vw_np = VectorWind(u_n2s, v_n2s, "regular")
        assert type(vw_np) is StdVectorWind
        assert isinstance(vw_np, VectorWind)
        vrt_np = vw_np.vorticity()
        assert isinstance(vrt_np, np.ndarray)

        # Xarray path instantiates xarray.VectorWind, reorders S->N, keeps CF metadata
        vw_xr = VectorWind(u_da, v_da)
        assert type(vw_xr) is XrVectorWind
        assert isinstance(vw_xr, VectorWind)
        vrt_xr = vw_xr.vorticity()
        assert isinstance(vrt_xr, xr.DataArray)
        assert vrt_xr.dims == ("lat", "lon")
        assert "units" in vrt_xr.attrs
        assert "standard_name" in vrt_xr.attrs

        # Compare with explicit skyborn.windspharm.xarray.VectorWind
        vrt_ref = XrVectorWind(u_da, v_da).vorticity()
        np.testing.assert_allclose(vrt_xr.values, vrt_ref.values)

    def test_vectorwind_constructor_argument_order_and_mixed_inputs(self):
        from skyborn.windspharm import VectorWind
        from skyborn.windspharm.xarray import VectorWind as XrVectorWind

        u_n2s, v_n2s, u_da, v_da = self._sample_s2n_winds()

        # Standard positional order: (u, v, gridtype, rsphere, legfunc)
        vw_std_pos = VectorWind(u_da, v_da, "regular", 6.3712e6, "computed")
        assert isinstance(vw_std_pos, XrVectorWind)
        assert vw_std_pos._api.gridtype == "regular"
        assert vw_std_pos._api.legfunc == "computed"

        # Xarray positional order: (u, v, rsphere, legfunc, gridtype)
        vw_xr_pos = VectorWind(u_da, v_da, 6.3712e6, "computed", "regular")
        assert isinstance(vw_xr_pos, XrVectorWind)
        assert vw_xr_pos._api.gridtype == "regular"
        assert vw_xr_pos._api.legfunc == "computed"

        # Keyword arguments
        vw_kw = VectorWind(u_da, v_da, gridtype="regular", legfunc="computed")
        assert isinstance(vw_kw, XrVectorWind)

        # Ambiguous/duplicate positional arguments raise TypeError
        with pytest.raises(TypeError, match="Ambiguous or invalid positional argument"):
            VectorWind(u_da, v_da, "computed")
        with pytest.raises(TypeError, match="multiple values for argument 'rsphere'"):
            VectorWind(u_da, v_da, 6.3712e6, rsphere=6.3712e6)
        with pytest.raises(TypeError, match="expected numeric 'rsphere'"):
            VectorWind(u_da, v_da, "regular", "computed")

        # Mixed xarray and NumPy inputs raise TypeError
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            VectorWind(u_da, v_n2s)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            VectorWind(u_n2s, v_da)
