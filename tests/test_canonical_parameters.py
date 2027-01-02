"""Tests for Skyborn's canonical parameter standard and deprecation shims."""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
import warnings

import numpy as np
import pytest
import xarray as xr

from skyborn._param_compat import (
    UNSET,
    resolve_deprecated_kwargs,
    resolve_deprecated_kwargs_with_sources,
    warn_deprecated_param,
)


def _assert_deprecation_points_to_this_file(
    recorded: list[warnings.WarningMessage],
    *,
    legacy: str,
    canonical: str,
) -> None:
    """Assert at least one DeprecationWarning names legacy/canonical and points here."""
    dep_warnings = [
        w for w in recorded if issubclass(w.category, DeprecationWarning)
    ]
    assert dep_warnings, f"Expected DeprecationWarning for {legacy!r} -> {canonical!r}"
    matched = [
        w
        for w in dep_warnings
        if legacy in str(w.message)
        and canonical in str(w.message)
        and "1.0" in str(w.message)
    ]
    assert matched, (
        f"No DeprecationWarning matched legacy={legacy!r}, canonical={canonical!r}: "
        f"{[str(w.message) for w in dep_warnings]}"
    )
    assert any(w.filename == __file__ for w in matched), (
        f"Expected warning stacklevel to point to {__file__}, got "
        f"{[w.filename for w in matched]}"
    )


class TestParamCompatUtility:
    """Unit tests for skyborn._param_compat."""

    def test_resolves_alias_and_warns_at_caller(self) -> None:
        def demo(dim: int | None = None, **legacy_kwargs: object) -> int:
            resolved = resolve_deprecated_kwargs(
                "demo",
                {"dim": dim},
                {"axis": "dim"},
                legacy_kwargs,
                defaults={"dim": -1},
            )
            return int(resolved["dim"])

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert demo(axis=1) == 1
        _assert_deprecation_points_to_this_file(rec, legacy="axis", canonical="dim")

    def test_conflict_between_canonical_and_legacy_raises(self) -> None:
        with pytest.raises(TypeError, match="conflicting.*`dim`.*`axis`"):
            resolve_deprecated_kwargs(
                "demo",
                {"dim": 0},
                {"axis": "dim"},
                {"axis": 1},
            )

    def test_conflict_between_two_legacy_aliases_raises(self) -> None:
        with pytest.raises(TypeError, match="conflicting"):
            resolve_deprecated_kwargs(
                "demo",
                {"lon_dim": None},
                {"xdim": "lon_dim", "x_dim": "lon_dim"},
                {"xdim": 1, "x_dim": 1},
            )

    def test_unknown_kwarg_raises_by_default_and_passes_when_allowed(self) -> None:
        with pytest.raises(TypeError, match="unexpected keyword argument.*`bogus`"):
            resolve_deprecated_kwargs(
                "demo", {"dim": None}, {"axis": "dim"}, {"bogus": 1}
            )

        extra = {"bogus": 42}
        resolved, sources = resolve_deprecated_kwargs_with_sources(
            "demo",
            {"dim": UNSET},
            {"axis": "dim"},
            extra,
            defaults={"dim": 0},
            allow_extra=True,
        )
        assert resolved["dim"] == 0
        assert sources == {}
        assert extra == {"bogus": 42}

    def test_warn_deprecated_param_stacklevel(self) -> None:
        def wrapper() -> None:
            warn_deprecated_param("wrapper", "old_arg", "new_arg", stacklevel=3)

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            wrapper()
        _assert_deprecation_points_to_this_file(
            rec, legacy="old_arg", canonical="new_arg"
        )


class TestGridfillCanonicalParams:
    """Canonical and deprecated parameter tests for skyborn.gridfill."""

    def test_numpy_fill_and_validate_grid_coverage(self) -> None:
        from skyborn.gridfill import fill
        from skyborn.gridfill.xarray import fill_multiple, validate_grid_coverage

        data = np.ma.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            mask=[[False, False, False], [False, True, False], [False, False, False]],
        )
        filled_canon, conv_canon = fill(data, lon_dim=1, lat_dim=0, eps=1e-4)
        filled_pos, conv_pos = fill(data, 1, 0, 1e-4)
        np.testing.assert_allclose(filled_canon, filled_pos)
        assert np.array_equal(conv_canon, conv_pos)

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            filled_legacy, _ = fill(data, xdim=1, ydim=0, eps=1e-4)
        _assert_deprecation_points_to_this_file(rec, legacy="xdim", canonical="lon_dim")
        _assert_deprecation_points_to_this_file(rec, legacy="ydim", canonical="lat_dim")
        np.testing.assert_allclose(filled_canon, filled_legacy)

        with pytest.raises(TypeError, match="conflicting"):
            fill(data, lon_dim=1, xdim=1, lat_dim=0, eps=1e-4)

        da_arr = xr.DataArray(
            np.where(data.mask, np.nan, data.data),
            dims=("lat", "lon"),
            coords={"lat": [-10.0, 0.0, 10.0], "lon": [0.0, 10.0, 20.0]},
        )
        multi_canon = fill_multiple(
            [da_arr, da_arr], lon_dim="lon", lat_dim="lat", eps=1e-4
        )
        with warnings.catch_warnings(record=True) as rec_m:
            warnings.simplefilter("always")
            multi_legacy = fill_multiple(
                [da_arr, da_arr], x_dim="lon", y_dim="lat", eps=1e-4
            )
        _assert_deprecation_points_to_this_file(
            rec_m, legacy="x_dim", canonical="lon_dim"
        )
        np.testing.assert_allclose(multi_canon[0].values, multi_legacy[0].values)

        info_canon = validate_grid_coverage(da_arr, lon_dim="lon", lat_dim="lat")
        with warnings.catch_warnings(record=True) as rec_v:
            warnings.simplefilter("always")
            info_legacy = validate_grid_coverage(da_arr, x_dim="lon", y_dim="lat")
        _assert_deprecation_points_to_this_file(
            rec_v, legacy="x_dim", canonical="lon_dim"
        )
        assert info_canon == info_legacy

    def test_xarray_gridfill_canonical_and_legacy(self) -> None:
        from skyborn.gridfill.xarray import fill as xr_fill
        from skyborn.gridfill.xarray import gridfill, gridfill_vector

        arr = np.arange(16, dtype=float).reshape(4, 4)
        arr[1, 1] = np.nan
        da = xr.DataArray(
            arr,
            dims=("lat", "lon"),
            coords={
                "lat": [-45.0, -15.0, 15.0, 45.0],
                "lon": [0.0, 90.0, 180.0, 270.0],
            },
        )
        out_auto = xr_fill(da, eps=1e-4)
        out_str = xr_fill(da, lon_dim="lon", lat_dim="lat", eps=1e-4)
        out_int = xr_fill(da, lon_dim=1, lat_dim=0, eps=1e-4)
        np.testing.assert_allclose(out_auto.values, out_str.values)
        np.testing.assert_allclose(out_auto.values, out_int.values)

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            out_legacy = xr_fill(da, x_dim="lon", y_dim="lat", eps=1e-4)
        _assert_deprecation_points_to_this_file(
            rec, legacy="x_dim", canonical="lon_dim"
        )
        _assert_deprecation_points_to_this_file(
            rec, legacy="y_dim", canonical="lat_dim"
        )
        np.testing.assert_allclose(out_auto.values, out_legacy.values)

        with pytest.raises(TypeError, match="conflicting"):
            xr_fill(da, lon_dim="lon", x_dim="lon", eps=1e-4)

        out_gf = gridfill(da, lon_dim="lon", lat_dim="lat", tol=1e-4)
        assert out_gf.shape == da.shape
        with warnings.catch_warnings(record=True) as rec_gf:
            warnings.simplefilter("always")
            out_gf_leg = gridfill(da, x_dim="lon", y_dim="lat", tol=1e-4)
        _assert_deprecation_points_to_this_file(
            rec_gf, legacy="x_dim", canonical="lon_dim"
        )
        np.testing.assert_allclose(out_gf.values, out_gf_leg.values)

        u_out, v_out = gridfill_vector(da, da, lon_dim="lon", lat_dim="lat", tol=1e-4)
        with warnings.catch_warnings(record=True) as rec_vec:
            warnings.simplefilter("always")
            u_leg, v_leg = gridfill_vector(da, da, x_dim="lon", y_dim="lat", tol=1e-4)
        _assert_deprecation_points_to_this_file(
            rec_vec, legacy="x_dim", canonical="lon_dim"
        )
        np.testing.assert_allclose(u_out.values, u_leg.values)
        np.testing.assert_allclose(v_out.values, v_leg.values)


class TestTroposphereCanonicalParams:
    """Canonical and deprecated parameter tests for skyborn.calc.troposphere."""

    @staticmethod
    def _sample_profile() -> tuple[np.ndarray, np.ndarray]:
        pressure = np.array(
            [10.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 500.0, 700.0, 850.0, 1000.0]
        )
        temp_1d = np.array(
            [
                225.0,
                215.0,
                205.0,
                210.0,
                217.0,
                224.0,
                232.0,
                255.0,
                272.0,
                282.0,
                290.0,
            ]
        )
        return pressure, temp_1d

    def test_numpy_and_xarray_trop_wmo(self) -> None:
        from skyborn.calc.troposphere import trop_wmo

        pressure, temp_1d = self._sample_profile()
        temp_3d = np.broadcast_to(temp_1d[:, None, None], (len(pressure), 3, 4)).copy()

        res_canon = trop_wmo(temp_3d, pressure, lon_dim=2, lat_dim=1, lev_dim=0)
        res_pos = trop_wmo(temp_3d, pressure, 2, 1, 0)
        np.testing.assert_allclose(res_canon["pressure"], res_pos["pressure"])

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res_legacy = trop_wmo(temp_3d, pressure, xdim=2, ydim=1, levdim=0)
        _assert_deprecation_points_to_this_file(rec, legacy="xdim", canonical="lon_dim")
        _assert_deprecation_points_to_this_file(rec, legacy="ydim", canonical="lat_dim")
        _assert_deprecation_points_to_this_file(
            rec, legacy="levdim", canonical="lev_dim"
        )
        np.testing.assert_allclose(res_canon["pressure"], res_legacy["pressure"])

        with pytest.raises(TypeError, match="conflicting"):
            trop_wmo(temp_3d, pressure, lon_dim=2, xdim=2, lat_dim=1, lev_dim=0)

        da = xr.DataArray(
            temp_3d,
            dims=("level", "lat", "lon"),
            coords={
                "level": ("level", pressure, {"units": "hPa"}),
                "lat": [-10.0, 0.0, 10.0],
                "lon": [0.0, 10.0, 20.0, 30.0],
            },
        )
        ds_auto = trop_wmo(da)
        ds_str = trop_wmo(da, lon_dim="lon", lat_dim="lat", lev_dim="level")
        ds_int = trop_wmo(da, lon_dim=2, lat_dim=1, lev_dim=0)
        np.testing.assert_allclose(
            ds_auto["pressure"].values, ds_str["pressure"].values
        )
        np.testing.assert_allclose(
            ds_auto["pressure"].values, ds_int["pressure"].values
        )

        with warnings.catch_warnings(record=True) as rec_xr:
            warnings.simplefilter("always")
            ds_leg = trop_wmo(da, xdim="lon", ydim="lat", levdim="level")
        _assert_deprecation_points_to_this_file(
            rec_xr, legacy="xdim", canonical="lon_dim"
        )
        np.testing.assert_allclose(
            ds_auto["pressure"].values, ds_leg["pressure"].values
        )


class TestGeostrophicCanonicalParams:
    """Canonical and deprecated parameter tests for skyborn.calc.geostrophic."""

    def test_numpy_and_xarray_geostrophic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import skyborn.calc.geostrophic.core as geostrophic_core
        from skyborn.calc.geostrophic import (
            GeostrophicWind,
            geostrophic_speed,
            geostrophic_uv,
            geostrophic_wind,
        )

        monkeypatch.setitem(
            sys.modules, "geostrophicwind", geostrophic_core._geostrophic_module
        )

        lats = np.linspace(20.0, 60.0, 9)
        lons = np.linspace(0.0, 350.0, 12)
        z2d = 5500.0 - 15.0 * lats[:, None] + 2.0 * np.sin(np.radians(lons))[None, :]

        ug_c, vg_c = geostrophic_wind(z2d, lons, lats, lon_dim=1, lat_dim=0)
        with warnings.catch_warnings(record=True) as rec_kw:
            warnings.simplefilter("always")
            ug_kw, vg_kw = geostrophic_wind(z2d, lons, lats, dim_order="yx")
        _assert_deprecation_points_to_this_file(
            rec_kw, legacy="dim_order", canonical="lon_dim"
        )
        np.testing.assert_allclose(ug_c, ug_kw)
        np.testing.assert_allclose(vg_c, vg_kw)

        with warnings.catch_warnings(record=True) as rec_pos:
            warnings.simplefilter("always")
            ug_pos, vg_pos = geostrophic_wind(z2d, lons, lats, "yx")
        _assert_deprecation_points_to_this_file(
            rec_pos, legacy="dim_order", canonical="lon_dim"
        )
        np.testing.assert_allclose(ug_c, ug_pos)

        with pytest.raises(TypeError, match="conflicting"):
            geostrophic_wind(z2d, lons, lats, lon_dim=1, lat_dim=0, dim_order="yx")

        gw = GeostrophicWind(z2d, lons, lats, lon_dim=1, lat_dim=0)
        np.testing.assert_allclose(gw.uv_components()[0], ug_c)
        np.testing.assert_allclose(
            geostrophic_uv(z2d, lons, lats, lon_dim=1, lat_dim=0)[0], ug_c
        )
        np.testing.assert_allclose(
            geostrophic_speed(z2d, lons, lats, lon_dim=1, lat_dim=0), gw.speed()
        )

        # 4D canonical index ordering
        z4d = np.broadcast_to(
            z2d[None, None, :, :], (2, 2, len(lats), len(lons))
        ).copy()
        ug4_c, vg4_c = geostrophic_wind(
            z4d, lons, lats, lon_dim=3, lat_dim=2, lev_dim=1, time_dim=0
        )
        with warnings.catch_warnings(record=True) as rec_4d:
            warnings.simplefilter("always")
            ug4_l, vg4_l = geostrophic_wind(z4d, lons, lats, dim_order="tzyx")
        _assert_deprecation_points_to_this_file(
            rec_4d, legacy="dim_order", canonical="lon_dim"
        )
        np.testing.assert_allclose(ug4_c, ug4_l)
        np.testing.assert_allclose(vg4_c, vg4_l)

        # xarray canonical str/int/None
        da = xr.DataArray(z2d, dims=("lat", "lon"), coords={"lat": lats, "lon": lons})
        xr_auto = geostrophic_wind(da)
        xr_str = geostrophic_wind(da, lon_dim="lon", lat_dim="lat")
        xr_int = geostrophic_wind(da, lon_dim=1, lat_dim=0)
        np.testing.assert_allclose(xr_auto["ug"].values, xr_str["ug"].values)
        np.testing.assert_allclose(xr_auto["ug"].values, xr_int["ug"].values)


class TestGradientsCanonicalParams:
    """Canonical and deprecated parameter tests for skyborn.gradients."""

    def test_all_gradient_functions(self) -> None:
        from skyborn.gradients import (
            calculate_gradient,
            calculate_meridional_gradient,
            calculate_vertical_gradient,
            calculate_zonal_gradient,
        )

        pres = np.array([100000.0, 85000.0, 50000.0])
        lats = np.array([-30.0, 0.0, 30.0, 60.0])
        lons = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        field = (
            pres[:, None, None] * 1e-4
            + lats[None, :, None] * 2.0
            + lons[None, None, :] * 3.0
        )

        # calculate_gradient
        g_c = calculate_gradient(field, lons, dim=2)
        g_p = calculate_gradient(field, lons, 2)
        np.testing.assert_allclose(g_c, g_p)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            g_l = calculate_gradient(field, lons, axis=2)
        _assert_deprecation_points_to_this_file(rec, legacy="axis", canonical="dim")
        np.testing.assert_allclose(g_c, g_l)
        with pytest.raises(TypeError, match="conflicting"):
            calculate_gradient(field, lons, dim=2, axis=2)

        # calculate_meridional_gradient
        m_c = calculate_meridional_gradient(field, lats, lat_dim=1)
        with warnings.catch_warnings(record=True) as rec_m:
            warnings.simplefilter("always")
            m_l = calculate_meridional_gradient(field, lats, lat_axis=1)
        _assert_deprecation_points_to_this_file(
            rec_m, legacy="lat_axis", canonical="lat_dim"
        )
        np.testing.assert_allclose(m_c, m_l)
        with pytest.raises(TypeError, match="conflicting"):
            calculate_meridional_gradient(field, lats, lat_dim=1, lat_axis=1)

        # calculate_vertical_gradient
        v_c = calculate_vertical_gradient(field, pres, lev_dim=0)
        with warnings.catch_warnings(record=True) as rec_v:
            warnings.simplefilter("always")
            v_l = calculate_vertical_gradient(field, pres, pressure_axis=0)
        _assert_deprecation_points_to_this_file(
            rec_v, legacy="pressure_axis", canonical="lev_dim"
        )
        np.testing.assert_allclose(v_c, v_l)
        with pytest.raises(TypeError, match="conflicting"):
            calculate_vertical_gradient(field, pres, lev_dim=0, pressure_axis=0)

        # calculate_zonal_gradient
        z_c = calculate_zonal_gradient(field, lons, lats, lon_dim=2, lat_dim=1)
        with warnings.catch_warnings(record=True) as rec_z:
            warnings.simplefilter("always")
            z_l = calculate_zonal_gradient(field, lons, lats, lon_axis=2, lat_axis=1)
        _assert_deprecation_points_to_this_file(
            rec_z, legacy="lon_axis", canonical="lon_dim"
        )
        _assert_deprecation_points_to_this_file(
            rec_z, legacy="lat_axis", canonical="lat_dim"
        )
        np.testing.assert_allclose(z_c, z_l)
        with pytest.raises(TypeError, match="conflicting"):
            calculate_zonal_gradient(field, lons, lats, lon_dim=2, lon_axis=2)


class TestVentilationCanonicalParams:
    """Canonical and deprecated parameter tests for skyborn.calc.ventilation."""

    def test_ventilation_canonical_and_legacy(self) -> None:
        from skyborn.calc.ventilation import (
            entropy_deficit,
            genesis_potential_index,
            vertical_wind_shear,
        )

        levels = np.array([200.0, 600.0, 850.0])
        lats = np.array([10.0, 15.0, 20.0])
        lons = np.array([120.0, 125.0, 130.0])
        shape = (len(levels), len(lats), len(lons))
        ds = xr.Dataset(
            {
                "U": (("plev", "lat", "lon"), np.full(shape, 10.0)),
                "V": (("plev", "lat", "lon"), np.full(shape, 5.0)),
                "T": (("plev", "lat", "lon"), np.full(shape, 270.0)),
                "Q": (("plev", "lat", "lon"), np.full(shape, 0.005)),
            },
            coords={
                "plev": ("plev", levels, {"units": "hPa"}),
                "lat": ("lat", lats, {"units": "degrees_north"}),
                "lon": ("lon", lons, {"units": "degrees_east"}),
            },
        )
        ds["U"].loc[{"plev": 200.0}] = 20.0

        # CF auto-detection, explicit str, explicit int
        vws_auto = vertical_wind_shear(ds)
        vws_str = vertical_wind_shear(ds, lev_dim="plev")
        vws_int = vertical_wind_shear(ds, lev_dim=0)
        np.testing.assert_allclose(vws_auto.values, vws_str.values)
        np.testing.assert_allclose(vws_auto.values, vws_int.values)

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            vws_leg = vertical_wind_shear(ds, level_coord="plev")
        _assert_deprecation_points_to_this_file(
            rec, legacy="level_coord", canonical="lev_dim"
        )
        np.testing.assert_allclose(vws_auto.values, vws_leg.values)

        with pytest.raises(TypeError, match="conflicting"):
            vertical_wind_shear(ds, lev_dim="plev", level_coord="plev")

        asdeq = xr.DataArray(
            np.full((len(lats), len(lons)), 300.0),
            dims=("lat", "lon"),
            coords={"lat": ds["lat"], "lon": ds["lon"]},
        )
        chi_c = entropy_deficit(ds, asdeq, lev_dim="plev")
        with warnings.catch_warnings(record=True) as rec_chi:
            warnings.simplefilter("always")
            chi_l = entropy_deficit(ds, asdeq, level_coord="plev")
        _assert_deprecation_points_to_this_file(
            rec_chi, legacy="level_coord", canonical="lev_dim"
        )
        np.testing.assert_allclose(chi_c.values, chi_l.values)

        vpi = xr.DataArray(
            np.full((len(lats), len(lons)), 50.0),
            dims=("lat", "lon"),
            coords={"lat": ds["lat"], "lon": ds["lon"]},
        )
        eta_c = xr.DataArray(
            np.full((len(lats), len(lons)), 2e-5),
            dims=("lat", "lon"),
            coords={"lat": ds["lat"], "lon": ds["lon"]},
        )
        gpi_auto = genesis_potential_index(vpi, eta_c)
        gpi_str = genesis_potential_index(vpi, eta_c, lat_dim="lat")
        with warnings.catch_warnings(record=True) as rec_gpi:
            warnings.simplefilter("always")
            gpi_leg = genesis_potential_index(vpi, eta_c, lat_coord="lat")
        _assert_deprecation_points_to_this_file(
            rec_gpi, legacy="lat_coord", canonical="lat_dim"
        )
        np.testing.assert_allclose(gpi_auto.values, gpi_str.values)
        np.testing.assert_allclose(gpi_auto.values, gpi_leg.values)


class TestMannKendallCanonicalParams:
    """Canonical and deprecated parameter tests for skyborn.calc.mann_kendall."""

    def test_mann_kendall_multidim_trend_analysis_and_partial(self) -> None:
        from skyborn.calc.mann_kendall import (
            mann_kendall_multidim,
            partial_mann_kendall_multidim,
            trend_analysis,
        )

        rng = np.random.default_rng(42)
        data = rng.normal(size=(10, 3, 2)) + np.arange(10)[:, None, None] * 0.5
        cov = np.arange(10, dtype=float) + rng.normal(scale=0.1, size=10)

        res_c = mann_kendall_multidim(data, dim=0)
        res_p = mann_kendall_multidim(data, 0)
        np.testing.assert_allclose(res_c["trend"], res_p["trend"])

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res_l = mann_kendall_multidim(data, axis=0)
        _assert_deprecation_points_to_this_file(rec, legacy="axis", canonical="dim")
        np.testing.assert_allclose(res_c["trend"], res_l["trend"])

        with pytest.raises(TypeError, match="conflicting"):
            mann_kendall_multidim(data, dim=0, axis=0)

        grp_c = mann_kendall_multidim(data, dim=0, group_dim=1, test="multivariate")
        with warnings.catch_warnings(record=True) as rec_g:
            warnings.simplefilter("always")
            grp_l = mann_kendall_multidim(
                data, dim=0, group_axis=1, test="multivariate"
            )
        _assert_deprecation_points_to_this_file(
            rec_g, legacy="group_axis", canonical="group_dim"
        )
        np.testing.assert_allclose(grp_c["trend"], grp_l["trend"])

        with pytest.raises(TypeError, match="conflicting"):
            mann_kendall_multidim(
                data, dim=0, group_dim=1, group_axis=1, test="multivariate"
            )

        ta_c = trend_analysis(data, dim=0)
        with warnings.catch_warnings(record=True) as rec_ta:
            warnings.simplefilter("always")
            ta_l = trend_analysis(data, axis=0)
        _assert_deprecation_points_to_this_file(rec_ta, legacy="axis", canonical="dim")
        np.testing.assert_allclose(ta_c["trend"], ta_l["trend"])

        pmk_c = partial_mann_kendall_multidim(data, cov, dim=0)
        with warnings.catch_warnings(record=True) as rec_p:
            warnings.simplefilter("always")
            pmk_l = partial_mann_kendall_multidim(data, cov, axis=0)
        _assert_deprecation_points_to_this_file(rec_p, legacy="axis", canonical="dim")
        np.testing.assert_allclose(pmk_c["trend"], pmk_l["trend"])

        with pytest.raises(TypeError, match="conflicting"):
            partial_mann_kendall_multidim(data, cov, dim=0, axis=0)


class TestInterpCanonicalMissingValue:
    """Canonical missing_value and deprecated alias tests for skyborn.interp."""

    def test_interp_multidim_missing_value(self) -> None:
        from skyborn.interp import interp_multidim

        data = xr.DataArray(
            np.array([[1.0, 2.0, 99.0], [2.0, 4.0, 6.0]]),
            dims=("lat", "lon"),
            coords={"lat": [0.0, 1.0], "lon": [0.0, 50.0, 100.0]},
        )
        out_c = interp_multidim(data, [0.0, 1.0], [0.0, 25.0, 50.0], missing_value=99.0)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            out_l = interp_multidim(
                data, [0.0, 1.0], [0.0, 25.0, 50.0], missing_val=99.0
            )
        _assert_deprecation_points_to_this_file(
            rec, legacy="missing_val", canonical="missing_value"
        )
        np.testing.assert_allclose(out_c.values, out_l.values, equal_nan=True)

        with pytest.raises(TypeError, match="conflicting"):
            interp_multidim(
                data,
                [0.0, 1.0],
                [0.0, 25.0, 50.0],
                missing_value=99.0,
                missing_val=99.0,
            )

    def test_rcm2points_rcm2rgrid_rgrid2rcm_grid_to_triple(self) -> None:
        from skyborn.interp import grid_to_triple, rcm2points, rcm2rgrid, rgrid2rcm

        lat1d = np.array([10.0, 20.0, 30.0])
        lon1d = np.array([100.0, 110.0, 120.0])
        lon2d, lat2d = np.meshgrid(lon1d, lat1d)
        fi = np.array(
            [[1.0, 2.0, -999.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float64
        )

        # rcm2points
        pts_lat = np.array([15.0, 25.0])
        pts_lon = np.array([105.0, 115.0])
        p_c = rcm2points(lat2d, lon2d, fi, pts_lat, pts_lon, missing_value=-999.0)
        with warnings.catch_warnings(record=True) as rec_p:
            warnings.simplefilter("always")
            p_l = rcm2points(lat2d, lon2d, fi, pts_lat, pts_lon, msg=-999.0)
        _assert_deprecation_points_to_this_file(
            rec_p, legacy="msg", canonical="missing_value"
        )
        np.testing.assert_allclose(p_c, p_l, equal_nan=True)
        with pytest.raises(TypeError, match="conflicting"):
            rcm2points(
                lat2d,
                lon2d,
                fi,
                np.array([15.0, 25.0]),
                np.array([105.0, 115.0]),
                missing_value=-999.0,
                msg=-999.0,
            )

        # rcm2rgrid
        r_c = rcm2rgrid(lat2d, lon2d, fi, lat1d, lon1d, missing_value=-999.0)
        with warnings.catch_warnings(record=True) as rec_r:
            warnings.simplefilter("always")
            r_l = rcm2rgrid(lat2d, lon2d, fi, lat1d, lon1d, msg=-999.0)
        _assert_deprecation_points_to_this_file(
            rec_r, legacy="msg", canonical="missing_value"
        )
        np.testing.assert_allclose(r_c, r_l, equal_nan=True)

        # rgrid2rcm
        g_c = rgrid2rcm(lat1d, lon1d, fi, lat2d, lon2d, missing_value=-999.0)
        with warnings.catch_warnings(record=True) as rec_g:
            warnings.simplefilter("always")
            g_l = rgrid2rcm(lat1d, lon1d, fi, lat2d, lon2d, msg=-999.0)
        _assert_deprecation_points_to_this_file(
            rec_g, legacy="msg", canonical="missing_value"
        )
        np.testing.assert_allclose(g_c, g_l, equal_nan=True)

        # grid_to_triple
        t_c = grid_to_triple(fi, lon1d, lat1d, missing_value=-999.0)
        with warnings.catch_warnings(record=True) as rec_t:
            warnings.simplefilter("always")
            t_l = grid_to_triple(fi, lon1d, lat1d, msg_py=-999.0)
        _assert_deprecation_points_to_this_file(
            rec_t, legacy="msg_py", canonical="missing_value"
        )
        np.testing.assert_allclose(t_c, t_l, equal_nan=True)
        with pytest.raises(TypeError, match="conflicting"):
            grid_to_triple(fi, lon1d, lat1d, missing_value=-999.0, msg_py=-999.0)


class TestLazyImportAndSignatureConformance:
    """Guard lazy xarray imports and canonical public signatures across subpackages."""

    @pytest.mark.parametrize(
        "module_name",
        [
            "skyborn._param_compat",
            "skyborn.gradients",
            "skyborn.gridfill",
            "skyborn.calc.geostrophic",
        ],
    )
    def test_lazy_xarray_import_preserved(self, module_name: str) -> None:
        code = (
            f"import sys, {module_name}; "
            "assert 'xarray' not in sys.modules, 'xarray was eagerly imported'"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_public_signature_conformance_across_subpackages(self) -> None:
        """Fail if any public callable exposes an unapproved parameter name."""
        forbidden_params = {
            "xdim",
            "ydim",
            "x_dim",
            "y_dim",
            "levdim",
            "timedim",
            "dim_order",
            "axis",
            "lat_axis",
            "lon_axis",
            "pressure_axis",
            "group_axis",
            "level_coord",
            "lat_coord",
            "lon_coord",
            "missing_val",
            "msg",
            "msg_py",
        }
        target_modules = [
            "skyborn.gradients",
            "skyborn.gridfill",
            "skyborn.gridfill.xarray",
            "skyborn.interp",
            "skyborn.calc",
            "skyborn.calc.troposphere",
            "skyborn.calc.troposphere.xarray",
            "skyborn.calc.geostrophic",
            "skyborn.calc.geostrophic.xarray",
            "skyborn.calc.ventilation",
            "skyborn.calc.mann_kendall",
            "skyborn.calc.mann_kendall.partial",
            "skyborn.calc.GPI",
            "skyborn.calc.GPI.xarray",
            "skyborn.calc.emergent_constraints",
        ]
        violations: list[str] = []
        for mod_name in target_modules:
            mod = importlib.import_module(mod_name)
            exports = getattr(mod, "__all__", None)
            if exports is None:
                exports = [n for n in dir(mod) if not n.startswith("_")]
            for name in exports:
                obj = getattr(mod, name, None)
                if not callable(obj):
                    continue
                if isinstance(obj, type) and issubclass(obj, BaseException):
                    continue
                try:
                    sig = inspect.signature(obj)
                except (TypeError, ValueError):
                    continue
                bad = sorted(forbidden_params.intersection(sig.parameters.keys()))
                if bad:
                    violations.append(f"{mod_name}.{name}: {bad}")
        assert not violations, (
            "Found non-canonical parameter names in public API signatures:\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lon_dim": 2, "lat_dim": 2},
        {"lon_dim": "lon", "lat_dim": "lon"},
        {"lev_dim": 2, "lon_dim": 2, "lat_dim": 1},
        {"time_dim": 1, "lon_dim": 2, "lat_dim": 1},
    ],
)
def test_geostrophic_wind_xarray_rejects_duplicate_resolved_axes(
    kwargs: dict[str, int | str],
) -> None:
    from skyborn.calc.geostrophic.xarray import geostrophic_wind

    z = xr.DataArray(
        np.full((2, 3, 4), 5500.0),
        dims=("level", "lat", "lon"),
        coords={
            "level": [500.0, 200.0],
            "lat": [20.0, 30.0, 40.0],
            "lon": [0.0, 10.0, 20.0, 30.0],
        },
        attrs={"units": "m"},
    )
    with pytest.raises(ValueError, match="Conflicting dimension indices"):
        geostrophic_wind(z, **kwargs)
