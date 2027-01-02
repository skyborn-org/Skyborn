"""Tests for Skyborn's shared Pint and CF unit normalization layer."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr
from metpy.units import units

from skyborn._units import (
    STANDARD_GRAVITY,
    is_pint_backed,
    normalize_input,
    parse_cf_unit,
)
from skyborn.calc.cape import (
    calculate_cape_cin,
    calculate_most_unstable_cape_cin,
    calculate_parcel_profile,
)
from skyborn.calc.dcape import calculate_dcape
from skyborn.calc.geostrophic.xarray import GeostrophicWind, geostrophic_wind
from skyborn.calc.GPI.xarray import potential_intensity
from skyborn.calc.srh import calculate_storm_relative_helicity
from skyborn.calc.ventilation import (
    air_sea_disequilibrium,
    entropy_deficit,
    vertical_wind_shear,
)
from skyborn.interp import (
    delta_pressure_hybrid,
    interp_hybrid_to_pressure,
    interp_pressure_1d,
    interp_sigma_to_hybrid,
    interp_to_isentropic,
    pressure_at_hybrid_levels,
)
from skyborn.interp.interpolation import geopotential_height_at_hybrid_levels


def _mag(obj):
    """Extract plain NumPy array/scalar magnitude from Pint, xarray, or plain values."""
    if isinstance(obj, xr.DataArray):
        data = obj.data
        return np.asarray(data.magnitude if hasattr(data, "magnitude") else data)
    if hasattr(obj, "magnitude"):
        return np.asarray(obj.magnitude)
    return np.asarray(obj)


class TestLazyImportAndCoreHelpers:
    """Verify lazy MetPy/Pint loading, CF aliases, and zero-copy fast paths."""

    def test_import_skyborn_and_units_module_is_lazy(self):
        code = (
            "import sys, skyborn, skyborn._units; "
            "assert 'metpy' not in sys.modules, 'metpy eagerly imported'; "
            "assert 'pint' not in sys.modules, 'pint eagerly imported'"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    def test_unitless_normalization_does_not_import_pint(self):
        code = (
            "import sys, numpy as np, xarray as xr; "
            "from skyborn._units import normalize_input; "
            "arr = np.array([1000.0, 850.0]); "
            "da = xr.DataArray(arr, dims=('level',)); "
            "assert normalize_input(arr, 'hPa', name='p').value is arr; "
            "assert normalize_input(da, 'hPa', name='p').value is da; "
            "assert 'metpy' not in sys.modules; "
            "assert 'pint' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    @pytest.mark.parametrize(
        ("alias", "expected_unit"),
        [
            ("gpm", units.meter),
            ("mb", units.hectopascal),
            ("degC", units.degC),
            ("degree_Celsius", units.degC),
            ("m**2 s**-2", units.meter**2 / units.second**2),
            ("kg kg-1", units.dimensionless),
            ("g kg-1", units.gram / units.kilogram),
            ("kt", units.knot),
        ],
    )
    def test_cf_unit_aliases_parse_correctly(self, alias, expected_unit):
        parsed = parse_cf_unit(alias, name="test_param")
        assert parsed == expected_unit

    def test_zero_copy_float32_broadcast_preserved_for_canonical_units(self):
        p_1d = np.array([1000.0, 850.0, 500.0], dtype=np.float32)
        p_3d = np.broadcast_to(p_1d[:, None, None], (3, 4, 5))
        da = xr.DataArray(p_3d, dims=("level", "lat", "lon"), attrs={"units": "hPa"})
        norm = normalize_input(da, "hPa", name="pressure")
        assert not norm.was_converted
        assert norm.value.data.dtype == np.float32
        assert norm.value.data.strides[1] == 0
        assert norm.value.data.strides[2] == 0

    def test_incompatible_units_error_is_actionable(self):
        p_bad = xr.DataArray(
            np.array([300.0, 280.0]), dims=("level",), attrs={"units": "K"}
        )
        with pytest.raises(ValueError) as exc_info:
            normalize_input(p_bad, "hPa", name="pressure")
        msg = str(exc_info.value)
        assert "pressure" in msg
        assert "K" in msg
        assert "hPa" in msg
        assert "convert_units" in msg


class TestInterpolationUnitNormalization:
    """Test Pint and CF unit normalization across interpolation APIs."""

    def test_interp_hybrid_to_pressure_with_pint_inputs(self):
        hyam = xr.DataArray(np.array([0.01, 0.05, 0.10, 0.0]), dims=("lev",))
        hybm = xr.DataArray(np.array([0.0, 0.25, 0.60, 0.99]), dims=("lev",))
        ps_pa = xr.DataArray(
            np.full((2, 3), 101000.0), dims=("lat", "lon"), attrs={"units": "Pa"}
        )
        data_raw = np.linspace(220.0, 295.0, 4)[:, None, None] * np.ones((4, 2, 3))
        data_plain = xr.DataArray(
            data_raw, dims=("lev", "lat", "lon"), attrs={"units": "K"}
        )
        new_levels_pa = np.array([95000.0, 70000.0, 40000.0])

        ref = interp_hybrid_to_pressure(
            data_plain,
            ps_pa,
            hyam,
            hybm,
            p0=100000.0,
            new_levels=new_levels_pa,
            lev_dim="lev",
        )

        data_pint = xr.DataArray(
            data_raw * units.K, dims=("lev", "lat", "lon"), attrs={"units": "K"}
        )
        ps_pint_hpa = xr.DataArray(
            np.full((2, 3), 1010.0) * units.hPa, dims=("lat", "lon")
        )
        new_levels_pint = np.array([950.0, 700.0, 400.0]) * units.hPa
        res = interp_hybrid_to_pressure(
            data_pint,
            ps_pint_hpa,
            hyam,
            hybm,
            p0=1000.0 * units.hPa,
            new_levels=new_levels_pint,
            lev_dim="lev",
        )

        assert is_pint_backed(res)
        assert res.data.units == units.K
        assert res.attrs["units"] == "K"
        np.testing.assert_allclose(_mag(res), ref.values, rtol=1e-6, atol=1e-6)

    def test_interp_to_isentropic_with_pint_inputs(self):
        p_vals = np.array([100000.0, 85000.0, 70000.0, 50000.0, 30000.0])
        t_vals = np.array([295.0, 286.0, 276.0, 258.0, 232.0])
        q_vals = np.array([14.0, 10.0, 6.0, 2.0, 0.5])

        pressure_pa = xr.DataArray(
            p_vals[:, None, None] * np.ones((5, 2, 2)), dims=("lev", "lat", "lon")
        )
        temp_k = xr.DataArray(
            t_vals[:, None, None] * np.ones((5, 2, 2)), dims=("lev", "lat", "lon")
        )
        data_plain = xr.DataArray(
            q_vals[:, None, None] * np.ones((5, 2, 2)),
            dims=("lev", "lat", "lon"),
            attrs={"units": "g/kg"},
        )
        theta_levels = np.array([300.0, 315.0, 330.0])

        ref = interp_to_isentropic(
            data_plain, temp_k, pressure_pa, theta_levels, lev_dim="lev"
        )

        data_pint = xr.DataArray(
            (q_vals[:, None, None] * np.ones((5, 2, 2))) * units("g/kg"),
            dims=("lev", "lat", "lon"),
            attrs={"units": "g/kg"},
        )
        temp_pint_c = xr.DataArray(
            ((t_vals - 273.15)[:, None, None] * np.ones((5, 2, 2))) * units.degC,
            dims=("lev", "lat", "lon"),
        )
        pres_pint_hpa = xr.DataArray(
            ((p_vals / 100.0)[:, None, None] * np.ones((5, 2, 2))) * units.hPa,
            dims=("lev", "lat", "lon"),
        )
        res = interp_to_isentropic(
            data_pint,
            temp_pint_c,
            pres_pint_hpa,
            theta_levels * units.K,
            lev_dim="lev",
        )

        assert is_pint_backed(res)
        assert res.data.units == units("g/kg")
        np.testing.assert_allclose(_mag(res), ref.values, rtol=1e-6, atol=1e-6)

    def test_interp_pressure_1d_with_pint_inputs(self):
        p_in = np.array([1000.0, 850.0, 700.0, 500.0])
        vals = np.array([290.0, 280.0, 270.0, 250.0])
        p_out = np.array([925.0, 600.0])

        ref = interp_pressure_1d(
            xr.DataArray(vals, dims=("plev",)),
            xr.DataArray(p_in * 100.0, dims=("plev",)),
            xr.DataArray(p_out * 100.0, dims=("plev",)),
        )

        res = interp_pressure_1d(
            xr.DataArray(vals * units.K, dims=("plev",), attrs={"units": "K"}),
            xr.DataArray(p_in * units.hPa, dims=("plev",)),
            xr.DataArray((p_out * 100.0) * units.Pa, dims=("plev",)),
        )

        assert is_pint_backed(res)
        assert res.data.units == units.K
        np.testing.assert_allclose(_mag(res), ref.values, rtol=1e-6, atol=1e-6)

    def test_pressure_and_delta_pressure_hybrid_with_pint_inputs(self):
        hya = xr.DataArray(np.array([0.0, 0.05, 0.10, 0.0]), dims=("ilev",))
        hyb = xr.DataArray(np.array([0.0, 0.25, 0.60, 1.0]), dims=("ilev",))
        ps_pa = xr.DataArray(np.full((2, 2), 100500.0), dims=("lat", "lon"))

        ref_p = pressure_at_hybrid_levels(ps_pa, hya, hyb, p0=100000.0)
        ref_dp = delta_pressure_hybrid(ps_pa, hya, hyb, p0=100000.0)

        ps_pint = xr.DataArray(np.full((2, 2), 1005.0) * units.hPa, dims=("lat", "lon"))
        res_p = pressure_at_hybrid_levels(ps_pint, hya, hyb, p0=1000.0 * units.hPa)
        res_dp = delta_pressure_hybrid(ps_pint, hya, hyb, p0=1000.0 * units.hPa)

        assert is_pint_backed(res_p) and res_p.data.units == units.Pa
        assert is_pint_backed(res_dp) and res_dp.data.units == units.Pa
        assert res_dp.attrs["units"] == "Pa"
        np.testing.assert_allclose(_mag(res_p), ref_p.values, rtol=1e-6)
        np.testing.assert_allclose(_mag(res_dp), ref_dp.values, rtol=1e-6)

    def test_interp_sigma_to_hybrid_with_pint_inputs(self):
        sig = xr.DataArray(np.array([0.1, 0.4, 0.7, 0.95]), dims=("sigma",))
        hyam = xr.DataArray(np.array([0.02, 0.05, 0.02]), dims=("hlev",))
        hybm = xr.DataArray(np.array([0.2, 0.5, 0.9]), dims=("hlev",))
        ps_pa = xr.DataArray(np.full((2, 2), 101000.0), dims=("lat", "lon"))
        raw = np.linspace(230.0, 290.0, 4)[:, None, None] * np.ones((4, 2, 2))
        data_plain = xr.DataArray(raw, dims=("sigma", "lat", "lon"))

        ref = interp_sigma_to_hybrid(
            data_plain, sig, ps_pa, hyam, hybm, p0=100000.0, lev_dim="sigma"
        )

        data_pint = xr.DataArray(
            raw * units.K, dims=("sigma", "lat", "lon"), attrs={"units": "K"}
        )
        ps_pint = xr.DataArray(np.full((2, 2), 1010.0) * units.hPa, dims=("lat", "lon"))
        res = interp_sigma_to_hybrid(
            data_pint, sig, ps_pint, hyam, hybm, p0=1000.0 * units.hPa, lev_dim="sigma"
        )

        assert is_pint_backed(res)
        assert res.data.units == units.K
        np.testing.assert_allclose(_mag(res), ref.values, rtol=1e-6)

    def test_geopotential_height_at_hybrid_levels_with_pint_inputs(self):
        hyai = xr.DataArray(np.array([0.0, 0.05, 0.02, 0.0]), dims=("ilev",))
        hybi = xr.DataArray(np.array([0.0, 0.3, 0.7, 1.0]), dims=("ilev",))
        hyam = xr.DataArray(np.array([0.025, 0.035, 0.01]), dims=("lev",))
        hybm = xr.DataArray(np.array([0.15, 0.5, 0.85]), dims=("lev",))
        t_k = xr.DataArray(
            np.array([240.0, 270.0, 290.0])[:, None, None] * np.ones((3, 2, 2)),
            dims=("lev", "lat", "lon"),
        )
        q_kg = xr.DataArray(
            np.array([0.001, 0.005, 0.012])[:, None, None] * np.ones((3, 2, 2)),
            dims=("lev", "lat", "lon"),
        )
        ps_pa = xr.DataArray(np.full((2, 2), 101000.0), dims=("lat", "lon"))
        phis = xr.DataArray(np.full((2, 2), 980.665), dims=("lat", "lon"))

        ref = geopotential_height_at_hybrid_levels(
            t_k, q_kg, ps_pa, phis, hyai, hybi, hyam, hybm, p0=100000.0
        )

        res = geopotential_height_at_hybrid_levels(
            xr.DataArray((t_k.values - 273.15) * units.degC, dims=t_k.dims),
            xr.DataArray((q_kg.values * 1000.0) * units("g/kg"), dims=q_kg.dims),
            xr.DataArray((ps_pa.values / 100.0) * units.hPa, dims=ps_pa.dims),
            xr.DataArray(phis.values * units("m**2 / s**2"), dims=phis.dims),
            hyai,
            hybi,
            hyam,
            hybm,
            p0=1000.0 * units.hPa,
        )

        assert is_pint_backed(res)
        assert res.data.units == units.meter
        np.testing.assert_allclose(_mag(res), ref.values, rtol=1e-6)

    def test_dask_inputs_supported_lazily_and_pint_dask_rejected(self):
        dask = pytest.importorskip("dask.array")
        hyam = xr.DataArray(np.array([0.0, 0.0]), dims=("lev",))
        hybm = xr.DataArray(np.array([0.5, 1.0]), dims=("lev",))
        ps = xr.DataArray(
            dask.from_array(np.full((2, 2), 100000.0), chunks=(1, 2)),
            dims=("lat", "lon"),
        )
        res = pressure_at_hybrid_levels(ps, hyam, hybm)
        assert res.chunks is not None
        np.testing.assert_allclose(
            res.compute().values,
            np.array(
                [
                    [[50000.0, 50000.0], [50000.0, 50000.0]],
                    [[100000.0, 100000.0], [100000.0, 100000.0]],
                ]
            ),
        )

        pint_dask_ps = xr.DataArray(
            dask.from_array(np.full((2, 2), 1000.0), chunks=(1, 2)) * units.hPa,
            dims=("lat", "lon"),
        )
        with pytest.raises(NotImplementedError, match="Pint-wrapped Dask"):
            pressure_at_hybrid_levels(pint_dask_ps, hyam, hybm)


class TestConvectiveUnitNormalization:
    """Test CAPE, DCAPE, and SRH with CF attrs, Pint arrays, and Pint scalars."""

    @staticmethod
    def _sounding():
        p = np.array(
            [
                1000.0,
                950.0,
                900.0,
                850.0,
                800.0,
                700.0,
                600.0,
                500.0,
                400.0,
                300.0,
                200.0,
            ]
        )
        t = np.array(
            [30.0, 26.0, 22.0, 18.0, 14.0, 6.0, -3.0, -13.0, -25.0, -40.0, -56.0]
        )
        td = np.array(
            [24.0, 21.0, 17.0, 13.0, 8.0, -2.0, -12.0, -23.0, -36.0, -50.0, -65.0]
        )
        return p, t, td

    def test_cape_cin_cf_pa_and_kelvin_1d_and_3d(self):
        p, t, td = self._sounding()
        ref_1d = calculate_cape_cin(p, t, td)

        p_pa_da = xr.DataArray(p * 100.0, dims=("level",), attrs={"units": "Pa"})
        t_k_da = xr.DataArray(t + 273.15, dims=("level",), attrs={"units": "K"})
        td_k_da = xr.DataArray(td + 273.15, dims=("level",), attrs={"units": "K"})
        res_cf_1d = calculate_cape_cin(p_pa_da, t_k_da, td_k_da)
        np.testing.assert_allclose(res_cf_1d, ref_1d, rtol=1e-6, atol=1e-6)

        res_pint_1d = calculate_cape_cin(
            (p * 100.0) * units.Pa,
            (t + 273.15) * units.K,
            (td + 273.15) * units.K,
        )
        assert all(is_pint_backed(v) for v in res_pint_1d)
        assert res_pint_1d[0].units == units("J / kg")
        assert res_pint_1d[2].units == units.hPa
        np.testing.assert_allclose([_mag(v) for v in res_pint_1d], ref_1d, rtol=1e-6)

        # 3D grid test with Pint-backed DataArrays
        p3 = np.broadcast_to(p[:, None, None], (len(p), 2, 2)).copy()
        t3 = np.broadcast_to(t[:, None, None], (len(t), 2, 2)).copy()
        td3 = np.broadcast_to(td[:, None, None], (len(td), 2, 2)).copy()
        ref_3d = calculate_cape_cin(p3, t3, td3)

        p3_pint = xr.DataArray((p3 * 100.0) * units.Pa, dims=("level", "lat", "lon"))
        t3_pint = xr.DataArray((t3 + 273.15) * units.K, dims=("level", "lat", "lon"))
        td3_pint = xr.DataArray((td3 + 273.15) * units.K, dims=("level", "lat", "lon"))
        res_3d = calculate_cape_cin(p3_pint, t3_pint, td3_pint)

        assert all(isinstance(v, xr.DataArray) and is_pint_backed(v) for v in res_3d)
        assert res_3d[0].attrs["units"] == "J kg-1"
        assert res_3d[2].attrs["units"] == "hPa"
        for got, expected in zip(res_3d, ref_3d):
            np.testing.assert_allclose(_mag(got), expected, rtol=1e-6, atol=1e-6)

    def test_most_unstable_cape_and_parcel_profile_with_pint_depth(self):
        p, t, td = self._sounding()
        ref_mu = calculate_most_unstable_cape_cin(p, t, td, depth=300.0)
        res_mu = calculate_most_unstable_cape_cin(
            (p * 100.0) * units.Pa,
            (t + 273.15) * units.K,
            (td + 273.15) * units.K,
            depth=30000.0 * units.Pa,
        )
        assert all(is_pint_backed(v) for v in res_mu)
        np.testing.assert_allclose([_mag(v) for v in res_mu], ref_mu, rtol=1e-6)

        ref_prof = calculate_parcel_profile(p, t, td)
        res_prof = calculate_parcel_profile(
            (p * 100.0) * units.Pa,
            (t + 273.15) * units.K,
            (td + 273.15) * units.K,
        )
        assert is_pint_backed(res_prof)
        assert res_prof.units == units.degC
        np.testing.assert_allclose(_mag(res_prof), ref_prof, rtol=1e-6)

    def test_dcape_cf_and_pint_pa_kelvin(self):
        p, t, td = self._sounding()
        ref = calculate_dcape(p, t, td)

        res_cf = calculate_dcape(
            xr.DataArray(p * 100.0, dims=("level",), attrs={"units": "Pa"}),
            xr.DataArray(t + 273.15, dims=("level",), attrs={"units": "K"}),
            xr.DataArray(td + 273.15, dims=("level",), attrs={"units": "K"}),
        )
        np.testing.assert_allclose(res_cf, ref, rtol=1e-6, atol=1e-6)

        res_pint = calculate_dcape(
            (p * 100.0) * units.Pa,
            (t + 273.15) * units.K,
            (td + 273.15) * units.K,
        )
        assert is_pint_backed(res_pint)
        assert res_pint.units == units("J / kg")
        np.testing.assert_allclose(_mag(res_pint), ref, rtol=1e-6, atol=1e-6)

    def test_srh_km_kt_and_pint_scalars(self):
        h_m = np.array([0.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0])
        u_ms = np.array([2.0, 6.0, 12.0, 18.0, 22.0, 25.0])
        v_ms = np.array([5.0, 10.0, 12.0, 8.0, 4.0, 0.0])

        ref = calculate_storm_relative_helicity(
            h_m, u_ms, v_ms, depth=3000.0, bottom=500.0, storm_u=8.0, storm_v=4.0
        )

        kt_per_ms = (1.0 * units("m/s")).to("knot").magnitude
        h_km_da = xr.DataArray(h_m / 1000.0, dims=("level",), attrs={"units": "km"})
        u_kt_da = xr.DataArray(u_ms * kt_per_ms, dims=("level",), attrs={"units": "kt"})
        v_kt_da = xr.DataArray(v_ms * kt_per_ms, dims=("level",), attrs={"units": "kt"})

        res = calculate_storm_relative_helicity(
            h_km_da,
            u_kt_da,
            v_kt_da,
            depth=3.0 * units.km,
            bottom=0.5 * units.km,
            storm_u=(8.0 * kt_per_ms) * units.knot,
            storm_v=(4.0 * kt_per_ms) * units.knot,
        )
        assert all(is_pint_backed(v) for v in res)
        assert res[0].units == units("m**2 / s**2")
        np.testing.assert_allclose([_mag(v) for v in res], ref, rtol=1e-6, atol=1e-6)

    def test_convective_incompatible_units_raises(self):
        p, t, td = self._sounding()
        bad_p = xr.DataArray(p, dims=("level",), attrs={"units": "K"})
        with pytest.raises(ValueError, match="pressure"):
            calculate_cape_cin(bad_p, t, td)
        with pytest.raises(ValueError, match="pressure"):
            calculate_dcape(bad_p, t, td)


class TestGeostrophicUnitNormalization:
    """Test ERA5 geopotential (m**2 s**-2) vs geopotential height (m/gpm)."""

    @pytest.fixture(autouse=True)
    def _real_geostrophic_backend(self, monkeypatch):
        from importlib import import_module

        real_backend = import_module("skybornbackend.calc.geostrophic.geostrophicwind")
        monkeypatch.setitem(sys.modules, "geostrophicwind", real_backend)

    @staticmethod
    def _sample_grid():
        lat = np.linspace(20.0, 60.0, 9)
        lon = np.linspace(0.0, 40.0, 9)
        lon2d, lat2d = np.meshgrid(lon, lat)
        z_m = 5500.0 - 15.0 * (lat2d - 40.0) + 5.0 * np.sin(np.deg2rad(lon2d * 3.0))
        return lat, lon, z_m

    def test_era5_geopotential_matches_geopotential_height(self):
        lat, lon, z_m = self._sample_grid()
        da_height = xr.DataArray(
            z_m,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "m"},
        )
        da_geopot = xr.DataArray(
            z_m * STANDARD_GRAVITY,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "m**2 s**-2"},
        )

        ref = geostrophic_wind(da_height)
        res = geostrophic_wind(da_geopot)

        np.testing.assert_allclose(res.ug.values, ref.ug.values, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(res.vg.values, ref.vg.values, rtol=1e-6, atol=1e-6)
        assert res.attrs["source_geopotential_units"] == "m**2 s**-2"

    def test_geostrophic_pint_geopotential_and_class_interface(self):
        lat, lon, z_m = self._sample_grid()
        da_height = xr.DataArray(
            z_m,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "gpm"},
        )
        da_pint_phi = xr.DataArray(
            (z_m * STANDARD_GRAVITY) * units("m**2 / s**2"),
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        )

        ref_gw = GeostrophicWind(da_height)
        pint_gw = GeostrophicWind(da_pint_phi)
        ug, vg = pint_gw.uv_components()
        speed = pint_gw.speed()

        assert is_pint_backed(ug) and ug.data.units == units("m / s")
        assert is_pint_backed(vg) and vg.data.units == units("m / s")
        assert is_pint_backed(speed) and speed.data.units == units("m / s")
        assert ug.attrs["units"] == "m s-1"
        np.testing.assert_allclose(
            _mag(ug), ref_gw.uv_components()[0].values, rtol=1e-6
        )
        np.testing.assert_allclose(_mag(speed), ref_gw.speed().values, rtol=1e-6)

    def test_geostrophic_pint_preserves_units_with_nan_default(self):
        lat, lon, z_m = self._sample_grid()
        z_with_nan = z_m.copy()
        z_with_nan[3, 4] = np.nan
        da_pint_phi = xr.DataArray(
            (z_with_nan * STANDARD_GRAVITY) * units("m**2 / s**2"),
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        )

        gw = GeostrophicWind(da_pint_phi)
        ug, vg = gw.uv_components()
        speed = gw.speed()

        assert is_pint_backed(ug) and ug.data.units == units("m / s")
        assert is_pint_backed(vg) and vg.data.units == units("m / s")
        assert is_pint_backed(speed) and speed.data.units == units("m / s")
        expected_missing = np.isnan(_mag(ug)) | np.isnan(_mag(vg))
        assert expected_missing[2, 4]
        assert expected_missing[4, 4]
        assert expected_missing[3, 3]
        assert expected_missing[3, 5]
        np.testing.assert_array_equal(np.isnan(_mag(speed)), expected_missing)
        assert not np.any(_mag(speed) == -999.0)

    def test_geostrophic_incompatible_units_raises(self):
        lat, lon, z_m = self._sample_grid()
        bad_z = xr.DataArray(
            z_m,
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "K"},
        )
        with pytest.raises(ValueError, match="z"):
            geostrophic_wind(bad_z)


class TestVentilationAndGPIUnitNormalization:
    """Test CMIP6 Pa pressure coordinates in ventilation and Pint support in GPI."""

    def test_ventilation_cmip6_pa_plev_coordinates(self):
        levels_hpa = np.array([1000.0, 850.0, 600.0, 200.0])
        lat = np.array([10.0, 15.0])
        lon = np.array([130.0, 135.0])

        u = np.array([2.0, 5.0, 8.0, 20.0])[:, None, None] * np.ones((4, 2, 2))
        v = np.array([1.0, 2.0, 3.0, 10.0])[:, None, None] * np.ones((4, 2, 2))
        t = np.array([300.0, 290.0, 275.0, 220.0])[:, None, None] * np.ones((4, 2, 2))
        q = np.array([0.018, 0.012, 0.004, 0.0001])[:, None, None] * np.ones((4, 2, 2))

        ds_hpa = xr.Dataset(
            {
                "U": (("level", "lat", "lon"), u, {"units": "m/s"}),
                "V": (("level", "lat", "lon"), v, {"units": "m/s"}),
                "T": (("level", "lat", "lon"), t, {"units": "K"}),
                "Q": (("level", "lat", "lon"), q, {"units": "kg kg-1"}),
            },
            coords={
                "level": ("level", levels_hpa, {"units": "hPa"}),
                "lat": lat,
                "lon": lon,
            },
        )
        ds_pa = xr.Dataset(
            {
                "U": (("plev", "lat", "lon"), u, {"units": "m s-1"}),
                "V": (("plev", "lat", "lon"), v, {"units": "m s-1"}),
                "T": (("plev", "lat", "lon"), t - 273.15, {"units": "degree_Celsius"}),
                "Q": (("plev", "lat", "lon"), q * 1000.0, {"units": "g kg-1"}),
            },
            coords={
                "plev": ("plev", levels_hpa * 100.0, {"units": "Pa"}),
                "lat": lat,
                "lon": lon,
            },
        )

        asdeq = air_sea_disequilibrium(
            xr.DataArray(
                np.full((2, 2), 65.0),
                dims=("lat", "lon"),
                coords={"lat": lat, "lon": lon},
            ),
            xr.DataArray(
                np.full((2, 2), 301.0),
                dims=("lat", "lon"),
                coords={"lat": lat, "lon": lon},
            ),
            xr.DataArray(
                np.full((2, 2), 205.0),
                dims=("lat", "lon"),
                coords={"lat": lat, "lon": lon},
            ),
        )

        ref_vws = vertical_wind_shear(ds_hpa, level_coord="level")
        res_vws = vertical_wind_shear(ds_pa, level_coord="plev")
        np.testing.assert_allclose(res_vws.values, ref_vws.values, rtol=1e-6, atol=1e-6)

        ref_chi = entropy_deficit(ds_hpa, asdeq, level_coord="level")
        res_chi = entropy_deficit(ds_pa, asdeq, level_coord="plev")
        np.testing.assert_allclose(res_chi.values, ref_chi.values, rtol=1e-6, atol=1e-6)

    def test_gpi_potential_intensity_with_pint_inputs(self):
        levels = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0])
        temp = np.array([299.0, 294.0, 289.0, 280.0, 266.0, 241.0, 219.0, 200.0])
        mixr = np.array([0.017, 0.014, 0.011, 0.006, 0.002, 0.0004, 0.00005, 0.00001])

        ref = potential_intensity(
            xr.DataArray(301.0, attrs={"units": "K"}),
            xr.DataArray(101000.0, attrs={"units": "Pa"}),
            xr.DataArray(levels, dims=("level",), attrs={"units": "hPa"}),
            xr.DataArray(temp, dims=("level",), attrs={"units": "K"}),
            xr.DataArray(mixr, dims=("level",), attrs={"units": "kg/kg"}),
        )

        res = potential_intensity(
            xr.DataArray(np.asarray(301.0 - 273.15) * units.degC),
            xr.DataArray(np.asarray(1010.0) * units.hPa),
            xr.DataArray((levels * 100.0) * units.Pa, dims=("level",)),
            xr.DataArray((temp - 273.15) * units.degC, dims=("level",)),
            xr.DataArray((mixr * 1000.0) * units("g/kg"), dims=("level",)),
        )

        assert is_pint_backed(res.pi) and res.pi.data.units == units("m / s")
        assert (
            is_pint_backed(res.min_pressure)
            and res.min_pressure.data.units == units.hPa
        )
        np.testing.assert_allclose(_mag(res.pi), ref.pi.values, rtol=1e-5)
        np.testing.assert_allclose(
            _mag(res.min_pressure), ref.min_pressure.values, rtol=1e-5
        )
