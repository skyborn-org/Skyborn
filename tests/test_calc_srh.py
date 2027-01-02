import importlib

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import skyborn.calc.srh as srh_package
import skyborn.calc.srh.core as srh_core


def _sample_profile():
    """metpy 1.7.1 docstring sounding for storm_relative_helicity."""
    height = np.array([250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0])
    wdir_deg = np.array([165.0, 180.0, 190.0, 210.0, 220.0, 250.0])
    speed_knots = np.array([5.0, 15.0, 20.0, 30.0, 50.0, 60.0])
    rad = np.deg2rad(wdir_deg)
    speed_ms = speed_knots * 0.5144444444444445
    # meteorological "from" convention, as metpy's wind_components
    u = -speed_ms * np.sin(rad)
    v = -speed_ms * np.cos(rad)
    return height, u, v


def _sample_grid():
    height, u, v = _sample_profile()
    return (
        np.broadcast_to(height[:, None, None], (6, 2, 3)).copy(),
        np.broadcast_to(u[:, None, None], (6, 2, 3)).copy(),
        np.broadcast_to(v[:, None, None], (6, 2, 3)).copy(),
    )


def test_calc_package_exports_srh_submodule_and_function():
    calc_module = importlib.reload(importlib.import_module("skyborn.calc"))
    assert calc_module.srh is srh_package
    assert (
        calc_module.calculate_storm_relative_helicity
        is srh_package.calculate_storm_relative_helicity
    )


def test_srh_matches_metpy_reference():
    """metpy docstring case: depth=1km, storm=(7, 7) m/s -> 49.6086162."""
    height, u, v = _sample_profile()
    result = srh_package.calculate_storm_relative_helicity(
        height, u, v, depth=1000.0, storm_u=7.0, storm_v=7.0
    )
    assert_allclose(result[0], 49.6086162, rtol=1e-9)
    assert_allclose(result[1], 0.0, atol=1e-12)
    assert_allclose(result[2], 49.6086162, rtol=1e-9)


def test_srh_default_storm_is_zero():
    height, u, v = _sample_profile()
    result = srh_package.calculate_storm_relative_helicity(height, u, v, depth=1000.0)
    # metpy with storm=0
    assert_allclose(result[0], 14.6158, rtol=1e-3)
    assert_allclose(result[2], 14.6158, rtol=1e-3)


def test_srh_public_api_matches_backend():
    height, u, v = _sample_profile()
    public = srh_package.calculate_storm_relative_helicity(
        height, u, v, depth=1000.0, storm_u=7.0, storm_v=7.0
    )
    backend = srh_core.srh_profile(height, u, v, 1000.0, 0.0, 7.0, 7.0)
    assert_allclose(public, backend, rtol=1e-12, atol=1e-12)


def test_srh_grid_matches_backend_and_xarray():
    h3, u3, v3 = _sample_grid()

    grid = srh_core.srh_grid(h3, u3, v3, 1000.0, 0.0, 7.0, 7.0)
    profile = srh_core.srh_profile(
        h3[:, 0, 0], u3[:, 0, 0], v3[:, 0, 0], 1000.0, 0.0, 7.0, 7.0
    )
    for i, arr in enumerate(grid):
        assert_allclose(arr[0, 0], profile[i], rtol=1e-12, atol=1e-12)

    h_xr = xr.DataArray(
        h3,
        dims=["level", "lat", "lon"],
        coords={"level": h3[:, 0, 0], "lat": [0.0, 10.0], "lon": [100.0, 110.0, 120.0]},
    )
    u_xr = xr.DataArray(u3, dims=["level", "lat", "lon"])
    v_xr = xr.DataArray(v3, dims=["level", "lat", "lon"])

    public = srh_package.calculate_storm_relative_helicity(
        h_xr, u_xr, v_xr, depth=1000.0, storm_u=7.0, storm_v=7.0
    )
    assert all(isinstance(r, xr.DataArray) for r in public)
    assert public[0].dims == ("lat", "lon")
    for i, arr in enumerate(grid):
        assert_allclose(public[i].values, arr, rtol=1e-12, atol=1e-12)


def test_srh_bottom_offset():
    """A non-zero bottom changes the integration layer."""
    height, u, v = _sample_profile()
    surface = srh_package.calculate_storm_relative_helicity(
        height, u, v, depth=1000.0, storm_u=7.0, storm_v=7.0
    )
    elevated = srh_package.calculate_storm_relative_helicity(
        height, u, v, depth=1000.0, bottom=200.0, storm_u=7.0, storm_v=7.0
    )
    assert elevated[0] != surface[0]


def test_srh_nan_handling():
    height, u, v = _sample_profile()
    h2 = height.copy()
    u2 = u.copy()
    v2 = v.copy()
    h2[2] = np.nan
    u2[2] = np.nan
    v2[2] = np.nan
    result = srh_package.calculate_storm_relative_helicity(
        h2, u2, v2, depth=1000.0, storm_u=7.0, storm_v=7.0
    )
    assert all(np.isfinite(r) for r in result)


def test_srh_input_validation():
    with pytest.raises(ValueError, match="height must be 1D or 3D"):
        srh_package.calculate_storm_relative_helicity(
            np.ones((2, 2), dtype=float),
            np.ones((2, 2), dtype=float),
            np.ones((2, 2), dtype=float),
            depth=1000.0,
        )

    with pytest.raises(ValueError, match="height must be 1D"):
        srh_core.srh_profile(
            np.ones((2, 2), dtype=float),
            np.ones((2, 2), dtype=float),
            np.ones((2, 2), dtype=float),
            1000.0,
        )


def test_srh_profile_shape_mismatch():
    """Test that srh_profile rejects mismatched shapes."""
    with pytest.raises(ValueError, match="height, u, and v must share a shape"):
        srh_core.srh_profile(
            np.ones(5, dtype=float),
            np.ones(6, dtype=float),
            np.ones(5, dtype=float),
            1000.0,
        )


def test_srh_grid_validation():
    """Test validation for srh_grid: must be 3D and shapes must match."""
    # Test non-3D input
    with pytest.raises(ValueError, match="height must be 3D"):
        srh_core.srh_grid(
            np.ones((5,), dtype=float),
            np.ones((5,), dtype=float),
            np.ones((5,), dtype=float),
            1000.0,
        )

    # Test shape mismatch
    with pytest.raises(ValueError, match="height, u, and v must share a shape"):
        srh_core.srh_grid(
            np.ones((5, 3, 4), dtype=float),
            np.ones((5, 3, 5), dtype=float),
            np.ones((5, 3, 4), dtype=float),
            1000.0,
        )


def test_srh_1d_height_broadcast_and_2d_storm_motion():
    """1D height broadcast + 2D storm motion with Pint units and xarray metadata."""
    units = pytest.importorskip("metpy.units").units

    height, u, v = _sample_profile()
    nlat, nlon = 2, 3
    u3 = np.broadcast_to(u[:, None, None], (len(height), nlat, nlon)).copy()
    v3 = np.broadcast_to(v[:, None, None], (len(height), nlat, nlon)).copy()
    storm_u = np.array([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]], dtype=np.float64)
    storm_v = np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float64)

    lat = np.array([30.0, 35.0])
    lon = np.array([-100.0, -95.0, -90.0])
    h1_xr = xr.DataArray(height, dims=["level"], attrs={"units": "m"})
    u3_xr = xr.DataArray(
        u3,
        dims=["level", "lat", "lon"],
        coords={"level": height, "lat": lat, "lon": lon},
    )
    v3_xr = xr.DataArray(v3, dims=["level", "lat", "lon"])

    res_xr = srh_package.calculate_storm_relative_helicity(
        h1_xr, u3_xr, v3_xr, depth=1000.0, storm_u=storm_u, storm_v=storm_v
    )
    assert isinstance(res_xr[0], xr.DataArray)
    assert res_xr[0].dims == ("lat", "lon")
    assert_allclose(res_xr[0].coords["lat"].values, lat)
    assert_allclose(res_xr[0].coords["lon"].values, lon)

    for i in range(nlat):
        for j in range(nlon):
            exp = srh_core.srh_profile(
                height,
                u,
                v,
                1000.0,
                storm_u=float(storm_u[i, j]),
                storm_v=float(storm_v[i, j]),
            )
            for idx in range(3):
                assert_allclose(res_xr[idx].values[i, j], exp[idx], rtol=1e-12)

    # Pint unit conversion on 2D storm motion (knots -> m/s)
    su_kt = (storm_u / 0.5144444444444445) * units.knot
    sv_kt = (storm_v / 0.5144444444444445) * units.knot
    res_pint = srh_core.srh_grid(height, u3, v3, 1000.0, storm_u=su_kt, storm_v=sv_kt)
    for idx in range(3):
        assert_allclose(
            res_pint[idx].to("m**2 / s**2").m, res_xr[idx].values, rtol=1e-10
        )

    # Validation: 2D storm_u rejected on 1D profile, bad 2D shape rejected on grid
    with pytest.raises(ValueError, match="scalars"):
        srh_core.srh_profile(height, u, v, 1000.0, storm_u=storm_u)
    with pytest.raises(ValueError, match="storm_u must have shape"):
        srh_core.srh_grid(height, u3, v3, 1000.0, storm_u=np.zeros((4, 4)))


def test_bunkers_storm_motion_matches_metpy_and_chains_into_srh():
    """Verify Bunkers storm motion vs MetPy (1D/3D/Pint/xarray) and chain into SRH."""
    mpcalc = pytest.importorskip("metpy.calc")
    from metpy.units import units

    import skyborn.calc as scalc

    assert (
        scalc.calculate_bunkers_storm_motion
        is srh_package.calculate_bunkers_storm_motion
    )

    p = np.array([1000.0, 950.0, 900.0, 850.0, 700.0, 500.0, 400.0], dtype=np.float64)
    h = np.array([0.0, 500.0, 1000.0, 1500.0, 3000.0, 5500.0, 7000.0], dtype=np.float64)
    u = np.array([0.0, 4.0, 8.0, 12.0, 16.0, 22.0, 28.0], dtype=np.float64)
    v = np.array([5.0, 8.0, 10.0, 12.0, 10.0, 4.0, -2.0], dtype=np.float64)

    rm_ref, lm_ref, mean_ref = mpcalc.bunkers_storm_motion(
        p * units.hPa, u * units("m/s"), v * units("m/s"), h * units.m
    )
    rm, lm, mean = srh_package.calculate_bunkers_storm_motion(p, u, v, h)
    for got, ref in ((rm, rm_ref), (lm, lm_ref), (mean, mean_ref)):
        assert_allclose(got, ref.to("m/s").m, rtol=1e-6, atol=1e-6)

    # Ascending pressure order + Pint quantities
    q_rm, q_lm, q_mean = srh_package.calculate_bunkers_storm_motion(
        (p[::-1] * 100.0) * units.Pa,
        u[::-1] * units("m/s"),
        v[::-1] * units("m/s"),
        (h[::-1] / 1000.0) * units.km,
    )
    for got, ref in ((q_rm, rm), (q_lm, lm), (q_mean, mean)):
        assert_allclose([got[0].to("m/s").m, got[1].to("m/s").m], ref, rtol=1e-10)

    # 3D grid with 1D pressure and 1D height + xarray wrapping + chain into SRH
    nlat, nlon = 2, 3
    lat = np.array([30.0, 35.0])
    lon = np.array([-100.0, -95.0, -90.0])
    u3 = np.broadcast_to(u[:, None, None], (len(p), nlat, nlon)).copy()
    v3 = np.broadcast_to(v[:, None, None], (len(p), nlat, nlon)).copy()
    u3_xr = xr.DataArray(
        u3, dims=["level", "lat", "lon"], coords={"level": p, "lat": lat, "lon": lon}
    )
    v3_xr = xr.DataArray(v3, dims=["level", "lat", "lon"])

    rm_g, lm_g, mean_g = srh_package.calculate_bunkers_storm_motion(p, u3_xr, v3_xr, h)
    assert isinstance(rm_g[0], xr.DataArray)
    assert rm_g[0].dims == ("lat", "lon")
    assert_allclose(rm_g[0].coords["lat"].values, lat)
    assert_allclose(rm_g[0].values, np.full((nlat, nlon), rm[0]), rtol=1e-12)
    assert_allclose(rm_g[1].values, np.full((nlat, nlon), rm[1]), rtol=1e-12)
    assert_allclose(lm_g[0].values, np.full((nlat, nlon), lm[0]), rtol=1e-12)
    assert_allclose(mean_g[1].values, np.full((nlat, nlon), mean[1]), rtol=1e-12)

    # End-to-end Bunkers -> SRH on 3D grid with 1D height
    srh_grid_res = srh_package.calculate_storm_relative_helicity(
        h, u3_xr, v3_xr, depth=3000.0, storm_u=rm_g[0], storm_v=rm_g[1]
    )
    srh_1d_res = srh_package.calculate_storm_relative_helicity(
        h, u, v, depth=3000.0, storm_u=rm[0], storm_v=rm[1]
    )
    for idx in range(3):
        assert isinstance(srh_grid_res[idx], xr.DataArray)
        assert_allclose(
            srh_grid_res[idx].values, np.full((nlat, nlon), srh_1d_res[idx]), rtol=1e-12
        )


def test_bunkers_fallback_float32_widens_to_float64():
    """Fallback Bunkers widens float32 profiles to float64 before math."""
    p = np.array([1000.0, 950.0, 900.0, 800.0, 700.0, 600.0, 500.0, 400.0])
    u = np.array([2.0, 5.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0])
    v = np.array([1.0, 4.0, 6.0, 7.0, 6.0, 5.0, 4.0, 3.0])
    h = np.array([100.0, 550.0, 1050.0, 2050.0, 3150.0, 4400.0, 5800.0, 7400.0])

    ref = srh_core._bunkers_profile_fallback(p, u, v, h)
    f32 = srh_core._bunkers_profile_fallback(
        p.astype(np.float32),
        u.astype(np.float32),
        v.astype(np.float32),
        h.astype(np.float32),
    )
    for got_pair, ref_pair in zip(f32, ref):
        assert_allclose(got_pair, ref_pair, rtol=1e-12, atol=1e-12)
