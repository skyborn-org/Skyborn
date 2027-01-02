"""Tests verifying lazy Dask execution via xr.apply_ufunc across xarray APIs."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest
import xarray as xr

dask = pytest.importorskip("dask")
from dask.callbacks import Callback  # noqa: E402


class _ComputeCounter(Callback):
    """Dask callback that counts executed tasks to prove laziness."""

    def __init__(self) -> None:
        self.task_count = 0

    def _pretask(self, key, dask_graph, state) -> None:
        self.task_count += 1


def _assert_lazy_da(da: xr.DataArray) -> None:
    assert isinstance(da, xr.DataArray)
    assert hasattr(da.data, "chunks")
    assert da.data.chunks is not None


def _assert_lazy_ds(ds: xr.Dataset) -> None:
    assert isinstance(ds, xr.Dataset)
    assert len(ds.data_vars) > 0
    for name, var in ds.data_vars.items():
        assert hasattr(var.data, "chunks"), f"Variable '{name}' is not Dask-backed"
        assert var.data.chunks is not None, f"Variable '{name}' has None chunks"


def _assert_datasets_close(
    actual: xr.Dataset, expected: xr.Dataset, *, rtol: float = 1e-5, atol: float = 1e-6
) -> None:
    assert set(actual.data_vars) == set(expected.data_vars)
    for name in expected.data_vars:
        a = np.asarray(actual[name].values)
        e = np.asarray(expected[name].values)
        assert a.shape == e.shape, f"Shape mismatch for '{name}'"
        if np.issubdtype(e.dtype, np.bool_):
            assert np.array_equal(a, e), f"Bool mismatch for '{name}'"
        else:
            assert np.allclose(
                a, e, rtol=rtol, atol=atol, equal_nan=True
            ), f"Value mismatch for '{name}'"


def _assert_core_dim_error(exc_info: pytest.ExceptionInfo, dim: str) -> None:
    msg = str(exc_info.value)
    assert dim in msg
    assert f".chunk({{{dim!r}: -1}})" in msg


# ---------------------------------------------------------------------------
# 1. Shared helper tests
# ---------------------------------------------------------------------------


def test_dask_helper_eager_and_chunked() -> None:
    from skyborn._dask import (
        any_dask_backed,
        ensure_contiguous_array,
        is_dask_backed,
        validate_single_chunk_core_dims,
    )

    eager = xr.DataArray(np.ones((4, 6)), dims=("lat", "lon"))
    chunked = eager.chunk({"lat": 2, "lon": -1})

    assert not is_dask_backed(eager)
    assert not is_dask_backed(None)
    assert is_dask_backed(chunked)
    assert any_dask_backed(eager, chunked)
    assert not any_dask_backed(eager, None)

    validate_single_chunk_core_dims(chunked, ["lon"], func_name="demo")
    with pytest.raises(ValueError) as exc:
        validate_single_chunk_core_dims(chunked, ["lat"], func_name="demo")
    _assert_core_dim_error(exc, "lat")

    strided = np.arange(12, dtype=np.float64).reshape(3, 4).T
    assert not strided.flags.c_contiguous
    c_arr = ensure_contiguous_array(strided, order="C")
    f_arr = ensure_contiguous_array(strided, order="F")
    assert c_arr.flags.c_contiguous
    assert f_arr.flags.f_contiguous


# ---------------------------------------------------------------------------
# 2. Gradients
# ---------------------------------------------------------------------------


def test_gradients_lazy_1d_to_4d_and_chunk_validation() -> None:
    from skyborn.gradients import (
        calculate_gradient,
        calculate_meridional_gradient,
        calculate_vertical_gradient,
        calculate_zonal_gradient,
    )

    rng = np.random.default_rng(42)
    time = np.arange(4)
    level = np.array([100000.0, 85000.0, 50000.0, 20000.0])
    lat = np.linspace(-60.0, 60.0, 6)
    lon = np.linspace(0.0, 300.0, 8)

    da_1d = xr.DataArray(
        rng.standard_normal(8), dims=("lon",), coords={"lon": lon}, name="f1d"
    )
    da_4d = xr.DataArray(
        rng.standard_normal((4, 4, 6, 8)),
        dims=("time", "level", "lat", "lon"),
        coords={"time": time, "level": level, "lat": lat, "lon": lon},
        attrs={"units": "K"},
        name="temp",
    )

    # 1D gradient
    eager_1d = calculate_gradient(da_1d, axis="lon")
    counter = _ComputeCounter()
    with counter:
        lazy_1d = calculate_gradient(da_1d.chunk({"lon": -1}), axis="lon")
        assert counter.task_count == 0
    _assert_lazy_da(lazy_1d)
    assert np.allclose(lazy_1d.compute().values, eager_1d.values, equal_nan=True)

    # 4D generic, meridional, vertical, zonal
    chunked_lon = da_4d.chunk({"time": 2, "level": 2, "lat": 3, "lon": -1})
    chunked_lat = da_4d.chunk({"time": 2, "level": 2, "lat": -1, "lon": 4})
    chunked_lev = da_4d.chunk({"time": 2, "level": -1, "lat": 3, "lon": 4})

    eager_grad = calculate_gradient(da_4d, axis="lon")
    eager_merid = calculate_meridional_gradient(da_4d)
    eager_vert = calculate_vertical_gradient(da_4d)
    eager_zonal = calculate_zonal_gradient(da_4d)

    counter = _ComputeCounter()
    with counter:
        lazy_grad = calculate_gradient(chunked_lon, axis="lon")
        lazy_merid = calculate_meridional_gradient(chunked_lat)
        lazy_vert = calculate_vertical_gradient(chunked_lev)
        lazy_zonal = calculate_zonal_gradient(chunked_lon)
        assert counter.task_count == 0

    for lazy_out, eager_out in (
        (lazy_grad, eager_grad),
        (lazy_merid, eager_merid),
        (lazy_vert, eager_vert),
        (lazy_zonal, eager_zonal),
    ):
        _assert_lazy_da(lazy_out)
        assert lazy_out.dims == eager_out.dims
        assert lazy_out.attrs == eager_out.attrs
        assert lazy_out.name == eager_out.name
        assert np.allclose(lazy_out.compute().values, eager_out.values, equal_nan=True)

    # Misaligned core chunk raises ValueError
    with pytest.raises(ValueError) as exc:
        calculate_meridional_gradient(chunked_lon)
    _assert_core_dim_error(exc, "lat")

    with pytest.raises(ValueError) as exc:
        calculate_zonal_gradient(chunked_lat)
    _assert_core_dim_error(exc, "lon")

    with pytest.raises(ValueError) as exc:
        calculate_vertical_gradient(chunked_lon)
    _assert_core_dim_error(exc, "level")


# ---------------------------------------------------------------------------
# 3. Gridfill
# ---------------------------------------------------------------------------


def test_gridfill_lazy_fill_spherical_vector_and_coverage() -> None:
    from skyborn.gridfill.xarray import (
        fill,
        gridfill,
        gridfill_vector,
        validate_grid_coverage,
    )

    lat = np.linspace(-75.0, 75.0, 8)
    lon = np.linspace(0.0, 330.0, 12)
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    base = np.cos(np.radians(lat_2d)) * np.sin(np.radians(lon_2d))

    arr_3d = np.stack([base, base * 1.5, base * 0.8, base * 1.2], axis=0)
    arr_3d[:, 2:4, 4:6] = np.nan
    da_3d = xr.DataArray(
        arr_3d,
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(4), "lat": lat, "lon": lon},
        attrs={"units": "K"},
        name="field",
    )
    chunked_3d = da_3d.chunk({"time": 2, "lat": -1, "lon": -1})

    # Legacy planar fill
    eager_fill = fill(da_3d, eps=1e-3, itermax=50)
    counter = _ComputeCounter()
    with counter:
        lazy_fill = fill(chunked_3d, eps=1e-3, itermax=50)
        assert counter.task_count == 0
    _assert_lazy_da(lazy_fill)
    assert np.allclose(
        lazy_fill.compute().values, eager_fill.values, rtol=1e-5, atol=1e-5
    )

    # Spherical scalar gridfill
    eager_gf = gridfill(da_3d, method="harmonic", max_iter=50)
    counter = _ComputeCounter()
    with counter:
        lazy_gf = gridfill(chunked_3d, method="harmonic", max_iter=50)
        assert counter.task_count == 0
    _assert_lazy_da(lazy_gf)
    assert np.allclose(
        lazy_gf.compute().values, eager_gf.values, rtol=1e-5, atol=1e-5
    )

    # return_info=True must raise ValueError on Dask inputs
    with pytest.raises(ValueError, match="compute"):
        gridfill(chunked_3d, return_info=True)

    # Spherical vector gridfill
    u_da = da_3d.copy(deep=True)
    v_da = (da_3d * 0.5).rename("v")
    u_chunked = u_da.chunk({"time": 2, "lat": -1, "lon": -1})
    v_chunked = v_da.chunk({"time": 2, "lat": -1, "lon": -1})
    eager_u, eager_v = gridfill_vector(u_da, v_da, method="harmonic", max_iter=50)
    counter = _ComputeCounter()
    with counter:
        lazy_u, lazy_v = gridfill_vector(
            u_chunked, v_chunked, method="harmonic", max_iter=50
        )
        assert counter.task_count == 0
    _assert_lazy_da(lazy_u)
    _assert_lazy_da(lazy_v)
    assert np.allclose(lazy_u.compute().values, eager_u.values, rtol=1e-5, atol=1e-5)
    assert np.allclose(lazy_v.compute().values, eager_v.values, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="compute"):
        gridfill_vector(u_chunked, v_chunked, return_info=True)

    # validate_grid_coverage on Dask input matches eager
    eager_cov = validate_grid_coverage(da_3d)
    dask_cov = validate_grid_coverage(chunked_3d)
    assert dask_cov["valid"] == eager_cov["valid"]
    assert dask_cov["total_points"] == eager_cov["total_points"]
    assert dask_cov["missing_points"] == eager_cov["missing_points"]
    assert np.isclose(dask_cov["coverage"], eager_cov["coverage"])

    # Misaligned chunking along lat raises ValueError
    bad_chunk = da_3d.chunk({"time": 2, "lat": 4, "lon": -1})
    with pytest.raises(ValueError) as exc:
        fill(bad_chunk, eps=1e-3)
    _assert_core_dim_error(exc, "lat")

    with pytest.raises(ValueError) as exc:
        gridfill(bad_chunk)
    _assert_core_dim_error(exc, "lat")


# ---------------------------------------------------------------------------
# 4. Partial Mann-Kendall
# ---------------------------------------------------------------------------


def test_partial_mann_kendall_lazy_1d_and_3d() -> None:
    from skyborn.calc.mann_kendall.partial import partial_mann_kendall_xarray

    rng = np.random.default_rng(7)
    t = np.arange(15, dtype=np.float64)
    cov_1d = xr.DataArray(
        np.sin(t) + 0.1 * rng.standard_normal(15), dims=("time",), coords={"time": t}
    )
    data_1d = xr.DataArray(
        0.5 * t + 0.8 * cov_1d.values + 0.1 * rng.standard_normal(15),
        dims=("time",),
        coords={"time": t},
    )
    data_3d = xr.DataArray(
        0.3 * t[:, None, None]
        + 0.5 * cov_1d.values[:, None, None]
        + 0.2 * rng.standard_normal((15, 4, 6)),
        dims=("time", "lat", "lon"),
        coords={"time": t, "lat": np.arange(4), "lon": np.arange(6)},
    )

    eager_1d = partial_mann_kendall_xarray(data_1d, cov_1d, dim="time")
    counter = _ComputeCounter()
    with counter:
        lazy_1d = partial_mann_kendall_xarray(
            data_1d.chunk({"time": -1}), cov_1d.chunk({"time": -1}), dim="time"
        )
        assert counter.task_count == 0
    _assert_lazy_ds(lazy_1d)
    _assert_datasets_close(lazy_1d.compute(), eager_1d)

    eager_3d = partial_mann_kendall_xarray(data_3d, cov_1d, dim="time")
    counter = _ComputeCounter()
    with counter:
        lazy_3d = partial_mann_kendall_xarray(
            data_3d.chunk({"time": -1, "lat": 2, "lon": 3}),
            cov_1d.chunk({"time": -1}),
            dim="time",
        )
        assert counter.task_count == 0
    _assert_lazy_ds(lazy_3d)
    _assert_datasets_close(lazy_3d.compute(), eager_3d)

    with pytest.raises(ValueError) as exc:
        partial_mann_kendall_xarray(
            data_3d.chunk({"time": 5, "lat": 2, "lon": 3}), cov_1d, dim="time"
        )
    _assert_core_dim_error(exc, "time")


# ---------------------------------------------------------------------------
# 5. GPI / Potential Intensity
# ---------------------------------------------------------------------------


def test_gpi_lazy_1d_3d_4d_and_chunk_validation() -> None:
    from skyborn.calc.GPI.xarray import pi_log_decomposition, potential_intensity

    p_vals = np.array(
        [1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0], dtype=np.float32
    )
    t_prof = np.array(
        [300.0, 295.0, 290.0, 280.0, 263.0, 238.0, 218.0, 200.0], dtype=np.float32
    )
    q_prof = np.array(
        [0.018, 0.015, 0.012, 0.007, 0.0025, 0.0005, 0.0001, 0.00002],
        dtype=np.float32,
    )

    p_da = xr.DataArray(p_vals, dims=("level",), attrs={"units": "hPa"})
    t_1d = xr.DataArray(
        t_prof, dims=("level",), coords={"level": p_vals}, attrs={"units": "K"}
    )
    q_1d = xr.DataArray(
        q_prof, dims=("level",), coords={"level": p_vals}, attrs={"units": "kg/kg"}
    )
    sst_0d = xr.DataArray(np.float32(302.0), attrs={"units": "K"})
    psl_0d = xr.DataArray(np.float32(101000.0), attrs={"units": "Pa"})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eager_1d = potential_intensity(sst_0d, psl_0d, p_da, t_1d, q_1d)
        counter = _ComputeCounter()
        with counter:
            lazy_1d = potential_intensity(
                sst_0d,
                psl_0d,
                p_da.chunk({"level": -1}),
                t_1d.chunk({"level": -1}),
                q_1d.chunk({"level": -1}),
            )
            assert counter.task_count == 0
        _assert_lazy_ds(lazy_1d)
        _assert_datasets_close(lazy_1d.compute(), eager_1d, rtol=1e-4, atol=1e-4)

        # 3D gridded
        lat = np.linspace(10.0, 25.0, 4)
        lon = np.linspace(120.0, 150.0, 6)
        sst_3d = xr.DataArray(
            np.full((4, 6), 302.0, dtype=np.float32),
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "K"},
        )
        psl_3d = xr.DataArray(
            np.full((4, 6), 101000.0, dtype=np.float32),
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
            attrs={"units": "Pa"},
        )
        t_3d = xr.DataArray(
            np.broadcast_to(t_prof[:, None, None], (8, 4, 6)).copy(),
            dims=("level", "lat", "lon"),
            coords={"level": p_vals, "lat": lat, "lon": lon},
            attrs={"units": "K"},
        )
        q_3d = xr.DataArray(
            np.broadcast_to(q_prof[:, None, None], (8, 4, 6)).copy(),
            dims=("level", "lat", "lon"),
            coords={"level": p_vals, "lat": lat, "lon": lon},
            attrs={"units": "kg/kg"},
        )

        eager_3d = potential_intensity(sst_3d, psl_3d, p_da, t_3d, q_3d)
        eager_dec = pi_log_decomposition(sst_3d, psl_3d, p_da, t_3d, q_3d)
        chunks_2d = {"lat": 2, "lon": 3}
        chunks_3d = {"level": -1, "lat": 2, "lon": 3}
        counter = _ComputeCounter()
        with counter:
            lazy_3d = potential_intensity(
                sst_3d.chunk(chunks_2d),
                psl_3d.chunk(chunks_2d),
                p_da.chunk({"level": -1}),
                t_3d.chunk(chunks_3d),
                q_3d.chunk(chunks_3d),
            )
            lazy_dec = pi_log_decomposition(
                sst_3d.chunk(chunks_2d),
                psl_3d.chunk(chunks_2d),
                p_da.chunk({"level": -1}),
                t_3d.chunk(chunks_3d),
                q_3d.chunk(chunks_3d),
            )
            assert counter.task_count == 0
        _assert_lazy_ds(lazy_3d)
        _assert_lazy_ds(lazy_dec)
        _assert_datasets_close(lazy_3d.compute(), eager_3d, rtol=1e-4, atol=1e-4)
        _assert_datasets_close(lazy_dec.compute(), eager_dec, rtol=1e-4, atol=1e-4)

        # 4D gridded
        time = np.arange(4)
        sst_4d = sst_3d.expand_dims(time=time).copy()
        psl_4d = psl_3d.expand_dims(time=time).copy()
        t_4d = t_3d.expand_dims(time=time).copy()
        q_4d = q_3d.expand_dims(time=time).copy()
        eager_4d = potential_intensity(sst_4d, psl_4d, p_da, t_4d, q_4d)
        counter = _ComputeCounter()
        with counter:
            lazy_4d = potential_intensity(
                sst_4d.chunk({"time": 2, "lat": 2, "lon": 3}),
                psl_4d.chunk({"time": 2, "lat": 2, "lon": 3}),
                p_da.chunk({"level": -1}),
                t_4d.chunk({"time": 2, "level": -1, "lat": 2, "lon": 3}),
                q_4d.chunk({"time": 2, "level": -1, "lat": 2, "lon": 3}),
            )
            assert counter.task_count == 0
        _assert_lazy_ds(lazy_4d)
        _assert_datasets_close(lazy_4d.compute(), eager_4d, rtol=1e-4, atol=1e-4)

        # Misaligned vertical chunking raises ValueError
        with pytest.raises(ValueError) as exc:
            potential_intensity(
                sst_3d.chunk(chunks_2d),
                psl_3d.chunk(chunks_2d),
                p_da,
                t_3d.chunk({"level": 4, "lat": 2, "lon": 3}),
                q_3d.chunk({"level": 4, "lat": 2, "lon": 3}),
            )
        _assert_core_dim_error(exc, "level")


def test_gpi_dask_error_flag_reduction_preserves_failure() -> None:
    from skyborn.calc.GPI.xarray import _reduce_dask_error_flag

    cases = [
        ([1, 1], 1),
        ([0, 1], 0),
        ([1, 0], 0),
        ([0, 0], 0),
        ([0, 2], 2),
        ([1, 3], 3),
        ([-1, 1], -1),
    ]
    for values, expected in cases:
        err_da = xr.DataArray(
            np.asarray(values, dtype=np.int64), dims=("chunk",)
        ).chunk({"chunk": 1})
        counter = _ComputeCounter()
        with counter:
            reduced = _reduce_dask_error_flag(err_da)
            assert counter.task_count == 0
        assert int(reduced.compute().item()) == expected


# ---------------------------------------------------------------------------
# 6. Geostrophic Wind
# ---------------------------------------------------------------------------


def test_geostrophic_wind_lazy_2d_3d_4d_and_missing_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "geostrophicwind", raising=False)
    from skyborn.calc.geostrophic.xarray import geostrophic_wind

    lat = np.linspace(20.0, 60.0, 6)
    lon = np.linspace(0.0, 300.0, 8)
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    z_base = 5500.0 + 100.0 * np.sin(np.radians(lat_2d)) * np.cos(np.radians(lon_2d))

    z_2d = xr.DataArray(
        z_base,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        attrs={"units": "m"},
    )
    z_4d = xr.DataArray(
        np.broadcast_to(z_base[None, None, :, :], (4, 2, 6, 8)).copy(),
        dims=("time", "level", "lat", "lon"),
        coords={"time": np.arange(4), "level": [500.0, 200.0], "lat": lat, "lon": lon},
        attrs={"units": "m"},
    )

    eager_2d = geostrophic_wind(z_2d)
    eager_4d = geostrophic_wind(z_4d)
    counter = _ComputeCounter()
    with counter:
        lazy_2d = geostrophic_wind(z_2d.chunk({"lat": -1, "lon": -1}))
        lazy_4d = geostrophic_wind(
            z_4d.chunk({"time": 2, "level": 1, "lat": -1, "lon": -1})
        )
        assert counter.task_count == 0
    _assert_lazy_ds(lazy_2d)
    _assert_lazy_ds(lazy_4d)
    _assert_datasets_close(lazy_2d.compute(), eager_2d)
    _assert_datasets_close(lazy_4d.compute(), eager_4d)

    # Sentinel missing_value + geopotential unit conversion stays lazy
    phi_3d = xr.DataArray(
        np.broadcast_to(z_base[None, :, :] * 9.80665, (4, 6, 8)).copy(),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(4), "lat": lat, "lon": lon},
        attrs={"units": "m**2 s**-2"},
    )
    phi_3d.values[0, 2, 3] = -9999.0
    eager_phi = geostrophic_wind(phi_3d, missing_value=-9999.0)
    counter = _ComputeCounter()
    with counter:
        lazy_phi = geostrophic_wind(
            phi_3d.chunk({"time": 2, "lat": -1, "lon": -1}), missing_value=-9999.0
        )
        assert counter.task_count == 0
    _assert_lazy_ds(lazy_phi)
    _assert_datasets_close(lazy_phi.compute(), eager_phi)

    with pytest.raises(ValueError) as exc:
        geostrophic_wind(z_4d.chunk({"time": 2, "level": 1, "lat": 3, "lon": -1}))
    _assert_core_dim_error(exc, "lat")


# ---------------------------------------------------------------------------
# 7. WMO Tropopause
# ---------------------------------------------------------------------------


def test_trop_wmo_lazy_1d_3d_4d_and_unsorted_dask_pressure() -> None:
    from skyborn.calc.troposphere.xarray import trop_wmo

    p_asc = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 500.0, 700.0, 1000.0])
    t_prof = np.array([215.0, 212.0, 210.0, 215.0, 225.0, 235.0, 255.0, 275.0, 295.0])

    t_1d = xr.DataArray(t_prof, dims=("level",), coords={"level": p_asc})
    t_4d = xr.DataArray(
        np.broadcast_to(t_prof[None, :, None, None], (4, 9, 4, 6)).copy(),
        dims=("time", "level", "lat", "lon"),
        coords={
            "time": np.arange(4),
            "level": p_asc,
            "lat": np.linspace(10.0, 40.0, 4),
            "lon": np.linspace(0.0, 50.0, 6),
        },
    )

    eager_1d = trop_wmo(t_1d)
    eager_4d = trop_wmo(t_4d)
    counter = _ComputeCounter()
    with counter:
        lazy_1d = trop_wmo(t_1d.chunk({"level": -1}))
        lazy_4d = trop_wmo(t_4d.chunk({"time": 2, "level": -1, "lat": 2, "lon": 3}))
        assert counter.task_count == 0
    _assert_lazy_ds(lazy_1d)
    _assert_lazy_ds(lazy_4d)
    _assert_datasets_close(lazy_1d.compute(), eager_1d)
    _assert_datasets_close(lazy_4d.compute(), eager_4d)

    # Unsorted 1D Dask pressure (avoids eager pressure.values read)
    p_desc = p_asc[::-1]
    t_desc = t_prof[::-1]
    t_3d_u = xr.DataArray(
        np.broadcast_to(t_desc[:, None, None], (9, 4, 6)).copy(),
        dims=("level", "lat", "lon"),
        coords={"lat": np.arange(4), "lon": np.arange(6)},
    )
    p_1d_u = xr.DataArray(p_desc, dims=("level",))
    eager_unsorted = trop_wmo(t_3d_u, pressure=p_1d_u, auto_sort_levels=True)
    counter = _ComputeCounter()
    with counter:
        lazy_unsorted = trop_wmo(
            t_3d_u.chunk({"level": -1, "lat": 2, "lon": 3}),
            pressure=p_1d_u.chunk({"level": -1}),
            auto_sort_levels=True,
        )
        assert counter.task_count == 0
    _assert_lazy_ds(lazy_unsorted)
    _assert_datasets_close(lazy_unsorted.compute(), eager_unsorted)

    with pytest.raises(ValueError) as exc:
        trop_wmo(t_4d.chunk({"time": 2, "level": 3, "lat": 2, "lon": 3}))
    _assert_core_dim_error(exc, "level")


# ---------------------------------------------------------------------------
# 8. Calculations: linear_regression & spatial_correlation
# ---------------------------------------------------------------------------


def test_calculations_lazy_linear_regression_and_spatial_correlation() -> None:
    from skyborn.calc.calculations import linear_regression, spatial_correlation

    rng = np.random.default_rng(123)
    time = np.arange(20)
    pred = xr.DataArray(
        np.linspace(-1.0, 1.0, 20), dims=("time",), coords={"time": time}
    )
    arr = 2.0 * pred.values[:, None, None] + 0.3 * rng.standard_normal((20, 6, 8))
    arr[0, 1, 2] = np.nan
    data = xr.DataArray(
        arr,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": np.arange(6), "lon": np.arange(8)},
    )
    data_chunked = data.chunk({"time": -1, "lat": 3, "lon": 4})
    pred_chunked = pred.chunk({"time": -1})

    eager_slope, eager_p = linear_regression(data, pred)
    eager_r, eager_rp = spatial_correlation(data, pred)

    counter = _ComputeCounter()
    with counter:
        lazy_slope, lazy_p = linear_regression(data_chunked, pred_chunked)
        lazy_r, lazy_rp = spatial_correlation(data_chunked, pred_chunked)
        assert counter.task_count == 0

    for lazy_out, eager_out in (
        (lazy_slope, eager_slope),
        (lazy_p, eager_p),
        (lazy_r, eager_r),
        (lazy_rp, eager_rp),
    ):
        _assert_lazy_da(lazy_out)
        assert lazy_out.dims == eager_out.dims
        assert lazy_out.attrs == eager_out.attrs
        assert np.allclose(lazy_out.compute().values, eager_out.values, equal_nan=True)

    with pytest.raises(ValueError) as exc:
        linear_regression(data.chunk({"time": 10, "lat": 3, "lon": 4}), pred)
    _assert_core_dim_error(exc, "time")

    with pytest.raises(ValueError) as exc:
        spatial_correlation(data.chunk({"time": 10, "lat": 3, "lon": 4}), pred)
    _assert_core_dim_error(exc, "time")


# ---------------------------------------------------------------------------
# 9. Lanczos Filter
# ---------------------------------------------------------------------------


def test_lanczos_filter_lazy_1d_2d_3d_and_chunk_validation() -> None:
    from skyborn.calc.filter.lanczos import lanczos_filter

    rng = np.random.default_rng(99)
    da_3d = xr.DataArray(
        rng.standard_normal((24, 12, 16)),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(24), "lat": np.arange(12), "lon": np.arange(16)},
        attrs={"units": "m/s"},
        name="u",
    )

    # 1D filter along time (chunked along lat/lon)
    eager_1d = lanczos_filter(da_3d, cutoff_freq=0.1, window=7, dim="time")
    counter = _ComputeCounter()
    with counter:
        lazy_1d = lanczos_filter(
            da_3d.chunk({"time": -1, "lat": 6, "lon": 8}),
            cutoff_freq=0.1,
            window=7,
            dim="time",
        )
        assert counter.task_count == 0
    _assert_lazy_da(lazy_1d)
    assert lazy_1d.dims == eager_1d.dims
    assert lazy_1d.attrs == eager_1d.attrs
    assert np.allclose(lazy_1d.compute().values, eager_1d.values, equal_nan=True)

    # 2D filter along lat/lon (chunked along time)
    eager_2d = lanczos_filter(
        da_3d, cutoff_freq={"lat": 0.2, "lon": 0.2}, window=5, dim=["lat", "lon"]
    )
    counter = _ComputeCounter()
    with counter:
        lazy_2d = lanczos_filter(
            da_3d.chunk({"time": 8, "lat": -1, "lon": -1}),
            cutoff_freq={"lat": 0.2, "lon": 0.2},
            window=5,
            dim=["lat", "lon"],
        )
        assert counter.task_count == 0
    _assert_lazy_da(lazy_2d)
    assert np.allclose(lazy_2d.compute().values, eager_2d.values, equal_nan=True)

    # 3D filter (single chunk across all 3 filtered dims)
    eager_3d = lanczos_filter(
        da_3d, cutoff_freq=0.2, window=5, dim=["time", "lat", "lon"]
    )
    counter = _ComputeCounter()
    with counter:
        lazy_3d = lanczos_filter(
            da_3d.chunk({"time": -1, "lat": -1, "lon": -1}),
            cutoff_freq=0.2,
            window=5,
            dim=["time", "lat", "lon"],
        )
        assert counter.task_count == 0
    _assert_lazy_da(lazy_3d)
    assert np.allclose(lazy_3d.compute().values, eager_3d.values, equal_nan=True)

    # High-pass with skipna=True
    da_nan = da_3d.copy(deep=True)
    da_nan.values[5, 2, 3] = np.nan
    eager_hp = lanczos_filter(
        da_nan, cutoff_freq=0.15, window=7, dim="time", pass_type="high", skipna=True
    )
    counter = _ComputeCounter()
    with counter:
        lazy_hp = lanczos_filter(
            da_nan.chunk({"time": -1, "lat": 6, "lon": 8}),
            cutoff_freq=0.15,
            window=7,
            dim="time",
            pass_type="high",
            skipna=True,
        )
        assert counter.task_count == 0
    _assert_lazy_da(lazy_hp)
    assert np.allclose(lazy_hp.compute().values, eager_hp.values, equal_nan=True)

    # Misaligned chunking raises ValueError
    with pytest.raises(ValueError) as exc:
        lanczos_filter(
            da_3d.chunk({"time": 8, "lat": 6, "lon": -1}),
            cutoff_freq=0.2,
            window=5,
            dim=["lat", "lon"],
        )
    _assert_core_dim_error(exc, "lat")
