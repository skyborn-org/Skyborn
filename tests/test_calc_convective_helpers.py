"""Unit tests for shared convective grid and xarray helpers."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_array_equal

from skyborn.calc._convective_helpers import (
    _as_grid_float_array,
    _as_numpy,
    _pack_if_noncontiguous,
    _wrap_xarray_result,
)


def test_as_numpy_extracts_xarray_values_and_passes_through_arrays():
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    da = xr.DataArray(arr, dims=["level"])

    assert _as_numpy(da) is arr
    assert _as_numpy(arr) is arr
    assert _as_numpy([1.0, 2.0]) == [1.0, 2.0]


def test_as_grid_float_array_preserves_float32_broadcast_view():
    levels = np.array([1000.0, 850.0, 700.0], dtype=np.float32)
    bcast = np.broadcast_to(levels[:, None, None], (3, 4, 5))

    preserved = _as_grid_float_array(bcast, allow_f32_broadcast=True)
    assert preserved.dtype == np.float32
    assert preserved.strides == bcast.strides
    assert np.shares_memory(preserved, levels)

    promoted = _as_grid_float_array(bcast, allow_f32_broadcast=False)
    assert promoted.dtype == np.float64
    assert_array_equal(promoted, bcast.astype(np.float64))


def test_as_grid_float_array_converts_non_broadcast_float32_and_keeps_float64():
    f32_grid = np.ones((3, 2, 2), dtype=np.float32)
    out_f64 = _as_grid_float_array(f32_grid, allow_f32_broadcast=True)
    assert out_f64.dtype == np.float64
    assert_array_equal(out_f64, f32_grid.astype(np.float64))

    f64_grid = np.ones((3, 2, 2), dtype=np.float64)
    assert _as_grid_float_array(f64_grid) is f64_grid

    da_f64 = xr.DataArray(f64_grid, dims=["level", "lat", "lon"])
    assert _as_grid_float_array(da_f64) is f64_grid


def test_pack_if_noncontiguous_preserves_c_and_f_contiguous_zero_copy():
    c_arr = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    f_arr = np.asfortranarray(c_arr)

    assert _pack_if_noncontiguous(c_arr) is c_arr
    assert _pack_if_noncontiguous(f_arr) is f_arr


def test_pack_if_noncontiguous_handles_broadcast_1d_and_strided_views():
    levels_f32 = np.array([1000.0, 850.0, 500.0], dtype=np.float32)
    bcast_f32 = np.broadcast_to(levels_f32[:, None, None], (3, 4, 5))

    kept = _pack_if_noncontiguous(bcast_f32, allow_broadcast_1d=True)
    assert kept is bcast_f32
    assert kept.dtype == np.float32

    packed_bcast = _pack_if_noncontiguous(bcast_f32, allow_broadcast_1d=False)
    assert packed_bcast is not bcast_f32
    assert packed_bcast.flags.c_contiguous
    assert packed_bcast.dtype == np.float64
    assert_array_equal(packed_bcast, bcast_f32.astype(np.float64))

    base = np.arange(48, dtype=np.float64).reshape(3, 4, 4)
    strided = base[:, ::2, ::2]
    assert not strided.flags.c_contiguous
    assert not strided.flags.f_contiguous

    packed_strided = _pack_if_noncontiguous(strided, allow_broadcast_1d=True)
    assert packed_strided is not strided
    assert packed_strided.flags.c_contiguous
    assert packed_strided.dtype == np.float64
    assert_array_equal(packed_strided, strided)


def test_wrap_xarray_result_preserves_2d_coords_and_attrs():
    template = xr.DataArray(
        np.zeros((3, 2, 4), dtype=np.float64),
        dims=["level", "lat", "lon"],
        coords={
            "level": [1000.0, 850.0, 500.0],
            "lat": [10.0, 20.0],
            "lon": [100.0, 110.0, 120.0, 130.0],
        },
    )
    values = np.arange(8, dtype=np.float64).reshape(2, 4)

    result = _wrap_xarray_result(
        template,
        values,
        units="J kg-1",
        long_name="CAPE/CIN",
    )

    assert isinstance(result, xr.DataArray)
    assert result.dims == ("lat", "lon")
    assert set(result.coords) == {"lat", "lon"}
    assert_array_equal(result.coords["lat"].values, [10.0, 20.0])
    assert_array_equal(result.coords["lon"].values, [100.0, 110.0, 120.0, 130.0])
    assert result.attrs == {"units": "J kg-1", "long_name": "CAPE/CIN"}
    assert_array_equal(result.values, values)


def test_wrap_xarray_result_handles_missing_coords_and_dim_fallback():
    no_coord_template = xr.DataArray(
        np.zeros((3, 2, 3), dtype=np.float64),
        dims=["z", "y_idx", "x_idx"],
    )
    values = np.ones((2, 3), dtype=np.float64)

    wrapped = _wrap_xarray_result(
        no_coord_template,
        values,
        units="m2 s-2",
        long_name="storm-relative helicity",
    )
    assert wrapped.dims == ("y_idx", "x_idx")
    assert dict(wrapped.coords) == {}
    assert wrapped.attrs == {
        "units": "m2 s-2",
        "long_name": "storm-relative helicity",
    }

    scalar_template = xr.DataArray(1.0)
    fallback = _wrap_xarray_result(
        scalar_template,
        values,
        units="J kg-1",
        long_name="DCAPE",
    )
    assert fallback.dims == ("y", "x")
    assert fallback.attrs == {"units": "J kg-1", "long_name": "DCAPE"}


def test_wrap_xarray_result_requires_keyword_only_metadata():
    template = xr.DataArray(np.zeros((2, 2, 2)), dims=["level", "lat", "lon"])
    values = np.zeros((2, 2))

    with pytest.raises(TypeError):
        _wrap_xarray_result(template, values, "J kg-1", "DCAPE")  # type: ignore[misc]
