"""
Tests for skyborn.gradients module.

This module tests the gradient calculation functionality for atmospheric
and oceanic data on spherical coordinates.
"""

import gc
import tracemalloc
import warnings

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_array_almost_equal, assert_array_equal

from skyborn.gradients import (
    EARTH_RADIUS,
    calculate_gradient,
    calculate_meridional_gradient,
    calculate_vertical_gradient,
    calculate_zonal_gradient,
)


class TestCalculateGradient:
    """Test the base gradient calculation function."""

    def test_calculate_gradient_1d(self):
        """Test gradient calculation for 1D array."""
        field = np.array([1, 4, 9, 16, 25])  # x^2 where x = [1,2,3,4,5]
        coordinates = np.array([1, 2, 3, 4, 5])

        gradient = calculate_gradient(field, coordinates, axis=0)

        # For x^2, gradient should be approximately 2*x
        # At x=1: gradient ≈ 2*1 = 2, at x=2: gradient ≈ 2*2 = 4, etc.
        # Using numerical differentiation:
        # Point 0: forward diff = (4-1)/(2-1) = 3
        # Point 1: central diff = (9-1)/(3-1) = 4
        # Point 2: central diff = (16-4)/(4-2) = 6
        # Point 3: central diff = (25-9)/(5-3) = 8
        # Point 4: backward diff = (25-16)/(5-4) = 9
        expected = np.array([3, 4, 6, 8, 9])  # Correct numerical approximation

        assert gradient.shape == field.shape
        assert np.allclose(gradient, expected, atol=1.0)

    def test_calculate_gradient_2d(self):
        """Test gradient calculation for 2D array."""
        # Create a simple 2D field with linear gradient in each row
        field = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]])
        coordinates = np.array([0, 1, 2])

        # Calculate gradient along axis 1 (columns)
        gradient = calculate_gradient(field, coordinates, axis=1)

        assert gradient.shape == field.shape
        assert np.all(np.isfinite(gradient))

        # For a linear field with slope 1 in first row, slope 2 in second row, slope 3 in third row
        # Each row should have constant gradient
        # Row 0: gradient should be approximately 1
        # Row 1: gradient should be approximately 2
        # Row 2: gradient should be approximately 3
        expected_gradients = [1.0, 2.0, 3.0]
        for i in range(3):
            # Check that gradient is approximately constant within each row
            row_gradient = gradient[i, :]
            expected = expected_gradients[i]
            assert np.allclose(
                row_gradient, expected, rtol=0.2
            ), f"Row {i}: got {row_gradient}, expected ~{expected}"

    def test_calculate_gradient_multidimensional(self):
        """Test gradient calculation for multidimensional arrays."""
        # Create a 4D field (time, level, lat, lon)
        time, level, lat, lon = 3, 5, 10, 15
        field = np.random.randn(time, level, lat, lon)
        coordinates = np.linspace(0, 360, lon)

        gradient = calculate_gradient(field, coordinates, axis=-1)

        assert gradient.shape == field.shape
        assert np.all(np.isfinite(gradient))

    def test_calculate_gradient_latitude_coordinates(self):
        """Test gradient calculation with latitude coordinates."""
        field = np.array([[1, 2, 3], [2, 4, 6]])
        latitudes = np.array([-30, 0, 30])  # Valid latitude range

        gradient = calculate_gradient(field, latitudes, axis=1)

        assert gradient.shape == field.shape
        assert np.all(np.isfinite(gradient))

    def test_calculate_gradient_validation(self):
        """Test input validation for gradient calculation."""
        field = np.random.randn(5, 10)
        coordinates = np.linspace(0, 100, 8)  # Wrong size

        with pytest.raises(ValueError, match="Coordinate array size"):
            calculate_gradient(field, coordinates, axis=1)

    def test_calculate_gradient_edge_cases(self):
        """Test edge cases for gradient calculation."""
        # Test with single point
        field = np.array([5.0])
        coordinates = np.array([0.0])

        gradient = calculate_gradient(field, coordinates, axis=0)
        assert gradient.shape == (1,)
        assert gradient[0] == 0.0  # Gradient of single point should be 0

        # Test with two points
        field = np.array([1.0, 3.0])
        coordinates = np.array([0.0, 2.0])

        gradient = calculate_gradient(field, coordinates, axis=0)
        assert gradient.shape == (2,)
        assert np.allclose(gradient, [1.0, 1.0])  # Should be 1.0 for both points


class TestMeridionalGradient:
    """Test meridional (latitudinal) gradient calculation."""

    def test_calculate_meridional_gradient_basic(self):
        """Test basic meridional gradient calculation."""
        # Create a field that varies linearly with latitude
        lats = np.linspace(-90, 90, 19)  # 10-degree intervals
        field = lats.reshape(1, -1, 1)  # Shape: (1, lat, 1)

        gradient = calculate_meridional_gradient(field, lats, lat_axis=1)

        assert gradient.shape == field.shape

        # For a linear field, gradient should be approximately constant
        # Convert degrees to radians and account for Earth radius
        expected_gradient = 1.0 / (np.pi / 180.0 * EARTH_RADIUS)
        assert np.allclose(gradient[0, 1:-1, 0], expected_gradient, rtol=0.1)

    def test_calculate_meridional_gradient_climate_data(self, sample_climate_data):
        """Test meridional gradient with realistic climate data."""
        temp = sample_climate_data["temperature"]

        # Take a single time slice
        temp_slice = temp.isel(time=0)

        gradient = calculate_meridional_gradient(
            temp_slice.values, temp_slice.lat.values, lat_axis=0
        )

        assert gradient.shape == temp_slice.shape
        assert np.all(np.isfinite(gradient))

        # Temperature peaks near the equator (~cos(lat)) and decreases toward both poles,
        # so dT/dy is negative in the Northern Hemisphere and positive in the Southern Hemisphere.
        nh_mask = (temp_slice.lat > 0) & (temp_slice.lat <= 60)
        sh_mask = (temp_slice.lat >= -60) & (temp_slice.lat < 0)
        assert np.mean(gradient[nh_mask, :]) < 0  # Decreasing northward in NH
        assert (
            np.mean(gradient[sh_mask, :]) > 0
        )  # Increasing northward toward equator in SH

    def test_calculate_meridional_gradient_different_axes(self):
        """Test meridional gradient calculation with different axis positions."""
        # Create 3D field (time, lat, lon)
        time, lat, lon = 5, 37, 72
        field = np.random.randn(time, lat, lon)
        latitudes = np.linspace(-90, 90, lat)

        # Test with lat_axis=1
        gradient1 = calculate_meridional_gradient(field, latitudes, lat_axis=1)
        assert gradient1.shape == field.shape

        # Test with different field shape (lat, lon, time)
        field_transposed = field.transpose(1, 2, 0)
        gradient2 = calculate_meridional_gradient(
            field_transposed, latitudes, lat_axis=0
        )
        assert gradient2.shape == field_transposed.shape

    def test_calculate_meridional_gradient_default_axis_2d_rectangular(self):
        """Default lat_axis=-2 should differentiate along latitude on 2D (lat, lon) grids."""
        lats = np.linspace(-60, 60, 13)
        lons = np.linspace(0, 340, 18)
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        field = 2.0 * lat_grid - 0.5 * lon_grid
        field_snapshot = field.copy()

        grad_default = calculate_meridional_gradient(field, lats)
        grad_explicit = calculate_meridional_gradient(field, lats, lat_axis=0)

        assert_array_equal(field, field_snapshot)
        assert grad_default.shape == field.shape
        assert_array_almost_equal(grad_default, grad_explicit)

        expected = 2.0 / (np.pi / 180.0 * EARTH_RADIUS)
        assert np.allclose(grad_default, expected, rtol=1e-12)

    def test_calculate_meridional_gradient_default_axis_3d_rectangular(self):
        """Default lat_axis=-2 should differentiate along latitude on 3D (time, lat, lon) grids."""
        n_time = 4
        lats = np.linspace(-45, 45, 10)
        lons = np.linspace(0, 330, 12)
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        time_scale = np.arange(1, n_time + 1, dtype=float)[:, None, None]
        field = time_scale * (3.0 * lat_grid[None, :, :] + 1.0 * lon_grid[None, :, :])

        grad_default = calculate_meridional_gradient(field, lats)
        grad_explicit = calculate_meridional_gradient(field, lats, lat_axis=1)

        assert grad_default.shape == field.shape
        assert_array_almost_equal(grad_default, grad_explicit)

        expected = time_scale * (3.0 / (np.pi / 180.0 * EARTH_RADIUS))
        assert np.allclose(grad_default, expected, rtol=1e-12)

    def test_calculate_meridional_gradient_default_axis_2d_square(self):
        """Default lat_axis=-2 must differentiate along latitude, not longitude, on square grids."""
        n = 11
        lats = np.linspace(-50, 50, n)
        lons = np.linspace(0, 100, n)
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        # Distinct slopes along lat (4.0) vs lon (-7.0)
        field = 4.0 * lat_grid - 7.0 * lon_grid

        grad_default = calculate_meridional_gradient(field, lats)
        grad_explicit_lat = calculate_meridional_gradient(field, lats, lat_axis=0)
        grad_wrong_lon = calculate_meridional_gradient(field, lats, lat_axis=-1)

        assert grad_default.shape == field.shape
        assert_array_almost_equal(grad_default, grad_explicit_lat)
        assert not np.allclose(grad_default, grad_wrong_lon)

        expected_lat = 4.0 / (np.pi / 180.0 * EARTH_RADIUS)
        assert np.allclose(grad_default, expected_lat, rtol=1e-12)

    def test_calculate_meridional_gradient_1d_array(self):
        """1D arrays without lat_axis should raise a helpful ValueError; lat_axis=0 should succeed."""
        lats = np.linspace(-60, 60, 13)
        profile = 1.5 * lats

        with pytest.raises(ValueError, match="lat_axis=0"):
            calculate_meridional_gradient(profile, lats)

        grad_1d = calculate_meridional_gradient(profile, lats, lat_axis=0)
        expected = 1.5 / (np.pi / 180.0 * EARTH_RADIUS)
        assert grad_1d.shape == profile.shape
        assert np.allclose(grad_1d, expected, rtol=1e-12)


class TestZonalGradient:
    """Test zonal (longitudinal) gradient calculation."""

    def test_calculate_zonal_gradient_basic(self):
        """Test basic zonal gradient calculation."""
        lats = np.array([0, 30, 60])  # Different latitudes
        lons = np.linspace(0, 360, 73)  # 5-degree intervals

        # Create a field that varies linearly with longitude at each latitude
        field = np.zeros((3, 73))
        for i, lat in enumerate(lats):
            field[i, :] = lons  # Linear variation with longitude

        gradient = calculate_zonal_gradient(field, lons, lats, lon_axis=1, lat_axis=0)

        assert gradient.shape == field.shape

        # Check that gradient varies with latitude (due to cosine factor)
        gradient_equator = np.mean(gradient[0, 10:-10])  # Equator
        gradient_mid = np.mean(gradient[1, 10:-10])  # 30°N
        gradient_high = np.mean(gradient[2, 10:-10])  # 60°N

        # Physical zonal distance per degree shrinks as cos(lat), so for a constant
        # df/d(lon) the zonal gradient df/dx = (df/d(lon)) / (R * cos(lat)) increases
        # with latitude away from the equator.
        assert gradient_equator < gradient_mid < gradient_high
        assert np.isclose(
            gradient_mid, gradient_equator / np.cos(np.radians(30)), rtol=1e-6
        )
        assert np.isclose(
            gradient_high, gradient_equator / np.cos(np.radians(60)), rtol=1e-6
        )

    def test_calculate_zonal_gradient_3d(self):
        """Test zonal gradient for 3D data."""
        time, lat, lon = 10, 19, 36
        field = np.random.randn(time, lat, lon)
        latitudes = np.linspace(-90, 90, lat)
        longitudes = np.linspace(0, 355, lon)

        gradient = calculate_zonal_gradient(
            field, longitudes, latitudes, lon_axis=-1, lat_axis=-2
        )

        assert gradient.shape == field.shape
        assert np.all(np.isnan(gradient[:, [0, -1], :]))
        assert np.all(np.isfinite(gradient[:, 1:-1, :]))

    def test_calculate_zonal_gradient_4d(self):
        """Test zonal gradient for 4D data."""
        time, level, lat, lon = 5, 10, 19, 36
        field = np.random.randn(time, level, lat, lon)
        latitudes = np.linspace(-90, 90, lat)
        longitudes = np.linspace(0, 355, lon)

        gradient = calculate_zonal_gradient(
            field, longitudes, latitudes, lon_axis=-1, lat_axis=-2
        )

        assert gradient.shape == field.shape
        assert np.all(np.isnan(gradient[:, :, [0, -1], :]))
        assert np.all(np.isfinite(gradient[:, :, 1:-1, :]))

    def test_calculate_zonal_gradient_climate_data(self, sample_climate_data):
        """Test zonal gradient with realistic climate data."""
        temp = sample_climate_data["temperature"]

        # Take a single time slice
        temp_slice = temp.isel(time=0)

        gradient = calculate_zonal_gradient(
            temp_slice.values,
            temp_slice.lon.values,
            temp_slice.lat.values,
            lon_axis=1,
            lat_axis=0,
        )

        assert gradient.shape == temp_slice.shape
        assert np.all(np.isnan(gradient[[0, -1], :]))
        assert np.all(np.isfinite(gradient[1:-1, :]))

    def test_zonal_gradient_global_seam_accuracy_and_nan_poles(self):
        """Global 1-degree grid should have second-order seam accuracy and NaN poles without warnings."""
        lats = np.linspace(-90.0, 90.0, 181)
        lons = np.arange(0.0, 360.0, 1.0)
        lat_rad = np.radians(lats)[:, None]
        lon_rad = np.radians(lons)[None, :]

        # f(lat, lon) = cos(lon) * cos(lat) => (1 / (R cos(lat))) df/dlon = -sin(lon) / R
        field = np.cos(lon_rad) * np.cos(lat_rad)
        expected = -np.sin(lon_rad) / EARTH_RADIUS

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            grad_auto = calculate_zonal_gradient(field, lons, lats)
            grad_true = calculate_zonal_gradient(field, lons, lats, cyclic=True)

        assert not caught
        assert_array_almost_equal(grad_auto[1:-1, :], grad_true[1:-1, :])

        # Poles must be NaN; all non-pole latitudes must be finite.
        assert np.all(np.isnan(grad_auto[[0, -1], :]))
        assert np.all(np.isfinite(grad_auto[1:-1, :]))

        # Equator seam error at indices 0 and -1 must match interior centered-difference error.
        eq_idx = 90
        seam_err = np.max(np.abs(grad_auto[eq_idx, [0, -1]] - expected[0, [0, -1]]))
        interior_err = np.max(np.abs(grad_auto[eq_idx, 1:-1] - expected[0, 1:-1]))
        assert seam_err <= interior_err * (1.0 + 1e-12)
        assert interior_err < 1e-11

        # Explicit cyclic=False falls back to one-sided differences with much larger seam error.
        grad_noncyclic = calculate_zonal_gradient(field, lons, lats, cyclic=False)
        assert np.all(np.isnan(grad_noncyclic[[0, -1], :]))
        assert_array_almost_equal(grad_noncyclic[1:-1, 1:-1], grad_auto[1:-1, 1:-1])
        noncyclic_seam_err = np.abs(grad_noncyclic[eq_idx, 0] - expected[0, 0])
        assert noncyclic_seam_err > 100.0 * interior_err

    @pytest.mark.parametrize(
        "lons",
        [
            np.linspace(0.0, 360.0, 73),
            np.linspace(-180.0, 180.0, 73),
        ],
    )
    def test_zonal_gradient_duplicate_endpoint_cyclic_grids(self, lons):
        """Duplicate-endpoint 0..360 and -180..180 grids should wrap via neighbors 1 and -2."""
        lats = np.array([-45.0, 0.0, 45.0])
        lon_rad = np.radians(lons)[None, :]
        lat_rad = np.radians(lats)[:, None]
        field = np.sin(2.0 * lon_rad) * np.cos(lat_rad)
        expected = 2.0 * np.cos(2.0 * lon_rad) / EARTH_RADIUS

        grad = calculate_zonal_gradient(field, lons, lats)
        assert np.all(np.isfinite(grad))
        assert_array_almost_equal(grad[:, 0], grad[:, -1])

        seam_err = np.max(np.abs(grad[:, [0, -1]] - expected[:, [0, -1]]))
        interior_err = np.max(np.abs(grad[:, 1:-1] - expected[:, 1:-1]))
        assert seam_err <= interior_err * (1.0 + 1e-12)

    def test_zonal_gradient_regional_grid_stays_noncyclic(self):
        """Regional longitude grids (< 360 deg) should default to non-cyclic boundaries."""
        lats = np.array([0.0, 30.0])
        lons = np.linspace(100.0, 140.0, 41)
        field = np.broadcast_to(lons[None, :], (2, lons.size)).copy()

        grad_auto = calculate_zonal_gradient(field, lons, lats)
        grad_false = calculate_zonal_gradient(field, lons, lats, cyclic=False)
        assert_array_almost_equal(grad_auto, grad_false)

        expected = 1.0 / (np.radians(1.0) * EARTH_RADIUS * np.cos(np.radians(lats))[:, None])
        assert np.allclose(grad_auto, expected, rtol=1e-12)

    def test_zonal_gradient_cyclic_edge_cases(self):
        """Verify <3 lon points, descending longitudes, and non-uniform cyclic grids."""
        lats = np.array([0.0, 45.0])

        # Fewer than 3 longitude points: falls back to non-cyclic difference
        lons_2 = np.array([0.0, 180.0])
        field_2 = np.array([[0.0, 180.0], [0.0, 180.0]])
        grad_2_auto = calculate_zonal_gradient(field_2, lons_2, lats)
        grad_2_true = calculate_zonal_gradient(field_2, lons_2, lats, cyclic=True)
        grad_2_false = calculate_zonal_gradient(field_2, lons_2, lats, cyclic=False)
        assert_array_almost_equal(grad_2_auto, grad_2_false)
        assert_array_almost_equal(grad_2_true, grad_2_false)

        # Descending longitudes: auto-detection keeps cyclic=False
        lons_desc = np.linspace(355.0, 0.0, 72)
        field_desc = np.sin(np.radians(lons_desc))[None, :] * np.cos(np.radians(lats))[:, None]
        grad_desc_auto = calculate_zonal_gradient(field_desc, lons_desc, lats)
        grad_desc_false = calculate_zonal_gradient(field_desc, lons_desc, lats, cyclic=False)
        assert_array_almost_equal(grad_desc_auto, grad_desc_false)

        # Non-uniform cyclic grid: explicit cyclic=True uses 3-point non-uniform formula across seam
        lons_nonunif = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 90.0, 180.0, 270.0, 355.0, 358.0])
        field_nonunif = np.cos(np.radians(lons_nonunif))[None, :] * np.cos(np.radians(lats))[:, None]
        grad_nu_auto = calculate_zonal_gradient(field_nonunif, lons_nonunif, lats)
        grad_nu_false = calculate_zonal_gradient(field_nonunif, lons_nonunif, lats, cyclic=False)
        assert_array_almost_equal(grad_nu_auto, grad_nu_false)

        grad_nu_cyclic = calculate_zonal_gradient(field_nonunif, lons_nonunif, lats, cyclic=True)
        expected_nu = -np.sin(np.radians(lons_nonunif))[None, :] / EARTH_RADIUS
        assert np.abs(grad_nu_cyclic[0, 0] - expected_nu[0, 0]) < np.abs(
            grad_nu_false[0, 0] - expected_nu[0, 0]
        )
        assert np.abs(grad_nu_cyclic[0, -1] - expected_nu[0, -1]) < np.abs(
            grad_nu_false[0, -1] - expected_nu[0, -1]
        )

    def test_zonal_gradient_xarray_parity_cyclic_and_nan_poles(self):
        """xarray.DataArray path should match NumPy for cyclic wrapping and NaN poles."""
        lats = np.linspace(-90.0, 90.0, 37)
        lons = np.linspace(0.0, 355.0, 72)
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        field_np = np.cos(np.radians(lon_grid)) * np.cos(np.radians(lat_grid))
        field_da = xr.DataArray(
            field_np,
            dims=["lat", "lon"],
            coords={"lat": lats, "lon": lons},
            attrs={"units": "K"},
            name="temp",
        )

        for cyclic_opt in (None, True, False):
            gz_np = calculate_zonal_gradient(field_np, lons, lats, cyclic=cyclic_opt)
            gz_xr = calculate_zonal_gradient(field_da, cyclic=cyclic_opt)
            assert isinstance(gz_xr, xr.DataArray)
            assert gz_xr.dims == field_da.dims
            assert gz_xr.attrs == field_da.attrs
            assert gz_xr.name == field_da.name
            assert np.all(np.isnan(gz_xr.values[[0, -1], :]))
            assert np.all(np.isfinite(gz_xr.values[1:-1, :]))
            np.testing.assert_allclose(gz_xr.values, gz_np, equal_nan=True)

    @pytest.mark.parametrize(
        "lons",
        [
            np.arange(0.0, 360.51, 0.5),
            np.array([0.0, 5.0, 90.0, 180.0, 270.0, 355.0, 360.2]),
        ],
    )
    def test_zonal_gradient_longitude_overshoot_guard(self, lons):
        """Longitudes overshooting 360 deg must stay non-cyclic and reject cyclic=True."""
        lats = np.array([0.0, 45.0])
        field = np.cos(np.radians(lons))[None, :] * np.cos(np.radians(lats))[:, None]

        gz_auto = calculate_zonal_gradient(field, lons, lats)
        gz_noncyclic = calculate_zonal_gradient(field, lons, lats, cyclic=False)
        assert np.all(np.isfinite(gz_auto))
        assert_array_almost_equal(gz_auto, gz_noncyclic)

        with pytest.raises(ValueError, match="cyclic boundary wrapping"):
            calculate_zonal_gradient(field, lons, lats, cyclic=True)


class TestVerticalGradient:
    """Test vertical (pressure level) gradient calculation."""

    def test_calculate_vertical_gradient_basic(self):
        """Test basic vertical gradient calculation."""
        # Standard atmospheric pressure levels (decreasing)
        pressure = np.array([1000, 850, 700, 500, 300, 200, 100]) * 100  # Convert to Pa

        # Create a temperature profile (decreasing with height)
        temp_profile = np.array([288, 280, 270, 255, 230, 220, 210])
        field = temp_profile.reshape(1, -1, 1, 1)  # (time, level, lat, lon)

        gradient = calculate_vertical_gradient(field, pressure, pressure_axis=1)

        assert gradient.shape == field.shape

        # Temperature should generally decrease with decreasing pressure (increasing height)
        # So gradient w.r.t. pressure should be positive
        assert np.mean(gradient[0, 1:-1, 0, 0]) > 0

    def test_calculate_vertical_gradient_multidimensional(self):
        """Test vertical gradient for multidimensional data."""
        time, level, lat, lon = 12, 17, 73, 144
        field = np.random.randn(time, level, lat, lon)
        pressure = np.linspace(100000, 10000, level)  # Decreasing pressure

        gradient = calculate_vertical_gradient(field, pressure, pressure_axis=1)

        assert gradient.shape == field.shape
        assert np.all(np.isfinite(gradient))

    def test_calculate_vertical_gradient_climate_data(self, sample_climate_data):
        """Test vertical gradient with realistic pressure levels."""
        temp = sample_climate_data["temperature"]

        # Add a pressure dimension
        pressure_levels = np.array([1000, 850, 700, 500, 300, 200]) * 100  # Pa
        temp_3d = np.tile(
            temp.values[:, np.newaxis, :, :], (1, len(pressure_levels), 1, 1)
        )

        # Add realistic vertical temperature variation
        for i, p in enumerate(pressure_levels):
            temp_3d[:, i, :, :] *= (p / 100000) ** 0.2  # Simple lapse rate

        gradient = calculate_vertical_gradient(
            temp_3d, pressure_levels, pressure_axis=1
        )

        assert gradient.shape == temp_3d.shape
        assert np.all(np.isfinite(gradient))


class TestGradientsIntegration:
    """Integration tests for gradients module."""

    def test_gradients_with_realistic_data(self, sample_climate_data, sample_2d_field):
        """Test all gradient functions with realistic data."""
        temp_2d = sample_2d_field

        # Test meridional gradient
        grad_lat = calculate_meridional_gradient(
            temp_2d.values, temp_2d.lat.values, lat_axis=0
        )

        # Test zonal gradient
        grad_lon = calculate_zonal_gradient(
            temp_2d.values,
            temp_2d.lon.values,
            temp_2d.lat.values,
            lon_axis=1,
            lat_axis=0,
        )

        assert grad_lat.shape == temp_2d.shape
        assert grad_lon.shape == temp_2d.shape
        assert np.all(np.isfinite(grad_lat))
        assert np.all(np.isnan(grad_lon[[0, -1], :]))
        assert np.all(np.isfinite(grad_lon[1:-1, :]))

        # Gradients should have reasonable magnitudes
        assert np.abs(np.mean(grad_lat)) < 1e-3  # K/m
        assert np.abs(np.nanmean(grad_lon)) < 1e-3  # K/m

    def test_gradients_error_handling(self):
        """Test comprehensive error handling."""
        field = np.random.randn(10, 20)
        coordinates = np.linspace(0, 100, 15)  # Wrong size

        # Test dimension mismatch
        with pytest.raises(ValueError):
            calculate_gradient(field, coordinates, axis=1)

        # Test invalid axis
        valid_coordinates = np.linspace(0, 100, 20)
        with pytest.raises(IndexError):
            calculate_gradient(field, valid_coordinates, axis=5)  # Invalid axis

    def test_gradients_consistency(self):
        """Test consistency between different gradient functions."""
        # Create simple field
        lats = np.linspace(-45, 45, 19)
        field = np.random.randn(19, 36)

        # Calculate meridional gradient using both functions
        grad1 = calculate_gradient(field, lats, axis=0, radius=EARTH_RADIUS)
        grad2 = calculate_meridional_gradient(field, lats, lat_axis=0)

        # Should be approximately equal
        assert np.allclose(grad1, grad2, rtol=1e-10)

    def test_gradients_units_consistency(self):
        """Test that gradient units are physically reasonable."""
        # Temperature field in Kelvin
        temp = 273.15 + 20 * np.random.randn(37, 72)
        lats = np.linspace(-90, 90, 37)

        gradient = calculate_meridional_gradient(temp, lats, lat_axis=0)

        # Gradient units should be K/m
        # Typical atmospheric temperature gradients are O(10^-5) to O(10^-3) K/m
        typical_magnitude = np.percentile(np.abs(gradient), 75)
        assert 1e-6 < typical_magnitude < 1e-2  # Reasonable range


# Performance tests (marked as slow)
@pytest.mark.slow
class TestGradientsPerformance:
    """Performance tests for gradients module."""

    def test_gradient_calculation_large_data(self):
        """Test gradient calculation with large datasets."""
        # Large 4D dataset
        time, level, lat, lon = 100, 50, 180, 360
        field = np.random.randn(time, level, lat, lon)
        coordinates = np.linspace(0, 357.5, lon)

        # Should complete without memory issues
        gradient = calculate_gradient(field, coordinates, axis=-1)

        assert gradient.shape == field.shape
        assert np.all(np.isfinite(gradient))

    def test_zonal_gradient_large_data(self):
        """Test zonal gradient calculation with large datasets."""
        time, level, lat, lon = 50, 30, 90, 180
        field = np.random.randn(time, level, lat, lon)
        latitudes = np.linspace(-90, 90, lat)
        longitudes = np.linspace(0, 357, lon)

        gradient = calculate_zonal_gradient(
            field, longitudes, latitudes, lon_axis=-1, lat_axis=-2
        )

        assert gradient.shape == field.shape
        assert np.all(np.isnan(gradient[:, :, [0, -1], :]))
        assert np.all(np.isfinite(gradient[:, :, 1:-1, :]))


class TestGradientsEdgeCases:
    """Test edge cases and special conditions."""

    def test_gradient_uniform_field(self):
        """Test gradient of uniform field (should be zero)."""
        field = np.ones((10, 15))
        coordinates = np.linspace(0, 100, 15)

        gradient = calculate_gradient(field, coordinates, axis=1)

        # Gradient of uniform field should be approximately zero
        assert np.allclose(gradient, 0, atol=1e-15)

    def test_gradient_linear_field(self):
        """Test gradient of linear field (should be constant)."""
        coordinates = np.linspace(0, 100, 21)
        field = coordinates.reshape(1, -1)  # Linear field

        gradient = calculate_gradient(field, coordinates, axis=1)

        # Gradient should be approximately constant (and equal to 1)
        expected_gradient = 1.0
        assert np.allclose(gradient[0, 1:-1], expected_gradient, rtol=0.01)

    def test_gradient_with_cyclic_coordinates(self):
        """Test gradient calculation with longitude coordinates (cyclic)."""
        # Longitude coordinates from 0 to 355 degrees
        lons = np.linspace(0, 355, 72)
        lats = np.array([0])  # Equator only

        # Create a field that should have continuous gradient across 0/360 boundary
        field = np.sin(np.radians(lons * 2)).reshape(1, -1)

        gradient = calculate_zonal_gradient(field, lons, lats, lon_axis=1, lat_axis=0)

        assert gradient.shape == field.shape
        assert np.all(np.isfinite(gradient))

        # Analytical zonal gradient at the equator: (1 / R) d/dlon sin(2*lon) = 2*cos(2*lon) / R
        expected = (2.0 * np.cos(np.radians(lons * 2)) / EARTH_RADIUS).reshape(1, -1)
        seam_err = np.max(np.abs(gradient[0, [0, -1]] - expected[0, [0, -1]]))
        interior_err = np.max(np.abs(gradient[0, 1:-1] - expected[0, 1:-1]))
        assert seam_err <= interior_err * (1.0 + 1e-12)
        assert np.allclose(gradient, expected, rtol=1e-2)


def _reference_gradient(
    field: np.ndarray,
    coordinates: np.ndarray,
    axis: int = -1,
    radius: float | None = None,
) -> np.ndarray:
    """Reference finite-difference formula matching the baseline definition."""
    arr = np.asarray(field)
    coords = np.asarray(coordinates, dtype=float)
    axis = axis % arr.ndim
    distances = coords * (np.pi / 180.0 * radius) if radius is not None else coords
    out = np.zeros_like(arr, dtype=float)
    n = arr.shape[axis]
    if n < 2:
        return out

    ndim = arr.ndim
    sl_0 = [slice(None)] * ndim
    sl_0[axis] = 0
    sl_1 = [slice(None)] * ndim
    sl_1[axis] = 1
    out[tuple(sl_0)] = (arr[tuple(sl_1)] - arr[tuple(sl_0)]) / (
        distances[1] - distances[0]
    )

    sl_m1 = [slice(None)] * ndim
    sl_m1[axis] = -1
    sl_m2 = [slice(None)] * ndim
    sl_m2[axis] = -2
    out[tuple(sl_m1)] = (arr[tuple(sl_m1)] - arr[tuple(sl_m2)]) / (
        distances[-1] - distances[-2]
    )

    if n > 2:
        sl_prev = [slice(None)] * ndim
        sl_prev[axis] = slice(0, n - 2)
        sl_curr = [slice(None)] * ndim
        sl_curr[axis] = slice(1, n - 1)
        sl_next = [slice(None)] * ndim
        sl_next[axis] = slice(2, n)
        dx = np.diff(distances)
        if np.allclose(dx, dx[0]):
            inv_2h = 1.0 / (2.0 * dx[0])
            out[tuple(sl_curr)] = (arr[tuple(sl_next)] - arr[tuple(sl_prev)]) * inv_2h
        else:
            bshape = [1] * ndim
            bshape[axis] = n - 2
            h1 = dx[:-1].reshape(bshape)
            h2 = dx[1:].reshape(bshape)
            h_sum = h1 + h2
            out[tuple(sl_curr)] = (
                (-h2 / (h1 * h_sum)) * arr[tuple(sl_prev)]
                + ((h2 - h1) / (h1 * h2)) * arr[tuple(sl_curr)]
                + (h1 / (h2 * h_sum)) * arr[tuple(sl_next)]
            )

    return out


class TestGradientsInplaceAndMemory:
    """Regression tests for in-place gradient accuracy, immutability, and peak memory."""

    @pytest.mark.parametrize(
        "shape",
        [(1,), (2,), (11,), (5, 7), (3, 6, 8), (2, 5, 7, 9)],
    )
    def test_reference_equivalence_1d_to_4d_uniform_and_nonuniform(self, shape):
        """In-place implementation matches reference within 1e-15 across 1D-4D grids."""
        rng = np.random.default_rng(2026)
        field = rng.standard_normal(shape)

        for axis in range(len(shape)):
            n = shape[axis]
            u_coords = np.linspace(-5.0, 5.0, n)
            grad_u = calculate_gradient(field, u_coords, axis=axis)
            ref_u = _reference_gradient(field, u_coords, axis=axis)
            assert grad_u.shape == shape
            assert grad_u.dtype == np.float64
            assert np.max(np.abs(grad_u - ref_u)) <= 1e-15

            if n > 2:
                nu_coords = np.cumsum(rng.uniform(0.3, 2.7, size=n))
                grad_nu = calculate_gradient(field, nu_coords, axis=axis)
                ref_nu = _reference_gradient(field, nu_coords, axis=axis)
                assert grad_nu.shape == shape
                assert grad_nu.dtype == np.float64
                assert np.max(np.abs(grad_nu - ref_nu)) <= 1e-15

    def test_dtypes_and_non_contiguous_views(self):
        """Integer, float32, and transposed non-contiguous inputs produce accurate float64 outputs."""
        rng = np.random.default_rng(7)
        coords_u = np.linspace(0.0, 12.0, 7)
        coords_nu = np.array([0.0, 0.5, 1.8, 3.1, 6.0, 9.5, 14.0])

        int_field = rng.integers(-10, 10, size=(4, 7), dtype=np.int64)
        f32_field = rng.standard_normal((4, 7)).astype(np.float32)
        transposed = rng.standard_normal((7, 4)).T  # shape (4, 7), non-C-contiguous

        for arr in (int_field, f32_field, transposed):
            for coords in (coords_u, coords_nu):
                grad = calculate_gradient(arr, coords, axis=1)
                ref = _reference_gradient(arr, coords, axis=1)
                assert grad.shape == arr.shape
                assert grad.dtype == np.float64
                assert np.max(np.abs(grad - ref)) <= 1e-15

    def test_input_immutability_and_pole_guard_numpy_and_xarray(self):
        """All gradient APIs leave caller inputs untouched and preserve pole protection."""
        rng = np.random.default_rng(99)
        plev = np.array([100000.0, 85000.0, 50000.0, 20000.0])
        lat = np.array([-90.0, -45.0, 0.0, 45.0, 90.0])
        lon = np.linspace(0.0, 300.0, 6)
        field_np = rng.standard_normal((2, len(plev), len(lat), len(lon)))
        snapshot = field_np.copy()

        field_da = xr.DataArray(
            field_np.copy(),
            dims=["time", "plev", "lat", "lon"],
            coords={"time": [0, 1], "plev": plev, "lat": lat, "lon": lon},
            attrs={"units": "K"},
            name="temp",
        )

        calculate_gradient(field_np, plev, axis=1)
        calculate_meridional_gradient(field_np, lat, lat_axis=2)
        calculate_vertical_gradient(field_np, plev, pressure_axis=1)
        gz_np = calculate_zonal_gradient(field_np, lon, lat, lon_axis=3, lat_axis=2)
        assert_array_equal(field_np, snapshot)
        # Poles (|cos(±90°)| <= 1e-12) must be masked with NaN
        assert np.all(np.isnan(gz_np[:, :, 0, :]))
        assert np.all(np.isnan(gz_np[:, :, -1, :]))

        calculate_gradient(field_da, axis="plev")
        calculate_meridional_gradient(field_da)
        calculate_vertical_gradient(field_da)
        gz_da = calculate_zonal_gradient(field_da)
        assert_array_equal(field_da.values, snapshot)
        assert isinstance(gz_da, xr.DataArray)
        assert gz_da.dims == field_da.dims
        assert gz_da.attrs == field_da.attrs
        assert gz_da.name == field_da.name
        np.testing.assert_allclose(
            gz_da.values, gz_np, rtol=0.0, atol=1e-15, equal_nan=True
        )

    def test_bounded_peak_memory_4d_gradients(self):
        """Peak memory stays below 1.25x output size on 4D vertical, meridional, and zonal gradients."""
        rng = np.random.default_rng(1234)
        shape = (8, 20, 64, 128)  # 10 MiB float64
        field = rng.standard_normal(shape)
        output_bytes = field.nbytes
        max_allowed = 1.25 * output_bytes

        pressure = np.geomspace(100000.0, 1000.0, shape[1])
        lat_gauss = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(shape[2])[0]))
        lat_reg = np.linspace(-90.0, 90.0, shape[2])
        lon = np.linspace(0.0, 357.1875, shape[3])

        field_da = xr.DataArray(
            field,
            dims=["time", "plev", "lat", "lon"],
            coords={
                "time": np.arange(shape[0]),
                "plev": pressure,
                "lat": lat_reg,
                "lon": lon,
            },
        )

        cases = [
            (
                "vertical",
                lambda: calculate_vertical_gradient(field, pressure, pressure_axis=1),
            ),
            (
                "meridional",
                lambda: calculate_meridional_gradient(field, lat_gauss, lat_axis=2),
            ),
            (
                "zonal_numpy",
                lambda: calculate_zonal_gradient(
                    field, lon, lat_reg, lon_axis=3, lat_axis=2
                ),
            ),
            (
                "zonal_xarray",
                lambda: calculate_zonal_gradient(field_da),
            ),
        ]

        for label, fn in cases:
            gc.collect()
            tracemalloc.start()
            try:
                res = fn()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert res.shape == shape
            del res
            assert peak < max_allowed, (
                f"{label} peak memory {peak / (1024**2):.2f} MiB "
                f"({peak / output_bytes:.2f}x) exceeded 1.25x output size"
            )


if __name__ == "__main__":
    # Quick test runner
    pytest.main([__file__, "-v"])
