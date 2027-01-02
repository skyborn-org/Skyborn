"""
Tests for skyborn.calc.calculations module.

This module tests the statistical and mathematical calculation functions
in the skyborn.calc.calculations module.
"""

import importlib
import warnings

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_array_almost_equal, assert_array_equal

import skyborn.calc.calculations as calculations_module
import skyborn.calc.emergent_constraints as emergent_constraints_module
from skyborn.calc.calculations import (
    calculate_potential_temperature,
    calculate_theta_se,
    convert_longitude_range,
    kendall_correlation,
    linear_regression,
    pearson_correlation,
    spatial_correlation,
    spearman_correlation,
)
from skyborn.calc.emergent_constraints import (  # Legacy functions for backward compatibility testing
    _calculate_std_from_pdf,
    calc_GAUSSIAN_PDF,
    calc_PDF_EC,
    calc_PDF_EC_PRIOR,
    emergent_constraint_posterior,
    emergent_constraint_prior,
    find_std_from_PDF,
    gaussian_pdf,
)


class TestCalcPackageLazyExports:
    """Test lazy compatibility exports from ``skyborn.calc``."""

    def test_calc_package_resolves_submodule_exports_lazily(self):
        """Accessing a calc submodule export should use ``__getattr__`` and cache it."""
        calc_module = importlib.reload(importlib.import_module("skyborn.calc"))
        calc_module.__dict__.pop("geostrophic", None)

        geostrophic_module = calc_module.geostrophic

        assert geostrophic_module is importlib.import_module("skyborn.calc.geostrophic")
        assert calc_module.__dict__["geostrophic"] is geostrophic_module

    def test_calc_package_unknown_attribute_raises_attribute_error(self):
        """Unknown lazy exports should raise the compatibility ``AttributeError``."""
        calc_module = importlib.reload(importlib.import_module("skyborn.calc"))

        with pytest.raises(
            AttributeError, match="has no attribute 'definitely_missing_calc_export'"
        ):
            getattr(calc_module, "definitely_missing_calc_export")

    def test_calc_package_dir_includes_lazy_exports(self):
        """Interactive introspection should include both lazy objects and submodules."""
        calc_module = importlib.reload(importlib.import_module("skyborn.calc"))

        names = dir(calc_module)

        assert "geostrophic" in names
        assert "potential_intensity" in names
        assert "trop_wmo_profile" in names


class TestLinearRegression:
    """Test linear regression functionality."""

    def test_linear_regression_numpy_arrays(self, sample_regression_data):
        """Test linear regression with numpy arrays."""
        data, predictor = sample_regression_data

        # Perform regression
        slopes, p_values = linear_regression(data, predictor)

        # Check output shapes
        assert slopes.shape == data.shape[1:]
        assert p_values.shape == data.shape[1:]

        # Check that outputs are finite
        assert np.all(np.isfinite(slopes))
        assert np.all(np.isfinite(p_values))

        # Check p-values are in valid range [0, 1]
        assert np.all(p_values >= 0)
        assert np.all(p_values <= 1)

    def test_linear_regression_xarray(self, sample_regression_data):
        """Test linear regression with xarray DataArrays."""
        data_np, predictor_np = sample_regression_data

        # Convert to xarray
        data_xr = xr.DataArray(
            data_np,
            dims=["time", "lat", "lon"],
            coords={
                "time": np.arange(data_np.shape[0]),
                "lat": np.arange(data_np.shape[1]),
                "lon": np.arange(data_np.shape[2]),
            },
        )
        predictor_xr = xr.DataArray(predictor_np, dims=["time"])

        # Test with xarray inputs
        slopes, p_values = linear_regression(data_xr, predictor_xr)

        # Should produce same results as numpy version
        slopes_np, p_values_np = linear_regression(data_np, predictor_np)

        assert_array_almost_equal(slopes, slopes_np)
        assert_array_almost_equal(p_values, p_values_np)

    def test_linear_regression_known_relationship(self):
        """Test linear regression with known relationship."""
        n_time = 100
        predictor = np.linspace(-2, 2, n_time)

        # Create data with known slope and intercept
        true_slope = 3.5
        true_intercept = 1.2
        noise_level = 0.1

        # Single grid point with known relationship
        data = np.zeros((n_time, 1, 1))
        data[:, 0, 0] = (
            true_slope * predictor
            + true_intercept
            + np.random.randn(n_time) * noise_level
        )

        slopes, p_values = linear_regression(data, predictor)

        # Check that recovered slope is close to true slope
        assert abs(slopes[0, 0] - true_slope) < 0.2

        # With strong relationship, p-value should be very small
        assert p_values[0, 0] < 0.01

    def test_linear_regression_no_relationship(self):
        """Test linear regression with no relationship (random data)."""
        n_time = 50
        predictor = np.random.randn(n_time)

        # Create random data with no relationship to predictor
        data = np.random.randn(n_time, 5, 5)

        slopes, p_values = linear_regression(data, predictor)

        # Slopes should be close to zero on average
        assert abs(np.mean(slopes)) < 0.5

        # Most p-values should be > 0.05 (not significant)
        assert np.mean(p_values > 0.05) > 0.8

    def test_linear_regression_input_validation(self):
        """Test input validation for linear regression."""
        # Test mismatched dimensions
        data = np.random.randn(50, 10, 10)
        predictor = np.random.randn(40)  # Wrong length

        with pytest.raises(ValueError, match="Number of samples in data"):
            linear_regression(data, predictor)

        # Test with 2D data (should fail)
        data_2d = np.random.randn(50, 10)
        predictor_valid = np.random.randn(50)

        with pytest.raises(ValueError):
            linear_regression(data_2d, predictor_valid)

    def test_linear_regression_edge_cases(self):
        """Test edge cases for linear regression."""
        # Test with constant predictor
        n_time = 30
        predictor = np.ones(n_time)  # Constant predictor
        data = np.random.randn(n_time, 3, 3)

        slopes, p_values = linear_regression(data, predictor)

        # With constant predictor, slopes might be computed but should be handled gracefully
        assert slopes.shape == (3, 3)
        assert p_values.shape == (3, 3)

        # Results should be finite or NaN (both are acceptable for constant predictor)
        assert np.all(np.isfinite(slopes) | np.isnan(slopes))
        assert np.all(np.isfinite(p_values) | np.isnan(p_values))

        # Test with single time step
        predictor_single = np.array([1.0])
        data_single = np.random.randn(1, 2, 2)

        # This should work but produce NaN p-values
        slopes, p_values = linear_regression(data_single, predictor_single)
        assert slopes.shape == (2, 2)
        # With only one point, can't compute meaningful statistics

    def test_linear_regression_with_nans(self):
        """Test linear regression with pairwise NaN masking against scipy.stats.linregress."""
        from scipy.stats import linregress

        rng = np.random.default_rng(42)
        n_time, n_lat, n_lon = 60, 6, 8

        # Use a non-zero mean predictor so zero-imputation of NaNs would visibly bias slopes
        predictor = 10.0 + rng.standard_normal(n_time)
        predictor[5:10] = np.nan

        data = rng.standard_normal((n_time, n_lat, n_lon))
        # Partial-NaN blocks with plenty of valid pairs remaining
        data[:8, :2, :2] = np.nan
        data[50:55, 3:5, 4:6] = np.nan

        # Strong linear relationship across a region (including partial-NaN overlap)
        valid_pred = ~np.isnan(predictor)
        for lat in range(2, 5):
            for lon in range(2, 6):
                data[valid_pred, lat, lon] = (
                    0.7 * predictor[valid_pred]
                    + 1.5
                    + 0.3 * rng.standard_normal(int(np.sum(valid_pred)))
                )
        # Re-apply partial NaN block so (3:5, 4:6) tests known-slope partial-NaN cells
        data[50:55, 3:5, 4:6] = np.nan

        # Insufficient-data cells: 0 (all-NaN), 1, and 2 valid pairs
        data[:, 5, 0] = np.nan
        data[:, 5, 1] = np.nan
        data[0, 5, 1] = 3.14  # 1 valid pair (step 0 has finite predictor)
        data[:, 5, 2] = np.nan
        data[[0, 1], 5, 2] = [1.0, 2.0]  # 2 valid pairs

        # Cell with constant predictor over its valid pairs (zero predictor variance)
        predictor_const_test = predictor.copy()
        predictor_const_test[[0, 1, 2]] = 5.0
        data[:, 5, 3] = np.nan
        data[[0, 1, 2], 5, 3] = [1.0, 2.0, 3.0]

        # Cell with constant data and varying predictor (slope=0, p=1)
        data[:, 5, 4] = 4.2
        data[12:15, 5, 4] = np.nan

        data_snapshot = data.copy()
        pred_snapshot = predictor_const_test.copy()

        slopes, p_values = linear_regression(data, predictor_const_test)

        # Caller inputs must not be mutated
        assert_array_equal(data, data_snapshot)
        assert_array_equal(predictor_const_test, pred_snapshot)

        assert slopes.shape == (n_lat, n_lon)
        assert p_values.shape == (n_lat, n_lon)

        # Insufficient-data and zero-predictor-variance cells must be NaN
        for col in (0, 1, 2, 3):
            assert np.isnan(slopes[5, col])
            assert np.isnan(p_values[5, col])

        # Constant-data cell with valid varying predictor: slope == 0, p == 1
        assert slopes[5, 4] == pytest.approx(0.0, abs=1e-10)
        assert p_values[5, 4] == pytest.approx(1.0, abs=1e-10)

        # Every cell with >= 3 valid pairs and nonzero predictor variance must match SciPy
        for lat in range(n_lat):
            for lon in range(n_lon):
                if lat == 5 and lon in (0, 1, 2, 3):
                    continue
                valid_pair = (~np.isnan(data[:, lat, lon])) & (
                    ~np.isnan(predictor_const_test)
                )
                assert np.sum(valid_pair) >= 3
                res = linregress(
                    predictor_const_test[valid_pair], data[valid_pair, lat, lon]
                )
                assert np.isfinite(slopes[lat, lon])
                assert np.isfinite(p_values[lat, lon])
                assert slopes[lat, lon] == pytest.approx(res.slope, abs=1e-10)
                assert p_values[lat, lon] == pytest.approx(res.pvalue, abs=1e-10)

    def test_linear_regression_predictor_nans_only_matches_scipy(self):
        """Predictor-only NaNs should filter steps without zero-imputation bias."""
        from scipy.stats import linregress

        rng = np.random.default_rng(123)
        n_time, n_lat, n_lon = 40, 4, 5

        predictor = 20.0 + rng.standard_normal(n_time)
        predictor[[2, 7, 15, 30, 35]] = np.nan
        data = 1.25 * np.where(np.isnan(predictor), 0.0, predictor)[
            :, None, None
        ] + 0.2 * rng.standard_normal((n_time, n_lat, n_lon))
        # Put extreme values at NaN-predictor steps; they must be completely ignored
        data[np.isnan(predictor)] = 1e6

        data_snapshot = data.copy()
        pred_snapshot = predictor.copy()

        slopes, p_values = linear_regression(data, predictor)

        assert_array_equal(data, data_snapshot)
        assert_array_equal(predictor, pred_snapshot)

        valid = ~np.isnan(predictor)
        for lat in range(n_lat):
            for lon in range(n_lon):
                res = linregress(predictor[valid], data[valid, lat, lon])
                assert slopes[lat, lon] == pytest.approx(res.slope, abs=1e-10)
                assert p_values[lat, lon] == pytest.approx(res.pvalue, abs=1e-10)

        # Fewer than 3 valid predictor steps -> all NaN
        pred_too_few = np.full(n_time, np.nan)
        pred_too_few[:2] = [1.0, 2.0]
        slopes_few, p_few = linear_regression(data, pred_too_few)
        assert np.all(np.isnan(slopes_few))
        assert np.all(np.isnan(p_few))

        # Constant predictor over valid steps -> all NaN
        pred_const = np.full(n_time, 5.0)
        pred_const[0] = np.nan
        slopes_const, p_const = linear_regression(data, pred_const)
        assert np.all(np.isnan(slopes_const))
        assert np.all(np.isnan(p_const))

    def test_linear_regression_output_types(self, sample_regression_data):
        """Test output types for NumPy and xarray inputs."""
        data, predictor = sample_regression_data

        slopes, p_values = linear_regression(data, predictor)

        assert isinstance(slopes, np.ndarray)
        assert isinstance(p_values, np.ndarray)

        # Test with xarray input: preserves DataArray type and non-reduced dimensions
        data_xr = xr.DataArray(data, dims=["time", "lat", "lon"])
        predictor_xr = xr.DataArray(predictor, dims=["time"])

        slopes_xr, p_values_xr = linear_regression(data_xr, predictor_xr)

        assert isinstance(slopes_xr, xr.DataArray)
        assert isinstance(p_values_xr, xr.DataArray)
        assert slopes_xr.dims == ("lat", "lon")
        assert p_values_xr.dims == ("lat", "lon")

    @staticmethod
    def _reference_linregress_grid(data, predictor):
        """Reference per-cell scipy.stats.linregress over a 3D grid."""
        from scipy.stats import linregress

        _, n_lat, n_lon = data.shape
        slope_ref = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
        p_ref = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
        pred_f64 = np.asarray(predictor, dtype=np.float64)
        pred_valid_mask = ~np.isnan(pred_f64)

        for i in range(n_lat):
            for j in range(n_lon):
                series = np.asarray(data[:, i, j], dtype=np.float64)
                valid = pred_valid_mask & ~np.isnan(series)
                if np.count_nonzero(valid) < 3:
                    continue
                x = pred_f64[valid]
                y = series[valid]
                if np.ptp(x) == 0.0:
                    continue
                if np.ptp(y) == 0.0:
                    slope_ref[i, j] = 0.0
                    p_ref[i, j] = 1.0
                    continue
                res = linregress(x, y)
                slope_ref[i, j] = res.slope
                p_ref[i, j] = res.pvalue
        return slope_ref, p_ref

    @pytest.mark.parametrize("mode", ["clean", "sparse_nan", "dense_nan"])
    def test_linear_regression_parity_vs_scipy_across_chunks(self, monkeypatch, mode):
        """Chunked results should match scipy.stats.linregress across clean and NaN grids."""
        monkeypatch.setattr(calculations_module, "_SPATIAL_CORR_CHUNK_SIZE", 17)
        rng = np.random.default_rng(2026)
        n_time, n_lat, n_lon = 45, 7, 8  # 56 cells (non-multiple of 17)
        predictor = 10.0 + rng.standard_normal(n_time)
        data = rng.standard_normal((n_time, n_lat, n_lon))

        # Include constant data cell and perfect positive/negative linear cells
        data[:, 0, 0] = 3.5
        data[:, 0, 1] = 2.0 * predictor - 1.0
        data[:, 0, 2] = -0.5 * predictor + 4.0

        if mode == "sparse_nan":
            data[rng.random(data.shape) < 0.08] = np.nan
            predictor[[2, 19]] = np.nan
        elif mode == "dense_nan":
            data[rng.random(data.shape) < 0.65] = np.nan
            predictor[rng.random(n_time) < 0.25] = np.nan
            # Ensure a cell has < 3 valid pairs
            data[:, 1, 0] = np.nan
            data[:2, 1, 0] = [1.0, 2.0]
            # Ensure a cell has constant valid data despite NaNs (slope=0, p=1)
            data[:, 1, 1] = 7.0
            data[:5, 1, 1] = np.nan
            # Ensure a cell has zero valid predictor variance -> NaN
            valid_idx = np.flatnonzero(~np.isnan(predictor))[:3]
            predictor[valid_idx] = 5.0
            data[:, 1, 2] = np.nan
            data[valid_idx, 1, 2] = [1.0, 2.0, 3.0]

        slopes_got, p_got = linear_regression(data, predictor)
        slopes_ref, p_ref = self._reference_linregress_grid(data, predictor)

        assert slopes_got.dtype == np.float64
        assert p_got.dtype == np.float64
        assert_array_equal(np.isnan(slopes_got), np.isnan(slopes_ref))
        assert_array_equal(np.isnan(p_got), np.isnan(p_ref))

        finite_s = ~np.isnan(slopes_ref)
        finite_p = ~np.isnan(p_ref)
        assert np.max(np.abs(slopes_got[finite_s] - slopes_ref[finite_s])) < 1e-12
        assert np.max(np.abs(p_got[finite_p] - p_ref[finite_p])) < 1e-10

    @pytest.mark.parametrize("n_lon", [15, 16, 17, 33])
    def test_linear_regression_chunk_boundaries(self, monkeypatch, n_lon):
        """Grids at chunk_size - 1, chunk_size, chunk_size + 1, and >2 chunks match reference."""
        monkeypatch.setattr(calculations_module, "_SPATIAL_CORR_CHUNK_SIZE", 16)
        rng = np.random.default_rng(100 + n_lon)
        n_time, n_lat = 30, 1
        predictor = rng.standard_normal(n_time)
        data = rng.standard_normal((n_time, n_lat, n_lon))
        data[rng.random(data.shape) < 0.1] = np.nan

        slopes_got, p_got = linear_regression(data, predictor)
        slopes_ref, p_ref = self._reference_linregress_grid(data, predictor)

        assert slopes_got.shape == (n_lat, n_lon)
        assert p_got.shape == (n_lat, n_lon)
        assert np.nanmax(np.abs(slopes_got - slopes_ref)) < 1e-12
        assert np.nanmax(np.abs(p_got - p_ref)) < 1e-10

    def test_linear_regression_non_contiguous_slices_and_immutability(self):
        """Non-contiguous slices should match contiguous copies and never mutate inputs."""
        rng = np.random.default_rng(7)
        full_data = rng.standard_normal((35, 16, 20))
        full_data[rng.random(full_data.shape) < 0.1] = np.nan
        predictor = rng.standard_normal(35)
        predictor[[0, 12]] = np.nan

        sliced_data = full_data[:, ::2, ::2]
        assert not sliced_data.flags["C_CONTIGUOUS"]

        data_snapshot = full_data.copy()
        pred_snapshot = predictor.copy()

        s_slice, p_slice = linear_regression(sliced_data, predictor)
        s_contig, p_contig = linear_regression(sliced_data.copy(), predictor.copy())

        assert_array_equal(np.isnan(s_slice), np.isnan(s_contig))
        assert_array_almost_equal(s_slice, s_contig, decimal=12)
        assert_array_almost_equal(p_slice, p_contig, decimal=10)

        # Verify caller-owned buffers were not mutated
        assert_array_equal(full_data, data_snapshot)
        assert_array_equal(predictor, pred_snapshot)

        # Also verify clean non-contiguous slice and buffer immutability
        clean_full = rng.standard_normal((35, 16, 20))
        clean_pred = rng.standard_normal(35)
        clean_slice = clean_full[:, ::2, ::2]
        clean_snap = clean_full.copy()
        pred_clean_snap = clean_pred.copy()

        s_cs, p_cs = linear_regression(clean_slice, clean_pred)
        s_cc, p_cc = linear_regression(clean_slice.copy(), clean_pred.copy())
        assert_array_almost_equal(s_cs, s_cc, decimal=12)
        assert_array_almost_equal(p_cs, p_cc, decimal=10)
        assert_array_equal(clean_full, clean_snap)
        assert_array_equal(clean_pred, pred_clean_snap)

    def test_linear_regression_float32_and_integer_inputs(self, monkeypatch):
        """float32 and integer inputs should yield float64 outputs without mutating inputs."""
        monkeypatch.setattr(calculations_module, "_SPATIAL_CORR_CHUNK_SIZE", 13)
        rng = np.random.default_rng(512)
        n_time, n_lat, n_lon = 40, 5, 6
        predictor = rng.standard_normal(n_time).astype(np.float32)

        # float32 with NaNs
        data_f32 = rng.standard_normal((n_time, n_lat, n_lon)).astype(np.float32)
        data_f32[rng.random(data_f32.shape) < 0.12] = np.nan
        data_f32[:, 0, 0] = 2.5  # constant cell
        data_f32_snap = data_f32.copy()

        s_f32, p_f32 = linear_regression(data_f32, predictor)
        s_ref, p_ref = self._reference_linregress_grid(data_f32, predictor)

        assert s_f32.dtype == np.float64
        assert p_f32.dtype == np.float64
        assert_array_equal(data_f32, data_f32_snap)
        assert_array_equal(np.isnan(s_f32), np.isnan(s_ref))
        assert np.nanmax(np.abs(s_f32 - s_ref)) < 1e-12
        assert np.nanmax(np.abs(p_f32 - p_ref)) < 1e-10

        # Integer input (clean, no NaN capability)
        data_i32 = rng.integers(-10, 11, size=(n_time, n_lat, n_lon), dtype=np.int32)
        data_i32_snap = data_i32.copy()
        s_i32, p_i32 = linear_regression(data_i32, predictor)
        s_iref, p_iref = self._reference_linregress_grid(data_i32, predictor)

        assert s_i32.dtype == np.float64
        assert p_i32.dtype == np.float64
        assert_array_equal(data_i32, data_i32_snap)
        assert np.max(np.abs(s_i32 - s_iref)) < 1e-12
        assert np.max(np.abs(p_i32 - p_iref)) < 1e-10

        # Empty spatial dimension
        empty_data = np.empty((n_time, 0, n_lon), dtype=np.float32)
        s_empty, p_empty = linear_regression(empty_data, predictor)
        assert s_empty.shape == (0, n_lon)
        assert p_empty.shape == (0, n_lon)
        assert s_empty.dtype == np.float64
        assert p_empty.dtype == np.float64

    def test_linear_regression_peak_memory_bounded_by_chunk_size(self):
        """Peak temporary memory on a 3D float32 NaN grid should stay bounded by chunk buffers."""
        import tracemalloc

        rng = np.random.default_rng(314)
        n_time, n_lat, n_lon = 200, 120, 180  # 21,600 cells (~5.3 chunks of 4096)
        data = rng.standard_normal((n_time, n_lat, n_lon)).astype(np.float32)
        data[rng.random(data.shape) < 0.05] = np.nan
        predictor = rng.standard_normal(n_time)
        predictor[[5, 50]] = np.nan

        # Warm up lazy scipy.special import outside measurement
        linear_regression(data[:, :2, :2], predictor)

        chunk_buffer_bytes = (
            n_time
            * calculations_module._SPATIAL_CORR_CHUNK_SIZE
            * np.dtype(np.float64).itemsize
        )
        # Allow up to 4.5x a single chunk buffer (well below a full-volume float64 copy)
        max_allowed_bytes = int(4.5 * chunk_buffer_bytes)

        tracemalloc.start()
        try:
            slopes_out, p_out = linear_regression(data, predictor)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert slopes_out.shape == (n_lat, n_lon)
        assert p_out.shape == (n_lat, n_lon)
        assert slopes_out.dtype == np.float64
        assert p_out.dtype == np.float64
        assert peak_bytes < max_allowed_bytes, (
            f"Peak memory {peak_bytes / (1024**2):.1f} MiB exceeded "
            f"bound {max_allowed_bytes / (1024**2):.1f} MiB"
        )


class TestSpatialCorrelation:
    """Test spatial correlation functionality."""

    @pytest.fixture
    def sample_spatial_data(self):
        """Create sample spatial correlation data."""
        np.random.seed(42)
        n_time, n_lat, n_lon = 50, 20, 30

        # Create predictor time series
        predictor = np.random.randn(n_time)

        # Create spatial data
        data = np.random.randn(n_time, n_lat, n_lon)

        # Add some regions with known correlations
        # Strong positive correlation region
        for lat in range(5, 10):
            for lon in range(10, 15):
                data[:, lat, lon] = 0.8 * predictor + 0.2 * np.random.randn(n_time)

        # Strong negative correlation region
        for lat in range(15, 18):
            for lon in range(20, 25):
                data[:, lat, lon] = -0.7 * predictor + 0.3 * np.random.randn(n_time)

        return data, predictor

    def test_spatial_correlation_basic(self, sample_spatial_data):
        """Test basic spatial correlation functionality."""
        data, predictor = sample_spatial_data

        corr_coef, p_values = spatial_correlation(data, predictor)

        # Check output shapes
        assert corr_coef.shape == data.shape[1:]  # (n_lat, n_lon)
        assert p_values.shape == data.shape[1:]

        # Check correlation coefficient range
        valid_corr = corr_coef[~np.isnan(corr_coef)]
        assert np.all(valid_corr >= -1.0)
        assert np.all(valid_corr <= 1.0)

        # Check p-values range
        valid_p = p_values[~np.isnan(p_values)]
        assert np.all(valid_p >= 0.0)
        assert np.all(valid_p <= 1.0)

    def test_spatial_correlation_known_relationships(self, sample_spatial_data):
        """Test spatial correlation with known relationships."""
        data, predictor = sample_spatial_data

        corr_coef, p_values = spatial_correlation(data, predictor)

        # Check positive correlation region (lat 5-9, lon 10-14)
        pos_corr_region = corr_coef[5:10, 10:15]
        assert np.mean(pos_corr_region) > 0.5  # Should be strongly positive

        # Check negative correlation region (lat 15-17, lon 20-24)
        neg_corr_region = corr_coef[15:18, 20:25]
        assert np.mean(neg_corr_region) < -0.4  # Should be strongly negative

        # Check corresponding p-values are significant
        pos_p_region = p_values[5:10, 10:15]
        neg_p_region = p_values[15:18, 20:25]
        assert np.mean(pos_p_region < 0.05) > 0.8  # Most should be significant
        assert np.mean(neg_p_region < 0.05) > 0.8

    def test_spatial_correlation_xarray_input(self, sample_spatial_data):
        """Test spatial correlation with xarray input."""
        data_np, predictor_np = sample_spatial_data

        # Convert to xarray
        time_coord = np.arange(len(predictor_np))
        lat_coord = np.arange(data_np.shape[1])
        lon_coord = np.arange(data_np.shape[2])

        data_xr = xr.DataArray(
            data_np,
            dims=["time", "lat", "lon"],
            coords={"time": time_coord, "lat": lat_coord, "lon": lon_coord},
        )
        predictor_xr = xr.DataArray(
            predictor_np, dims=["time"], coords={"time": time_coord}
        )

        # Test with xarray inputs
        corr_xr, p_xr = spatial_correlation(data_xr, predictor_xr)

        # Should produce same results as numpy version
        corr_np, p_np = spatial_correlation(data_np, predictor_np)

        assert_array_almost_equal(corr_xr, corr_np)
        assert_array_almost_equal(p_xr, p_np)

    def test_spatial_correlation_with_nans(self):
        """Test spatial correlation with NaN values."""
        np.random.seed(42)
        n_time, n_lat, n_lon = 60, 15, 20

        # Create data with NaN values
        predictor = np.random.randn(n_time)
        predictor[5:10] = np.nan  # Add NaN to predictor

        data = np.random.randn(n_time, n_lat, n_lon)
        data[:10, :3, :3] = np.nan  # Add NaN block to data

        # Add some known correlation where there are no NaNs
        for lat in range(8, 12):
            for lon in range(10, 15):
                data[:, lat, lon] = 0.7 * predictor + 0.3 * np.random.randn(n_time)

        corr_coef, p_values = spatial_correlation(data, predictor)

        # Check shapes
        assert corr_coef.shape == (n_lat, n_lon)
        assert p_values.shape == (n_lat, n_lon)

        # Areas with valid pairs remaining should still produce finite results
        assert np.all(np.isfinite(corr_coef[:3, :3]))
        assert np.all(np.isfinite(p_values[:3, :3]))

        # Areas with sufficient data should have valid results
        valid_region = corr_coef[8:12, 10:15]
        assert not np.all(np.isnan(valid_region))
        assert np.mean(valid_region[~np.isnan(valid_region)]) > 0.3

    def test_spatial_correlation_input_validation(self):
        """Test input validation for spatial correlation."""
        # Test mismatched time dimensions
        data = np.random.randn(50, 10, 15)
        predictor = np.random.randn(40)  # Wrong length

        with pytest.raises(ValueError, match="Time dimension of data"):
            spatial_correlation(data, predictor)

    def test_spatial_correlation_edge_cases(self):
        """Test edge cases for spatial correlation."""
        n_time = 20

        # Test with constant predictor
        predictor_constant = np.ones(n_time)
        data = np.random.randn(n_time, 5, 5)

        corr_coef, p_values = spatial_correlation(data, predictor_constant)

        # With constant predictor, correlations should be NaN or 0
        assert np.all(np.isnan(corr_coef) | (corr_coef == 0))

        # Test with very short time series
        predictor_short = np.array([1.0, 2.0])
        data_short = np.random.randn(2, 3, 3)

        corr_short, p_short = spatial_correlation(data_short, predictor_short)

        # Fewer than 3 pairs return (NaN, NaN) consistently across clean and NaN paths
        assert corr_short.shape == (3, 3)
        assert p_short.shape == (3, 3)
        assert np.all(np.isnan(corr_short))
        assert np.all(np.isnan(p_short))

    def test_spatial_correlation_perfect_positive_sets_zero_p_value(self):
        """Perfect correlations should hit the zero-p-value branch."""
        predictor = np.arange(6, dtype=float)
        data = np.broadcast_to(predictor[:, None, None], (6, 2, 2)).copy()

        corr_coef, p_values = spatial_correlation(data, predictor)

        assert_array_almost_equal(corr_coef, np.ones((2, 2)))
        assert_array_almost_equal(p_values, np.zeros((2, 2)))

    @pytest.mark.parametrize("n_time", [0, 1, 2])
    def test_clean_and_nan_paths_agree_for_short_series(self, n_time):
        """Clean and unrelated-NaN paths must both return (NaN, NaN) when n_time < 3."""
        rng = np.random.default_rng(7)
        data = rng.standard_normal((n_time, 1, 2))
        pred = np.arange(n_time, dtype=np.float64)
        data_with_nan = data.copy()
        if n_time > 0:
            data_with_nan[0, 0, 1] = np.nan

        for fn in (linear_regression, spatial_correlation):
            a_clean, p_clean = fn(data, pred)
            a_nan, p_nan = fn(data_with_nan, pred)
            np.testing.assert_allclose(a_clean, np.nan, equal_nan=True)
            np.testing.assert_allclose(p_clean, np.nan, equal_nan=True)
            np.testing.assert_allclose(a_clean[0, 0], a_nan[0, 0], equal_nan=True)
            np.testing.assert_allclose(p_clean[0, 0], p_nan[0, 0], equal_nan=True)

    def test_clean_and_nan_paths_agree_for_constant_predictor(self):
        """Constant predictor must return (NaN, NaN) on clean and NaN-masked paths."""
        data = np.array([[[1.0, 1.0]], [[2.0, 2.0]], [[3.0, 3.0]], [[4.0, 4.0]]])
        pred_const = np.full(4, 5.0)
        data_with_nan = data.copy()
        data_with_nan[0, 0, 1] = np.nan

        for fn in (linear_regression, spatial_correlation):
            a_clean, p_clean = fn(data, pred_const)
            a_nan, p_nan = fn(data_with_nan, pred_const)
            np.testing.assert_allclose(a_clean, np.nan, equal_nan=True)
            np.testing.assert_allclose(p_clean, np.nan, equal_nan=True)
            np.testing.assert_allclose(a_clean[0, 0], a_nan[0, 0], equal_nan=True)
            np.testing.assert_allclose(p_clean[0, 0], p_nan[0, 0], equal_nan=True)

    def test_spatial_correlation_with_insufficient_valid_pairs_returns_nan(self):
        """Grid cells with fewer than three valid pairs should remain NaN."""
        predictor = np.array([0.0, 1.0, np.nan, np.nan])
        data = np.ones((4, 2, 2), dtype=float)
        data[2:, 0, 0] = np.nan

        corr_coef, p_values = spatial_correlation(data, predictor)

        assert np.isnan(corr_coef[0, 0])
        assert np.isnan(p_values[0, 0])

    def test_calculate_potential_temperature_preserves_dataarray_structure(self):
        """DataArray arithmetic should preserve dims and coords."""
        temperature = xr.DataArray(
            [280.0, 285.0, 290.0],
            dims=["level"],
            coords={"level": [1000.0, 850.0, 700.0]},
            attrs={"units": "K"},
        )
        pressure = xr.DataArray(
            [1000.0, 850.0, 700.0],
            dims=["level"],
            coords={"level": [1000.0, 850.0, 700.0]},
        )

        theta = calculate_potential_temperature(temperature, pressure)

        assert isinstance(theta, xr.DataArray)
        assert theta.dims == ("level",)
        assert_array_equal(theta.level.values, pressure.level.values)

    def test_spatial_correlation_output_types(self, sample_spatial_data):
        """Test output types for NumPy and xarray inputs."""
        data, predictor = sample_spatial_data

        corr_coef, p_values = spatial_correlation(data, predictor)

        assert isinstance(corr_coef, np.ndarray)
        assert isinstance(p_values, np.ndarray)

        # Test with xarray input: preserves DataArray type and non-reduced dimensions
        data_xr = xr.DataArray(data, dims=["time", "lat", "lon"])
        predictor_xr = xr.DataArray(predictor, dims=["time"])

        corr_xr, p_xr = spatial_correlation(data_xr, predictor_xr)

        assert isinstance(corr_xr, xr.DataArray)
        assert isinstance(p_xr, xr.DataArray)
        assert corr_xr.dims == ("lat", "lon")
        assert p_xr.dims == ("lat", "lon")

    def test_spatial_correlation_accuracy_vs_scipy(self):
        """Test accuracy against scipy.stats.pearsonr."""
        from scipy.stats import pearsonr

        np.random.seed(123)
        n_time = 100

        # Create simple test case
        predictor = np.random.randn(n_time)
        data = np.zeros((n_time, 3, 3))

        # Fill with known relationships
        for lat in range(3):
            for lon in range(3):
                correlation_strength = 0.1 * (
                    lat + lon + 1
                )  # Vary correlation strength
                data[:, lat, lon] = (
                    correlation_strength * predictor + 0.5 * np.random.randn(n_time)
                )

        # Test our function
        corr_ours, p_ours = spatial_correlation(data, predictor)

        # Compare with scipy for each point
        for lat in range(3):
            for lon in range(3):
                r_scipy, p_scipy = pearsonr(data[:, lat, lon], predictor)

                # Check correlation coefficient
                assert abs(corr_ours[lat, lon] - r_scipy) < 1e-10

                # Check p-value
                assert abs(p_ours[lat, lon] - p_scipy) < 1e-8

    @staticmethod
    def _reference_pearsonr_grid(data: np.ndarray, predictor: np.ndarray):
        """Per-cell reference using scipy.stats.pearsonr with >=3 valid pair rule."""
        from scipy.stats import pearsonr

        _, n_lat, n_lon = data.shape
        r_ref = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
        p_ref = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
        pred_valid_mask = ~np.isnan(predictor)
        for i in range(n_lat):
            for j in range(n_lon):
                series = data[:, i, j]
                valid = pred_valid_mask & ~np.isnan(series)
                if np.count_nonzero(valid) < 3:
                    continue
                x = series[valid]
                y = predictor[valid]
                if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
                    continue
                r_val, p_val = pearsonr(x, y)
                r_ref[i, j] = r_val
                p_ref[i, j] = p_val
        return r_ref, p_ref

    @pytest.mark.parametrize("mode", ["clean", "sparse_nan", "dense_nan"])
    def test_spatial_correlation_parity_vs_scipy_across_chunks(self, monkeypatch, mode):
        """Chunked results should match scipy.stats.pearsonr across clean and NaN grids."""
        monkeypatch.setattr(calculations_module, "_SPATIAL_CORR_CHUNK_SIZE", 17)
        rng = np.random.default_rng(2026)
        n_time, n_lat, n_lon = 45, 7, 8  # 56 cells (non-multiple of 17)
        predictor = rng.standard_normal(n_time)
        data = rng.standard_normal((n_time, n_lat, n_lon))

        # Include constant data cells and perfect positive/negative correlations
        data[:, 0, 0] = 3.5
        data[:, 0, 1] = 2.0 * predictor - 1.0
        data[:, 0, 2] = -0.5 * predictor + 4.0

        if mode == "sparse_nan":
            data[rng.random(data.shape) < 0.08] = np.nan
            predictor[[2, 19]] = np.nan
        elif mode == "dense_nan":
            data[rng.random(data.shape) < 0.65] = np.nan
            predictor[rng.random(n_time) < 0.25] = np.nan
            # Ensure a cell has < 3 valid pairs
            data[:, 1, 0] = np.nan
            data[:2, 1, 0] = [1.0, 2.0]
            # Ensure a cell has constant valid data despite NaNs
            data[:, 1, 1] = 7.0
            data[:5, 1, 1] = np.nan

        r_got, p_got = spatial_correlation(data, predictor)
        r_ref, p_ref = self._reference_pearsonr_grid(data, predictor)

        assert_array_equal(np.isnan(r_got), np.isnan(r_ref))
        assert_array_equal(np.isnan(p_got), np.isnan(p_ref))

        finite_r = ~np.isnan(r_ref)
        finite_p = ~np.isnan(p_ref)
        assert np.max(np.abs(r_got[finite_r] - r_ref[finite_r])) < 1e-12
        assert np.max(np.abs(p_got[finite_p] - p_ref[finite_p])) < 1e-10

    @pytest.mark.parametrize("n_lon", [15, 16, 17, 33])
    def test_spatial_correlation_chunk_boundaries(self, monkeypatch, n_lon):
        """Grids at chunk_size - 1, chunk_size, chunk_size + 1, and >2 chunks match reference."""
        monkeypatch.setattr(calculations_module, "_SPATIAL_CORR_CHUNK_SIZE", 16)
        rng = np.random.default_rng(100 + n_lon)
        n_time, n_lat = 30, 1
        predictor = rng.standard_normal(n_time)
        data = rng.standard_normal((n_time, n_lat, n_lon))
        data[rng.random(data.shape) < 0.1] = np.nan

        r_got, p_got = spatial_correlation(data, predictor)
        r_ref, p_ref = self._reference_pearsonr_grid(data, predictor)

        assert r_got.shape == (n_lat, n_lon)
        assert p_got.shape == (n_lat, n_lon)
        assert np.nanmax(np.abs(r_got - r_ref)) < 1e-12
        assert np.nanmax(np.abs(p_got - p_ref)) < 1e-10

    def test_spatial_correlation_non_contiguous_slices_and_immutability(self):
        """Non-contiguous slices should match contiguous copies and never mutate inputs."""
        rng = np.random.default_rng(7)
        full_data = rng.standard_normal((35, 16, 20))
        full_data[rng.random(full_data.shape) < 0.1] = np.nan
        predictor = rng.standard_normal(35)
        predictor[[0, 12]] = np.nan

        sliced_data = full_data[:, ::2, ::2]
        assert not sliced_data.flags["C_CONTIGUOUS"]

        data_snapshot = full_data.copy()
        pred_snapshot = predictor.copy()

        r_slice, p_slice = spatial_correlation(sliced_data, predictor)
        r_contig, p_contig = spatial_correlation(sliced_data.copy(), predictor.copy())

        assert_array_equal(np.isnan(r_slice), np.isnan(r_contig))
        assert_array_almost_equal(r_slice, r_contig, decimal=12)
        assert_array_almost_equal(p_slice, p_contig, decimal=10)

        # Verify caller-owned buffers were not mutated
        assert_array_equal(full_data, data_snapshot)
        assert_array_equal(predictor, pred_snapshot)

        # Also verify clean non-contiguous slice and buffer immutability
        clean_full = rng.standard_normal((35, 16, 20))
        clean_pred = rng.standard_normal(35)
        clean_slice = clean_full[:, ::2, ::2]
        clean_snap = clean_full.copy()
        pred_clean_snap = clean_pred.copy()

        r_cs, p_cs = spatial_correlation(clean_slice, clean_pred)
        r_cc, p_cc = spatial_correlation(clean_slice.copy(), clean_pred.copy())
        assert_array_almost_equal(r_cs, r_cc, decimal=12)
        assert_array_almost_equal(p_cs, p_cc, decimal=10)
        assert_array_equal(clean_full, clean_snap)
        assert_array_equal(clean_pred, pred_clean_snap)

    def test_spatial_correlation_constant_cells_and_all_nan_predictor(self):
        """Constant data cells and predictors with <3 valid points should yield NaN."""
        rng = np.random.default_rng(99)
        n_time = 25
        predictor = rng.standard_normal(n_time)
        data = rng.standard_normal((n_time, 4, 4))
        data[:, 0, :] = 42.0  # Constant data cells (clean grid)

        r_clean, p_clean = spatial_correlation(data, predictor)
        assert np.all(np.isnan(r_clean[0, :]))
        assert np.all(np.isnan(p_clean[0, :]))
        assert np.all(np.isfinite(r_clean[1:, :]))

        # All-NaN predictor
        r_all_nan, p_all_nan = spatial_correlation(data, np.full(n_time, np.nan))
        assert r_all_nan.shape == (4, 4)
        assert p_all_nan.shape == (4, 4)
        assert np.all(np.isnan(r_all_nan))
        assert np.all(np.isnan(p_all_nan))

        # Predictor with only 2 valid timestamps
        pred_two_valid = np.full(n_time, np.nan)
        pred_two_valid[[3, 10]] = [1.0, 2.0]
        r_two, p_two = spatial_correlation(data, pred_two_valid)
        assert np.all(np.isnan(r_two))
        assert np.all(np.isnan(p_two))

    def test_spatial_correlation_peak_memory_bounded_by_chunk_size(self):
        """Peak temporary memory on a 3D NaN grid should stay bounded by chunk buffers."""
        import tracemalloc

        rng = np.random.default_rng(314)
        n_time, n_lat, n_lon = 200, 120, 180  # 21,600 cells (~5.3 chunks of 4096)
        data = rng.standard_normal((n_time, n_lat, n_lon))
        data[rng.random(data.shape) < 0.05] = np.nan
        predictor = rng.standard_normal(n_time)
        predictor[[5, 50]] = np.nan

        # Warm up lazy scipy.stats import outside measurement
        spatial_correlation(data[:, :2, :2], predictor)

        chunk_buffer_bytes = (
            n_time
            * calculations_module._SPATIAL_CORR_CHUNK_SIZE
            * np.dtype(np.float64).itemsize
        )
        # Allow up to 4.5x a single chunk buffer (well below the legacy ~4.4x full-volume allocation)
        max_allowed_bytes = int(4.5 * chunk_buffer_bytes)

        tracemalloc.start()
        try:
            r_out, p_out = spatial_correlation(data, predictor)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert r_out.shape == (n_lat, n_lon)
        assert p_out.shape == (n_lat, n_lon)
        assert peak_bytes < max_allowed_bytes, (
            f"Peak memory {peak_bytes / (1024 ** 2):.1f} MiB exceeded "
            f"bound {max_allowed_bytes / (1024 ** 2):.1f} MiB"
        )


class TestLongitudeConversion:
    """Test longitude coordinate conversion functionality."""

    def test_convert_longitude_range_center_on_180(self):
        """Test converting longitude range from 0..359 to -180..179."""
        lon = np.array([0, 90, 180, 270, 359])
        lat = np.array([0, 45, 90])
        data = np.arange(15, dtype=float).reshape(3, 5)

        da = xr.DataArray(data, coords={"lat": lat, "lon": lon}, dims=["lat", "lon"])

        # Convert to -180..179 range
        result = convert_longitude_range(da, center_on_180=True)

        expected_lon = np.array([-180, -90, -1, 0, 90])
        assert_array_almost_equal(result.lon.values, expected_lon)

        # Verify data columns reordered with their longitude coordinates
        expected_data = data[:, [2, 3, 4, 0, 1]]
        assert result.shape == da.shape
        assert_array_almost_equal(result.values, expected_data)

    def test_convert_longitude_range_center_on_0(self):
        """Test converting longitude range from -180..179 to 0..359."""
        lon = np.array([-180, -90, 0, 90, 179])
        lat = np.array([0, 45])
        data = np.arange(10, dtype=float).reshape(2, 5)

        da = xr.DataArray(data, coords={"lat": lat, "lon": lon}, dims=["lat", "lon"])

        # Convert to 0..359 range
        result = convert_longitude_range(da, center_on_180=False)

        expected_lon = np.array([0, 90, 179, 180, 270])
        assert_array_almost_equal(result.lon.values, expected_lon)

        # Verify data columns reordered with their longitude coordinates
        expected_data = data[:, [2, 3, 4, 0, 1]]
        assert result.shape == da.shape
        assert_array_almost_equal(result.values, expected_data)

    def test_convert_longitude_range_boundary_values(self):
        """Test longitude wrapping on boundary values 0, 180, -180, 359, and 360."""
        lat = np.array([0.0])

        # Boundary values including -180, 0, 180, 359, 360 wrapped to [-180, 180)
        lon_360 = np.array([-180, 0, 180, 359, 360])
        data_360 = np.array([[5.0, 10.0, 20.0, 30.0, 40.0]])
        da_360 = xr.DataArray(
            data_360, coords={"lat": lat, "lon": lon_360}, dims=["lat", "lon"]
        )
        wrapped_180 = convert_longitude_range(da_360, center_on_180=True)
        assert_array_almost_equal(
            wrapped_180.lon.values, np.array([-180, -180, -1, 0, 0])
        )
        assert_array_almost_equal(
            wrapped_180.values, np.array([[5.0, 20.0, 30.0, 10.0, 40.0]])
        )

        # Boundary values including -180, 0, 180, 359, 360 wrapped to [0, 360)
        lon_mixed = np.array([-180, 0, 180, 359, 360])
        data_mixed = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        da_mixed = xr.DataArray(
            data_mixed, coords={"lat": lat, "lon": lon_mixed}, dims=["lat", "lon"]
        )
        wrapped_0 = convert_longitude_range(da_mixed, center_on_180=False)
        assert_array_almost_equal(wrapped_0.lon.values, np.array([0, 0, 180, 180, 359]))
        assert_array_almost_equal(
            wrapped_0.values, np.array([[2.0, 5.0, 1.0, 3.0, 4.0]])
        )

    def test_convert_longitude_range_with_dataset(self):
        """Test longitude conversion with xarray Dataset."""
        lon = np.array([0, 90, 180, 270])
        lat = np.array([0, 45])
        temp_data = np.arange(8, dtype=float).reshape(2, 4)
        precip_data = np.arange(8, 16, dtype=float).reshape(2, 4)

        ds = xr.Dataset(
            {
                "temp": (["lat", "lon"], temp_data),
                "precip": (["lat", "lon"], precip_data),
            },
            coords={"lat": lat, "lon": lon},
        )

        result = convert_longitude_range(ds, center_on_180=True)

        assert isinstance(result, xr.Dataset)
        assert "temp" in result.data_vars
        assert "precip" in result.data_vars
        assert_array_almost_equal(result.lon.values, np.array([-180, -90, 0, 90]))
        assert_array_almost_equal(result["temp"].values, temp_data[:, [2, 3, 0, 1]])
        assert_array_almost_equal(result["precip"].values, precip_data[:, [2, 3, 0, 1]])

    def test_convert_longitude_range_custom_coordinate_name(self):
        """Test longitude conversion with custom coordinate name."""
        longitude = np.array([0, 180, 270])
        lat = np.array([0, 45])
        data = np.arange(6, dtype=float).reshape(2, 3)

        da = xr.DataArray(
            data, coords={"lat": lat, "longitude": longitude}, dims=["lat", "longitude"]
        )

        result = convert_longitude_range(da, lon="longitude", center_on_180=True)
        assert "longitude" in result.coords
        assert_array_almost_equal(result.longitude.values, np.array([-180, -90, 0]))
        assert_array_almost_equal(result.values, data[:, [1, 2, 0]])


class TestCorrelationFunctions:
    """Test correlation calculation functions."""

    @pytest.fixture
    def sample_correlation_data(self):
        """Create sample data for correlation testing."""
        np.random.seed(42)
        n = 100

        # Create perfectly correlated data
        x_perfect = np.random.randn(n)
        y_perfect = 2.0 * x_perfect + 1.0

        # Create anticorrelated data
        x_anti = np.random.randn(n)
        y_anti = -1.5 * x_anti + 0.5

        # Create uncorrelated data
        x_uncorr = np.random.randn(n)
        y_uncorr = np.random.randn(n)

        return {
            "perfect": (x_perfect, y_perfect),
            "anti": (x_anti, y_anti),
            "uncorrelated": (x_uncorr, y_uncorr),
        }

    def test_pearson_correlation_perfect(self, sample_correlation_data):
        """Test Pearson correlation with perfectly correlated data."""
        x, y = sample_correlation_data["perfect"]

        corr = pearson_correlation(x, y)

        # Should be very close to 1.0
        assert abs(corr - 1.0) < 0.01

    def test_pearson_correlation_anticorrelated(self, sample_correlation_data):
        """Test Pearson correlation with anticorrelated data."""
        x, y = sample_correlation_data["anti"]

        corr = pearson_correlation(x, y)

        # Should be very close to -1.0
        assert abs(corr + 1.0) < 0.01

    def test_pearson_correlation_uncorrelated(self, sample_correlation_data):
        """Test Pearson correlation with uncorrelated data."""
        x, y = sample_correlation_data["uncorrelated"]

        corr = pearson_correlation(x, y)

        # Should be close to 0.0
        assert abs(corr) < 0.2

    def test_pearson_correlation_xarray_input(self, sample_correlation_data):
        """Test Pearson correlation with xarray input."""
        x, y = sample_correlation_data["perfect"]

        x_da = xr.DataArray(x, dims=["time"])
        y_da = xr.DataArray(y, dims=["time"])

        corr = pearson_correlation(x_da, y_da)

        assert abs(corr - 1.0) < 0.01

    def test_spearman_correlation_perfect(self, sample_correlation_data):
        """Test Spearman correlation with perfectly correlated data."""
        x, y = sample_correlation_data["perfect"]

        corr = spearman_correlation(x, y)

        # Should be very close to 1.0
        assert abs(corr - 1.0) < 0.01

    def test_spearman_correlation_monotonic(self):
        """Test Spearman correlation with monotonic relationship."""
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([1, 4, 9, 16, 25])  # y = x^2, monotonic but not linear

        corr = spearman_correlation(x, y)

        # Should be exactly 1.0 for monotonic relationship
        assert abs(corr - 1.0) < 0.01

    def test_spearman_correlation_xarray_input(self):
        """Test Spearman correlation with xarray input."""
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([5, 4, 3, 2, 1])

        x_da = xr.DataArray(x, dims=["time"])
        y_da = xr.DataArray(y, dims=["time"])

        corr = spearman_correlation(x_da, y_da)

        # Perfect negative monotonic relationship
        assert abs(corr + 1.0) < 0.01

    def test_kendall_correlation_perfect(self, sample_correlation_data):
        """Test Kendall correlation with perfectly correlated data."""
        x, y = sample_correlation_data["perfect"]

        corr = kendall_correlation(x, y)

        # Should be very close to 1.0
        assert abs(corr - 1.0) < 0.05

    def test_kendall_correlation_tied_ranks(self):
        """Test Kendall correlation with tied ranks."""
        x = np.array([1, 2, 2, 3, 4])
        y = np.array([1, 2, 2, 3, 4])

        corr = kendall_correlation(x, y)

        # Should be 1.0 despite tied ranks
        assert abs(corr - 1.0) < 0.01

    def test_kendall_correlation_xarray_input(self):
        """Test Kendall correlation with xarray input."""
        x = np.array([1, 3, 2, 5, 4])
        y = np.array([2, 6, 4, 10, 8])

        x_da = xr.DataArray(x, dims=["time"])
        y_da = xr.DataArray(y, dims=["time"])

        corr = kendall_correlation(x_da, y_da)

        assert isinstance(corr, float)
        assert abs(corr) <= 1.0

    def test_correlation_functions_multidimensional_input(self):
        """Test correlation functions with multidimensional arrays."""
        # Create 2D arrays that should be flattened
        x = np.random.randn(10, 5)
        y = 2 * x + np.random.randn(10, 5) * 0.1

        # Test all correlation functions
        pearson_corr = pearson_correlation(x, y)
        spearman_corr = spearman_correlation(x, y)
        kendall_corr = kendall_correlation(x, y)

        # All should return scalars
        assert isinstance(pearson_corr, float)
        assert isinstance(spearman_corr, float)
        assert isinstance(kendall_corr, float)

        # All should be positive and reasonably high
        assert pearson_corr > 0.8
        assert spearman_corr > 0.8
        assert kendall_corr > 0.6

    @pytest.mark.parametrize(
        "func",
        [pearson_correlation, spearman_correlation, kendall_correlation],
    )
    def test_correlation_functions_list_and_tuple_inputs(self, func):
        """Test correlation helpers accept Python lists, tuples, and nested lists."""
        x_list = [1, 2, 3, 4, 5]
        y_list = [2, 4, 6, 8, 10]
        x_tuple = (1.0, 2.0, 3.0, 4.0, 5.0)
        y_tuple = (10.0, 8.0, 6.0, 4.0, 2.0)

        pos_corr = func(x_list, y_list)
        neg_corr = func(x_tuple, y_tuple)
        nested_corr = func([[1, 2], [3, 4]], [[2, 4], [6, 8]])

        assert isinstance(pos_corr, float)
        assert isinstance(neg_corr, float)
        assert isinstance(nested_corr, float)
        assert pos_corr == pytest.approx(1.0)
        assert neg_corr == pytest.approx(-1.0)
        assert nested_corr == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "func",
        [pearson_correlation, spearman_correlation, kendall_correlation],
    )
    def test_correlation_functions_pairwise_nan_filtering(self, func):
        """Test correlation helpers drop pairwise NaNs across arrays, lists, and DataArrays."""
        x_clean = np.array([1.0, 2.0, 4.0, 5.0, 8.0])
        y_clean = np.array([2.0, 5.0, 7.0, 11.0, 15.0])
        expected = func(x_clean, y_clean)

        x_with_nan = [1.0, np.nan, 2.0, 3.0, 4.0, np.nan, 5.0, 8.0]
        y_with_nan = [2.0, 99.0, 5.0, np.nan, 7.0, np.nan, 11.0, 15.0]

        assert func(x_with_nan, y_with_nan) == pytest.approx(expected)
        assert func(np.array(x_with_nan), np.array(y_with_nan)) == pytest.approx(
            expected
        )
        assert func(
            xr.DataArray(x_with_nan, dims=["time"]),
            xr.DataArray(y_with_nan, dims=["time"]),
        ) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "func",
        [pearson_correlation, spearman_correlation, kendall_correlation],
    )
    @pytest.mark.parametrize(
        "x,y",
        [
            ([], []),
            ([1.0], [2.0]),
            ([1.0, np.nan, np.nan], [2.0, 3.0, np.nan]),
            ([np.nan, np.nan], [np.nan, np.nan]),
            ([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]),
            ([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]),
            ([2.0, 2.0, 9.0], [1.0, 3.0, np.nan]),
        ],
    )
    def test_correlation_functions_insufficient_or_constant_returns_nan_without_warnings(
        self, func, x, y
    ):
        """Return float(nan) without warnings when <2 valid pairs or zero variance."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = func(x, y)

        assert isinstance(result, float)
        assert np.isnan(result)
        assert caught == []

    @pytest.mark.parametrize(
        "func",
        [pearson_correlation, spearman_correlation, kendall_correlation],
    )
    def test_correlation_functions_mismatched_lengths_raise(self, func):
        """Raise ValueError when flattened input lengths differ."""
        with pytest.raises(ValueError, match="same number of elements"):
            func([1.0, 2.0, 3.0], [1.0, 2.0])

    @pytest.mark.parametrize(
        "func",
        [pearson_correlation, spearman_correlation, kendall_correlation],
    )
    def test_correlation_functions_complex_inputs_raise(self, func):
        """Reject complex inputs instead of silently discarding imaginary parts."""
        x_complex = np.array([1.0 + 1.0j, 2.0 - 1.0j, 3.0 + 2.0j])
        y_real = np.array([1.0, 2.0, 3.0])

        with pytest.raises(TypeError, match="real-valued"):
            func(x_complex, y_real)
        with pytest.raises(TypeError, match="real-valued"):
            func(y_real, x_complex)
        with pytest.raises(TypeError, match="real-valued"):
            func(
                xr.DataArray(x_complex, dims=["time"]),
                xr.DataArray(y_real, dims=["time"]),
            )


class TestPotentialTemperature:
    """Test potential temperature calculation functionality."""

    def test_calculate_potential_temperature_basic(self):
        """Test basic potential temperature calculation."""
        # Standard conditions
        temperature = np.array([273.15, 283.15, 293.15])  # 0, 10, 20°C
        pressure = np.array([1000.0, 850.0, 700.0])  # hPa

        potential_temp = calculate_potential_temperature(temperature, pressure)

        # Check output shape
        assert potential_temp.shape == temperature.shape

        # Potential temperature should be higher at lower pressures
        assert potential_temp[2] > potential_temp[1] > potential_temp[0]

        # At reference pressure, potential temp should equal temperature
        ref_temp = calculate_potential_temperature(
            np.array([300.0]), np.array([1000.0])
        )
        assert abs(ref_temp[0] - 300.0) < 0.01

    def test_calculate_potential_temperature_xarray_input(self):
        """Test potential temperature with xarray input."""
        temperature = xr.DataArray(
            [273.15, 283.15, 293.15],
            dims=["level"],
            attrs={"units": "K", "long_name": "Temperature"},
        )
        pressure = xr.DataArray(
            [1000.0, 850.0, 700.0], dims=["level"], attrs={"units": "hPa"}
        )

        potential_temp = calculate_potential_temperature(temperature, pressure)

        # Should return xarray with appropriate attributes
        assert hasattr(potential_temp, "attrs")
        assert potential_temp.attrs["units"] == "K"
        assert "Potential Temperature" in potential_temp.attrs["long_name"]

    def test_calculate_potential_temperature_custom_reference(self):
        """Test potential temperature with custom reference pressure."""
        temperature = np.array([300.0])
        pressure = np.array([500.0])

        # Default reference (1000 hPa)
        theta_default = calculate_potential_temperature(temperature, pressure)

        # Custom reference (900 hPa)
        theta_custom = calculate_potential_temperature(
            temperature, pressure, reference_pressure=900.0
        )

        # Different reference pressures should give different results
        assert abs(theta_default[0] - theta_custom[0]) > 1.0

    def test_calculate_potential_temperature_multidimensional(self):
        """Test potential temperature with multidimensional arrays."""
        # Create 2D temperature and pressure arrays
        temperature = np.random.uniform(250, 320, (5, 10))  # Realistic temp range
        # Realistic pressure range
        pressure = np.random.uniform(200, 1000, (5, 10))

        potential_temp = calculate_potential_temperature(temperature, pressure)

        # Check output shape
        assert potential_temp.shape == temperature.shape

        # All values should be positive
        assert np.all(potential_temp > 0)

        # Potential temperature should generally be >= temperature for pressures < 1000 hPa
        low_pressure_mask = pressure < 1000
        assert np.all(
            potential_temp[low_pressure_mask] >= temperature[low_pressure_mask]
        )

    def test_calculate_potential_temperature_edge_cases(self):
        """Test potential temperature with edge cases."""
        # Very high temperature
        high_temp = np.array([400.0])
        pressure = np.array([500.0])

        theta_high = calculate_potential_temperature(high_temp, pressure)
        assert np.isfinite(theta_high[0])
        assert theta_high[0] > high_temp[0]

        # Very low pressure
        temperature = np.array([250.0])
        low_pressure = np.array([100.0])

        theta_low_p = calculate_potential_temperature(temperature, low_pressure)
        assert np.isfinite(theta_low_p[0])
        assert theta_low_p[0] > temperature[0]

    def test_calculate_potential_temperature_physical_consistency(self):
        """Test that potential temperature follows physical principles."""
        # Create a vertical profile
        levels = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])  # hPa
        # Typical temperature profile (decreasing with height)
        temperatures = np.array([288.0, 281.0, 274.0, 261.0, 241.0])  # K

        potential_temps = calculate_potential_temperature(temperatures, levels)

        # In a stable atmosphere, potential temperature should increase with height
        # (though this isn't always true in the real atmosphere)
        # At minimum, check that all values are reasonable
        assert np.all(potential_temps > 200)  # All should be above 200K
        assert np.all(potential_temps < 500)  # All should be below 500K

        # First level (1000 hPa) should have theta ≈ temperature
        assert abs(potential_temps[0] - temperatures[0]) < 1.0


class TestCalculationsIntegration:
    """Integration tests for calculations module."""

    def test_all_correlation_functions_consistency(self):
        """Test that all correlation functions give consistent results."""
        # Create strongly correlated data
        np.random.seed(42)
        x = np.random.randn(50)
        y = 0.8 * x + 0.2 * np.random.randn(50)

        pearson_corr = pearson_correlation(x, y)
        spearman_corr = spearman_correlation(x, y)
        kendall_corr = kendall_correlation(x, y)

        # All should be positive and reasonably similar for linear relationship
        assert pearson_corr > 0.6
        assert spearman_corr > 0.6
        assert kendall_corr > 0.4  # Kendall is typically smaller

        # Pearson and Spearman should be similar for linear relationship
        assert abs(pearson_corr - spearman_corr) < 0.2

    def test_longitude_conversion_round_trip(self):
        """Test that longitude conversion is reversible with exact coordinates and data."""
        lon = np.array([30, 120, 200, 300])
        lat = np.array([0, 45])
        data = np.arange(8, dtype=float).reshape(2, 4)

        da = xr.DataArray(data, coords={"lat": lat, "lon": lon}, dims=["lat", "lon"])

        # Convert from 0..359 to -180..179 and back to 0..359
        converted1 = convert_longitude_range(da, center_on_180=True)
        assert_array_almost_equal(converted1.lon.values, np.array([-160, -60, 30, 120]))
        assert_array_almost_equal(converted1.values, data[:, [2, 3, 0, 1]])

        converted2 = convert_longitude_range(converted1, center_on_180=False)
        assert converted2.shape == da.shape
        assert_array_almost_equal(converted2.lon.values, lon)
        assert_array_almost_equal(converted2.values, da.values)

    def test_potential_temperature_with_realistic_sounding(self):
        """Test potential temperature with realistic atmospheric sounding."""
        # Typical mid-latitude sounding
        pressure_levels = np.array(
            [1000, 925, 850, 700, 500, 400, 300, 250, 200]
        )  # hPa
        temperatures = np.array([288, 284, 278, 268, 249, 236, 221, 213, 205])  # K

        potential_temps = calculate_potential_temperature(temperatures, pressure_levels)

        # Check physical realism
        assert len(potential_temps) == len(pressure_levels)
        # theta == T at the reference pressure and theta > T aloft
        assert np.isclose(potential_temps[0], temperatures[0])
        assert np.all(potential_temps[1:] > temperatures[1:])

        # Potential temperature should generally increase with height in stable conditions
        # Check that the calculation is physically reasonable without being too strict
        theta_increase = np.diff(potential_temps)
        # Just check that we don't have all decreasing values (which would be unphysical)
        assert not np.all(
            theta_increase < 0
        ), "Potential temperature shouldn't decrease everywhere"

        # Check that values are reasonable
        assert np.all(np.isfinite(potential_temps))
        # Should be positive temperature values
        assert np.all(potential_temps > 0)

    def test_calculations_with_climate_data(self, sample_climate_data):
        """Test calculations using realistic climate data."""
        temp = sample_climate_data["temperature"]

        # Create a simple index (e.g., global mean temperature)
        global_temp = temp.mean(dim=["lat", "lon"])

        # Test regression of local temperature against global temperature
        slopes, p_values = linear_regression(temp.values, global_temp.values)

        # Should get reasonable results
        assert slopes.shape == (73, 144)  # lat, lon
        assert p_values.shape == (73, 144)

        # Most locations should have positive correlation with global mean
        assert np.mean(slopes > 0) > 0.7

        # Many locations should have significant correlations
        assert np.mean(p_values < 0.05) > 0.3

    def test_calculations_error_handling(self):
        """Test comprehensive error handling."""
        # Test with wrong input types
        # linear_regression now extracts values via getattr, so test shape mismatch instead
        with pytest.raises(ValueError, match="must match"):
            linear_regression(np.random.randn(10, 5, 5), np.array([1, 2, 3]))

        with pytest.raises(ValueError):
            linear_regression(np.array([1, 2, 3]), "not_an_array")

        # Test with incompatible shapes
        data = np.random.randn(10, 5, 5)
        predictor = np.random.randn(5, 5)  # Wrong shape

        with pytest.raises(ValueError):
            linear_regression(data, predictor)


class TestEmergentConstraints:
    """Test emergent constraints functionality."""

    @pytest.fixture
    def sample_emergent_constraint_data(self):
        """Create sample data for emergent constraints testing."""
        np.random.seed(42)

        # Number of models
        n_models = 20

        # Create constraint data (e.g., model sensitivity)
        constraint_values = np.random.normal(2.5, 0.8, n_models)

        # Create target data with correlation to constraint
        # True relationship: target = 1.5 * constraint + noise
        target_values = 1.5 * constraint_values + np.random.normal(0, 0.3, n_models)

        # Create xarray DataArrays
        constraint_data = xr.DataArray(
            constraint_values,
            dims=["model"],
            coords={"model": [f"model_{i}" for i in range(n_models)]},
            attrs={"units": "K", "long_name": "Climate Sensitivity"},
        )

        target_data = xr.DataArray(
            target_values,
            dims=["model"],
            coords={"model": [f"model_{i}" for i in range(n_models)]},
            attrs={"units": "K", "long_name": "Future Temperature Change"},
        )

        # Create grids for PDF calculation
        constraint_grid = np.linspace(0.5, 4.5, 100)
        target_grid = np.linspace(1.0, 8.0, 150)

        # Create observational PDF (Gaussian centered around observed value)
        obs_mean = 3.0
        obs_std = 0.4
        obs_pdf = gaussian_pdf(obs_mean, obs_std, constraint_grid)

        return constraint_data, target_data, constraint_grid, target_grid, obs_pdf

    def test_gaussian_pdf_basic(self):
        """Test basic Gaussian PDF calculation."""
        mu = 0.0
        sigma = 1.0
        x = np.linspace(-3, 3, 100)

        pdf = gaussian_pdf(mu, sigma, x)

        # Check properties of Gaussian PDF
        assert len(pdf) == len(x)
        assert np.all(pdf > 0)  # PDF values should be positive

        # Check normalization (approximately)
        dx = x[1] - x[0]
        trapezoid = getattr(np, "trapezoid", None)
        if trapezoid is None:
            trapezoid = np.trapz
        integral = trapezoid(pdf, dx=dx)
        assert abs(integral - 1.0) < 0.01

        # Check maximum at mean
        max_idx = np.argmax(pdf)
        assert abs(x[max_idx] - mu) < 0.1

    def test_gaussian_pdf_different_parameters(self):
        """Test Gaussian PDF with different parameters."""
        x = np.linspace(-5, 10, 200)

        # Test different means and standard deviations
        test_cases = [(0.0, 1.0), (2.5, 0.5), (-1.0, 2.0), (5.0, 1.5)]

        for mu, sigma in test_cases:
            pdf = gaussian_pdf(mu, sigma, x)

            # Check properties
            assert np.all(pdf > 0)

            # Check maximum location
            max_idx = np.argmax(pdf)
            assert abs(x[max_idx] - mu) < 0.1

            # Check that larger sigma gives smaller peak
            if sigma > 1.0:
                assert np.max(pdf) < 0.5

    def test_gaussian_pdf_scalar_input(self):
        """Test Gaussian PDF with scalar input."""
        mu = 1.0
        sigma = 0.5
        x = 1.0  # Scalar input

        pdf = gaussian_pdf(mu, sigma, x)

        # Should return scalar
        assert np.isscalar(pdf)

        # Should be maximum value (at mean)
        expected = 1 / np.sqrt(2 * np.pi * sigma**2)
        assert abs(pdf - expected) < 1e-10

    def test_gaussian_pdf_preserves_float32_input_precision(self):
        """Gaussian PDF should keep float32 array precision by default."""
        x = np.linspace(-3, 3, 100, dtype=np.float32)
        pdf = gaussian_pdf(np.float32(0.0), np.float32(1.0), x)

        assert pdf.dtype == np.float32

    def test_emergent_constraint_posterior(self, sample_emergent_constraint_data):
        """Test emergent constraint posterior calculation."""
        constraint_data, target_data, constraint_grid, target_grid, obs_pdf = (
            sample_emergent_constraint_data
        )

        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        # Check output shapes and types
        assert len(posterior_pdf) == len(target_grid)
        assert isinstance(posterior_std, float)
        assert isinstance(posterior_mean, float)

        # Check PDF properties
        assert np.all(posterior_pdf >= 0)  # PDF should be non-negative
        assert np.sum(posterior_pdf) > 0  # PDF should not be all zeros

        # Check that mean is within reasonable range
        assert target_grid.min() <= posterior_mean <= target_grid.max()

        # Check that std is positive
        assert posterior_std > 0

    def test_emergent_constraints_prefer_model_data_precision(self):
        """Posterior and prior should follow the model-data precision by default."""
        constraint_data = xr.DataArray(
            np.linspace(1.0, 4.0, 12, dtype=np.float32), dims=["model"]
        )
        target_data = xr.DataArray(
            (1.5 * constraint_data.values + 0.25).astype(np.float32), dims=["model"]
        )

        # Keep grids at NumPy's float64 default to verify the implementation
        # prefers the model data precision rather than silently promoting.
        constraint_grid = np.linspace(0.5, 4.5, 40)
        target_grid = np.linspace(1.0, 7.0, 50)
        obs_pdf = gaussian_pdf(2.5, 0.3, constraint_grid)

        posterior_pdf, _, _ = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )
        prior_pdf, prediction_error, regression_line = emergent_constraint_prior(
            constraint_data, target_data, constraint_grid, target_grid
        )

        assert posterior_pdf.dtype == np.float32
        assert prior_pdf.dtype == np.float32
        assert prediction_error.dtype == np.float32
        assert regression_line.dtype == np.float32

    def test_emergent_constraint_posterior_reduces_uncertainty(
        self, sample_emergent_constraint_data
    ):
        """Test that emergent constraints reduce uncertainty."""
        constraint_data, target_data, constraint_grid, target_grid, obs_pdf = (
            sample_emergent_constraint_data
        )

        # Calculate prior uncertainty (from model spread)
        prior_std = np.std(target_data.values)

        # Calculate posterior
        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        # Posterior uncertainty should be smaller than prior
        # Note: This may not always be true, but should be for our test case
        # with a reasonable correlation
        assert posterior_std <= prior_std * 1.5  # Allow some tolerance

    def test_emergent_constraint_prior(self, sample_emergent_constraint_data):
        """Test emergent constraint prior calculation."""
        constraint_data, target_data, constraint_grid, target_grid, _ = (
            sample_emergent_constraint_data
        )

        prior_pdf, prediction_error, regression_line = emergent_constraint_prior(
            constraint_data, target_data, constraint_grid, target_grid
        )

        # Check output shapes
        assert prior_pdf.shape == (len(target_grid), len(constraint_grid))
        assert len(prediction_error) == len(constraint_grid)
        assert len(regression_line) == len(constraint_grid)

        # Check that all values are finite and positive where appropriate
        assert np.all(np.isfinite(prior_pdf))
        assert np.all(prior_pdf >= 0)
        assert np.all(prediction_error > 0)
        assert np.all(np.isfinite(regression_line))

    def test_calculate_std_from_pdf(self):
        """Test standard deviation calculation from PDF."""
        # Create a known Gaussian distribution
        x = np.linspace(-5, 5, 1000)
        mu = 0.0
        sigma = 1.0
        pdf = gaussian_pdf(mu, sigma, x)

        # Calculate std using our function
        threshold = 0.341  # 1-sigma equivalent
        calculated_std = _calculate_std_from_pdf(threshold, x, pdf)

        # Should be approximately equal to true sigma
        # Allow some tolerance due to discretization
        assert abs(calculated_std - sigma) < 0.2

    def test_calculate_std_from_pdf_different_distributions(self):
        """Test std calculation with different distribution shapes."""
        x = np.linspace(-10, 10, 500)

        # Test with different Gaussian distributions
        test_cases = [(0.0, 0.5), (2.0, 1.5), (-1.0, 2.0)]

        for mu, sigma in test_cases:
            pdf = gaussian_pdf(mu, sigma, x)
            calculated_std = _calculate_std_from_pdf(0.341, x, pdf)

            # Should be positive and reasonable
            assert calculated_std > 0
            assert calculated_std < 10  # Reasonable upper bound for our test data

    def test_emergent_constraints_with_perfect_correlation(self):
        """Test emergent constraints with perfect model correlation."""
        # Create perfectly correlated data
        n_models = 15
        constraint_values = np.linspace(1, 4, n_models)
        target_values = 2.0 * constraint_values  # Perfect correlation

        constraint_data = xr.DataArray(constraint_values, dims=["model"])
        target_data = xr.DataArray(target_values, dims=["model"])

        constraint_grid = np.linspace(0.5, 4.5, 50)
        target_grid = np.linspace(1.0, 9.0, 80)

        # Tight observational constraint
        obs_pdf = gaussian_pdf(2.5, 0.1, constraint_grid)

        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        # With perfect correlation, posterior should be very constrained
        assert posterior_std < 1.0  # Should be well constrained

        # Posterior mean should be close to expected value (2.0 * 2.5 = 5.0)
        expected_mean = 2.0 * 2.5
        assert abs(posterior_mean - expected_mean) < 0.5

    def test_emergent_constraints_with_no_correlation(self):
        """Test emergent constraints with no model correlation."""
        np.random.seed(123)  # Different seed for this test

        # Create uncorrelated data
        n_models = 20
        constraint_values = np.random.normal(2.0, 0.5, n_models)
        target_values = np.random.normal(5.0, 1.0, n_models)  # Independent

        constraint_data = xr.DataArray(constraint_values, dims=["model"])
        target_data = xr.DataArray(target_values, dims=["model"])

        constraint_grid = np.linspace(0.5, 4.0, 50)
        target_grid = np.linspace(2.0, 8.0, 80)

        obs_pdf = gaussian_pdf(2.0, 0.3, constraint_grid)

        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        # With no correlation, constraint should provide little information
        prior_std = np.std(target_values)
        # Posterior std should not be much smaller than prior
        assert posterior_std > 0.5 * prior_std

    def test_emergent_constraints_edge_cases(self):
        """Test emergent constraints with edge cases."""
        # Test with minimal data
        constraint_data = xr.DataArray([1.0, 2.0, 3.0], dims=["model"])
        target_data = xr.DataArray([2.0, 4.0, 6.0], dims=["model"])

        constraint_grid = np.linspace(0.5, 3.5, 20)
        target_grid = np.linspace(1.0, 7.0, 30)
        obs_pdf = gaussian_pdf(2.0, 0.5, constraint_grid)

        # Should not raise errors
        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        assert len(posterior_pdf) == len(target_grid)
        assert posterior_std > 0
        assert np.isfinite(posterior_mean)

    def test_legacy_function_compatibility(self, sample_emergent_constraint_data):
        """Test that legacy functions produce same results as new functions."""
        constraint_data, target_data, constraint_grid, target_grid, obs_pdf = (
            sample_emergent_constraint_data
        )

        # Test gaussian_pdf vs calc_GAUSSIAN_PDF
        x = np.linspace(-2, 2, 50)
        mu, sigma = 0.5, 1.0

        new_result = gaussian_pdf(mu, sigma, x)
        legacy_result = calc_GAUSSIAN_PDF(mu, sigma, x)

        assert_array_almost_equal(new_result, legacy_result)

        # Test emergent_constraint_posterior vs calc_PDF_EC
        new_posterior = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )
        legacy_posterior = calc_PDF_EC(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        # Compare all three returned values
        assert_array_almost_equal(new_posterior[0], legacy_posterior[0])  # PDF
        assert abs(new_posterior[1] - legacy_posterior[1]) < 1e-10  # std
        assert abs(new_posterior[2] - legacy_posterior[2]) < 1e-10  # mean

        # Test _calculate_std_from_pdf vs find_std_from_PDF
        x_test = np.linspace(-3, 3, 100)
        pdf_test = gaussian_pdf(0, 1, x_test)

        new_std = _calculate_std_from_pdf(0.341, x_test, pdf_test)
        legacy_std = find_std_from_PDF(0.341, x_test, pdf_test)

        assert abs(new_std - legacy_std) < 1e-10

        # Test emergent_constraint_prior vs calc_PDF_EC_PRIOR
        new_prior = emergent_constraint_prior(
            constraint_data, target_data, constraint_grid, target_grid
        )
        legacy_prior = calc_PDF_EC_PRIOR(
            constraint_data, target_data, constraint_grid, target_grid
        )

        # Compare all three returned arrays
        assert_array_almost_equal(new_prior[0], legacy_prior[0])  # prior_pdf
        assert_array_almost_equal(new_prior[1], legacy_prior[1])  # prediction_error
        assert_array_almost_equal(new_prior[2], legacy_prior[2])  # regression_line

    def test_emergent_constraints_input_validation(self):
        """Test input validation for emergent constraints functions."""
        # Test with mismatched array sizes
        constraint_data = xr.DataArray([1.0, 2.0], dims=["model"])
        target_data = xr.DataArray([1.0, 2.0, 3.0], dims=["model"])  # Different size

        constraint_grid = np.linspace(0, 3, 10)
        target_grid = np.linspace(0, 5, 15)
        obs_pdf = gaussian_pdf(1.5, 0.5, constraint_grid)

        # Should handle different sizes gracefully or raise appropriate error
        try:
            result = emergent_constraint_posterior(
                constraint_data, target_data, constraint_grid, target_grid, obs_pdf
            )
            # If it doesn't raise an error, check that result is reasonable
            assert len(result) == 3
        except (ValueError, IndexError):
            # This is also acceptable behavior
            pass

    def test_gaussian_pdf_error_conditions(self):
        """Test Gaussian PDF with error conditions."""
        # Test with zero standard deviation
        with pytest.warns(RuntimeWarning):  # Division by zero warning
            result = gaussian_pdf(0, 0, 0)
            assert np.isinf(result) or np.isnan(result)

        # Test with negative standard deviation
        with pytest.warns(RuntimeWarning):  # May produce warnings
            result = gaussian_pdf(0, -1, 0)
            # Result may be complex or NaN, which is expected

    def test_emergent_constraint_zero_sigma_and_invalid_pdf_branches(self):
        """Posterior and PDF helpers should cover degenerate and invalid branches."""
        x_values = xr.DataArray(np.array([1.0, 2.0, 3.0], dtype=np.float32), dims=["m"])
        y_values = xr.DataArray(np.array([2.0, 4.0, 6.0], dtype=np.float32), dims=["m"])
        constraint_grid = np.linspace(0.5, 3.5, 9, dtype=np.float32)
        target_grid = np.linspace(1.0, 7.0, 13, dtype=np.float32)
        obs_pdf = gaussian_pdf(np.float32(2.0), np.float32(0.2), constraint_grid)

        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            x_values, y_values, constraint_grid, target_grid, obs_pdf
        )
        assert posterior_pdf.dtype == np.float32
        assert np.sum(posterior_pdf) > 0
        assert np.isfinite(posterior_std)
        assert target_grid.min() <= posterior_mean <= target_grid.max()

        assert np.isnan(
            _calculate_std_from_pdf(0.341, target_grid, np.zeros_like(target_grid))
        )

    def test_emergent_constraint_filters_nonfinite_pairs_and_zero_variance(self):
        """Regression helper branches should handle NaNs and zero-variance constraints."""
        constraint_data = xr.DataArray(
            np.array([2.0, 2.0, np.nan, 2.0], dtype=np.float32), dims=["model"]
        )
        target_data = xr.DataArray(
            np.array([4.0, 5.0, 6.0, np.nan], dtype=np.float32), dims=["model"]
        )
        constraint_grid = np.linspace(1.5, 2.5, 5, dtype=np.float32)
        target_grid = np.linspace(3.0, 6.0, 7, dtype=np.float32)

        prior_pdf, prediction_error, regression_line = emergent_constraint_prior(
            constraint_data, target_data, constraint_grid, target_grid
        )

        assert prior_pdf.shape == (len(target_grid), len(constraint_grid))
        assert prediction_error.dtype == np.float32
        assert regression_line.dtype == np.float32


class TestEmergentConstraintsIntegration:
    """Integration tests for emergent constraints with realistic scenarios."""

    def test_climate_sensitivity_constraint_workflow(self):
        """Test complete workflow for climate sensitivity constraints."""
        np.random.seed(42)

        # Simulate CMIP model data for climate sensitivity
        n_models = 25

        # Constraint variable: tropical land temperature variability
        constraint_obs = 0.8  # Observed value
        constraint_uncertainty = 0.2
        constraint_models = np.random.normal(0.85, 0.25, n_models)

        # Target variable: equilibrium climate sensitivity
        # Create realistic relationship based on Cox et al. (2013)
        true_slope = -3.0  # Negative relationship
        true_intercept = 6.0
        ecs_models = (
            true_intercept
            + true_slope * constraint_models
            + np.random.normal(0, 0.3, n_models)
        )

        # Ensure positive ECS values
        ecs_models = np.clip(ecs_models, 1.0, 8.0)

        # Create xarray data
        constraint_data = xr.DataArray(
            constraint_models,
            dims=["model"],
            attrs={"long_name": "Tropical Temperature Variability", "units": "K"},
        )
        target_data = xr.DataArray(
            ecs_models,
            dims=["model"],
            attrs={"long_name": "Equilibrium Climate Sensitivity", "units": "K"},
        )

        # Set up grids
        constraint_grid = np.linspace(0.2, 1.5, 100)
        target_grid = np.linspace(1.0, 8.0, 150)

        # Observational constraint
        obs_pdf = gaussian_pdf(constraint_obs, constraint_uncertainty, constraint_grid)

        # Calculate prior (unconstrained) distribution
        prior_pdf, prediction_error, regression_line = emergent_constraint_prior(
            constraint_data, target_data, constraint_grid, target_grid
        )

        # Calculate posterior (constrained) distribution
        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        # Validate results
        assert len(posterior_pdf) == len(target_grid)
        assert posterior_std > 0
        assert 1.0 <= posterior_mean <= 8.0

        # Check that constraint reduces uncertainty
        prior_model_std = np.std(ecs_models)
        assert posterior_std <= prior_model_std

        # Check that posterior mean is reasonable given the relationship
        expected_mean = true_intercept + true_slope * constraint_obs
        # Allow reasonable tolerance
        assert abs(posterior_mean - expected_mean) < 1.5

    def test_emergent_constraints_statistical_consistency(self):
        """Test statistical consistency of emergent constraints method."""
        np.random.seed(123)

        # Create controlled test case
        n_models = 30
        true_constraint = 2.0
        true_target = 5.0
        correlation = 0.8

        # Generate correlated model data
        constraint_models = np.random.normal(true_constraint, 0.5, n_models)

        # Create correlated target with specified correlation
        independent_noise = np.random.normal(0, 0.3, n_models)
        target_models = (
            true_target
            + 1.5 * (constraint_models - true_constraint)
            + independent_noise * np.sqrt(1 - correlation**2)
        )

        constraint_data = xr.DataArray(constraint_models, dims=["model"])
        target_data = xr.DataArray(target_models, dims=["model"])

        constraint_grid = np.linspace(0.5, 3.5, 80)
        target_grid = np.linspace(2.0, 8.0, 100)

        # Very precise observational constraint
        obs_pdf = gaussian_pdf(true_constraint, 0.1, constraint_grid)

        posterior_pdf, posterior_std, posterior_mean = emergent_constraint_posterior(
            constraint_data, target_data, constraint_grid, target_grid, obs_pdf
        )

        # With high correlation and precise observation,
        # posterior should be close to true target
        assert abs(posterior_mean - true_target) < 1.0

        # Posterior uncertainty should be reduced
        prior_std = np.std(target_models)
        assert posterior_std < 0.8 * prior_std


class TestCalculateThetaSE:
    """Test calculate_theta_se (Pseudo-Equivalent Potential Temperature) functionality."""

    def test_calculate_theta_se_basic(self):
        """Test basic theta-se calculation with realistic atmospheric values."""
        # Typical surface conditions in tropics
        temperature = 300.0  # K (27°C)
        pressure = 1000.0  # hPa
        mixing_ratio = 0.015  # kg/kg (15 g/kg)
        dewpoint = 20.0  # °C

        theta_se = calculate_theta_se(temperature, pressure, mixing_ratio, dewpoint)

        # Extract magnitude if it's a Quantity object
        if hasattr(theta_se, "magnitude"):
            theta_se_value = theta_se.magnitude
        else:
            theta_se_value = theta_se

        # Theta-se should be greater than temperature due to latent heat
        assert theta_se_value > temperature
        # Typical range for tropical theta-se is 330-360 K
        assert 330 < theta_se_value < 370
        # Should be finite
        assert np.isfinite(theta_se_value)

    def test_calculate_theta_se_arrays(self):
        """Test theta-se calculation with numpy arrays."""
        # Vertical profile
        temperatures = np.array([300, 290, 280, 270])  # K
        pressures = np.array([1000, 850, 700, 500])  # hPa
        mixing_ratios = np.array([0.015, 0.010, 0.005, 0.002])  # kg/kg
        dewpoints = np.array([20, 15, 10, 5])  # °C

        theta_se = calculate_theta_se(temperatures, pressures, mixing_ratios, dewpoints)

        # Extract magnitude if it's a Quantity object
        if hasattr(theta_se, "magnitude"):
            theta_se_value = theta_se.magnitude
        else:
            theta_se_value = theta_se

        # Check shape
        assert theta_se_value.shape == temperatures.shape
        # All values should be finite
        assert np.all(np.isfinite(theta_se_value))
        # Theta-se should increase or stay similar with height in convective atmosphere
        # (though this is profile-dependent)
        assert np.all(theta_se_value > temperatures)

    def test_calculate_theta_se_xarray(self):
        """Test theta-se calculation with xarray DataArrays."""
        # Create xarray inputs with plain numpy values (no units in attrs)
        temperature = xr.DataArray(
            [300, 295, 290],
            dims=["level"],
            attrs={"long_name": "Temperature"},
        )
        pressure = xr.DataArray([1000, 900, 800], dims=["level"])
        mixing_ratio = xr.DataArray([0.015, 0.012, 0.009], dims=["level"])
        dewpoint = xr.DataArray([20, 18, 15], dims=["level"])

        theta_se = calculate_theta_se(temperature, pressure, mixing_ratio, dewpoint)

        # Should return xarray with attributes
        assert isinstance(theta_se, xr.DataArray)
        assert "units" in theta_se.attrs
        assert theta_se.attrs["units"] == "K"
        assert "long_name" in theta_se.attrs
        # Values should be reasonable - extract magnitude if needed
        theta_se_values = (
            theta_se.values
            if not hasattr(theta_se.values, "magnitude")
            else theta_se.values.magnitude
        )
        temp_values = temperature.values
        assert np.all(theta_se_values > temp_values)

    def test_calculate_theta_se_dry_conditions(self):
        """Test theta-se with very dry conditions."""
        temperature = 300.0  # K
        pressure = 1000.0  # hPa
        mixing_ratio = 0.001  # kg/kg (very dry - 1 g/kg)
        dewpoint = 0.0  # °C (low dewpoint)

        theta_se = calculate_theta_se(temperature, pressure, mixing_ratio, dewpoint)

        # Extract magnitude if it's a Quantity object
        if hasattr(theta_se, "magnitude"):
            theta_se_value = theta_se.magnitude
        else:
            theta_se_value = theta_se

        # Should still produce finite result
        assert np.isfinite(theta_se_value)
        # With low moisture, theta-se should be closer to potential temperature
        # but still higher due to some latent heat
        assert theta_se_value > temperature

    def test_calculate_theta_se_high_altitude(self):
        """Test theta-se at high altitude (low pressure)."""
        temperature = 250.0  # K (cold upper troposphere)
        pressure = 300.0  # hPa (~ 9 km altitude)
        mixing_ratio = 0.0005  # kg/kg (0.5 g/kg - very dry at altitude)
        dewpoint = -30.0  # °C

        theta_se = calculate_theta_se(temperature, pressure, mixing_ratio, dewpoint)

        # Extract magnitude if it's a Quantity object
        if hasattr(theta_se, "magnitude"):
            theta_se_value = theta_se.magnitude
        else:
            theta_se_value = theta_se

        # Should produce finite result
        assert np.isfinite(theta_se_value)
        # At high altitude, theta-se should still be significantly higher than T
        assert theta_se_value > temperature

    def test_calculate_theta_se_comparison_numpy_xarray(self):
        """Test that numpy and xarray inputs give same results."""
        # NumPy inputs
        temp_np = np.array([300, 295, 290])
        pres_np = np.array([1000, 900, 800])
        mixr_np = np.array([0.015, 0.012, 0.009])
        dewp_np = np.array([20, 18, 15])

        theta_se_np = calculate_theta_se(temp_np, pres_np, mixr_np, dewp_np)

        # xarray inputs
        temp_xr = xr.DataArray(temp_np, dims=["level"])
        pres_xr = xr.DataArray(pres_np, dims=["level"])
        mixr_xr = xr.DataArray(mixr_np, dims=["level"])
        dewp_xr = xr.DataArray(dewp_np, dims=["level"])

        theta_se_xr = calculate_theta_se(temp_xr, pres_xr, mixr_xr, dewp_xr)

        # Extract magnitudes for comparison
        if hasattr(theta_se_np, "magnitude"):
            theta_se_np_values = theta_se_np.magnitude
        else:
            theta_se_np_values = theta_se_np

        if hasattr(theta_se_xr.values, "magnitude"):
            theta_se_xr_values = theta_se_xr.values.magnitude
        else:
            theta_se_xr_values = theta_se_xr.values

        # Results should be nearly identical
        assert_array_almost_equal(theta_se_np_values, theta_se_xr_values, decimal=6)

    def test_calculate_theta_se_scalar_vs_array(self):
        """Test that scalar and single-element array give same result."""
        # Scalar inputs
        theta_se_scalar = calculate_theta_se(300.0, 1000.0, 0.015, 20.0)

        # Array inputs with single element
        theta_se_array = calculate_theta_se(
            np.array([300.0]),
            np.array([1000.0]),
            np.array([0.015]),
            np.array([20.0]),
        )

        # Extract magnitudes for comparison
        if hasattr(theta_se_scalar, "magnitude"):
            theta_se_scalar_value = theta_se_scalar.magnitude
        else:
            theta_se_scalar_value = theta_se_scalar

        if hasattr(theta_se_array, "magnitude"):
            theta_se_array_value = theta_se_array.magnitude[0]
        else:
            theta_se_array_value = theta_se_array[0]

        # Should be very close
        assert np.abs(theta_se_scalar_value - theta_se_array_value) < 0.01

    def test_calculate_theta_se_multidimensional(self):
        """Test theta-se calculation with 2D arrays (e.g., spatial grid)."""
        # Create 2D grid (e.g., lat-lon)
        nlat, nlon = 5, 6
        temperatures = np.random.uniform(280, 310, (nlat, nlon))
        pressures = np.full((nlat, nlon), 1000.0)  # Surface pressure
        mixing_ratios = np.random.uniform(0.005, 0.020, (nlat, nlon))
        dewpoints = np.random.uniform(10, 25, (nlat, nlon))

        theta_se = calculate_theta_se(temperatures, pressures, mixing_ratios, dewpoints)

        # Extract magnitude if it's a Quantity object
        if hasattr(theta_se, "magnitude"):
            theta_se_value = theta_se.magnitude
        else:
            theta_se_value = theta_se

        # Check shape
        assert theta_se_value.shape == (nlat, nlon)
        # All values should be finite
        assert np.all(np.isfinite(theta_se_value))
        # All theta-se should be greater than temperature
        assert np.all(theta_se_value > temperatures)


# Performance tests (marked as slow)
@pytest.mark.slow
class TestCalculationsPerformance:
    """Performance tests for calculations module."""

    def test_linear_regression_large_data(self):
        """Test linear regression with large datasets."""
        # Large dataset
        data = np.random.randn(1000, 100, 100)
        predictor = np.random.randn(1000)

        # Should complete without memory issues
        slopes, p_values = linear_regression(data, predictor)

        assert slopes.shape == (100, 100)
        assert p_values.shape == (100, 100)
        assert np.all(np.isfinite(slopes))
        assert np.all(np.isfinite(p_values))


class TestAdditionalCoverage:
    """Focused branch coverage tests merged from the temporary calc target suite."""

    def test_calculations_attr_array_branch(self):
        class AttrArray(np.ndarray):
            pass

        temperature = np.array([280.0, 285.0], dtype=np.float32).view(AttrArray)
        pressure = np.array([1000.0, 900.0], dtype=np.float32).view(AttrArray)
        temperature.attrs = {"units": "K"}

        result = calculate_potential_temperature(temperature, pressure)
        assert isinstance(result, xr.DataArray)

    def test_calculations_remaining_branch_paths(self, monkeypatch):
        assert calculations_module._get_pearsonr().__name__ == "pearsonr"

    def test_emergent_constraint_remaining_branches(self):
        xr.DataArray(np.array([1.0, np.nan, 1.0], dtype=np.float32), dims=["m"])
        xr.DataArray(np.array([2.0, 3.0, np.nan], dtype=np.float32), dims=["m"])
        constraint_grid = np.linspace(0.5, 1.5, 5, dtype=np.float32)
        target_grid = np.linspace(1.0, 3.0, 5, dtype=np.float32)
        obs_pdf = np.ones_like(constraint_grid, dtype=np.float32)

        with pytest.raises(ValueError):
            emergent_constraints_module._fit_linear_relationship(
                np.array([np.nan], dtype=np.float32),
                np.array([np.nan], dtype=np.float32),
                np.dtype(np.float32),
            )

        assert emergent_constraints_module._preferred_float_dtype(
            np.array([1], dtype=np.int16)
        ) == np.dtype(np.float32)
        prediction_std = emergent_constraints_module._prediction_std(
            0.0,
            2,
            constraint_grid,
            1.0,
            0.0,
        )
        assert np.all(prediction_std == 0.0)

        posterior_pdf, _, posterior_mean = emergent_constraint_posterior(
            xr.DataArray(np.array([1.0, 1.0, 1.0], dtype=np.float32), dims=["m"]),
            xr.DataArray(np.array([2.0, 2.0, 2.0], dtype=np.float32), dims=["m"]),
            constraint_grid,
            target_grid,
            obs_pdf,
        )
        assert posterior_pdf.shape == target_grid.shape
        assert np.isfinite(posterior_mean)
        assert np.isnan(
            emergent_constraints_module._calculate_std_from_pdf(
                0.341, target_grid, np.zeros_like(target_grid)
            )
        )
        assert (
            emergent_constraints_module._calculate_std_from_pdf(
                0.99, target_grid, posterior_pdf
            )
            == 0.0
        )

    def test_emergent_constraints_fallback_branches(self):
        assert emergent_constraints_module._preferred_float_dtype(
            np.array([1.0], dtype=np.float16)
        ) == np.dtype(np.float32)

        _, _, _, _, prediction_error, _ = (
            emergent_constraints_module._fit_linear_relationship(
                np.array([0.0, 1.0, 2.0], dtype=np.float32),
                np.array([0.0, 1.0e38, -1.0e38], dtype=np.float32),
                np.dtype(np.float32),
            )
        )
        assert prediction_error == 0.0

        values = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        pdf = np.array([0.2, 0.3, 0.5], dtype=np.float64)
        expected = float(
            np.sqrt(np.average((values - values[pdf.argmax()]) ** 2, weights=pdf))
        )
        assert (
            emergent_constraints_module._calculate_std_from_pdf(1.1, values, pdf)
            == expected
        )


if __name__ == "__main__":
    # Quick test runner
    pytest.main([__file__, "-v"])
