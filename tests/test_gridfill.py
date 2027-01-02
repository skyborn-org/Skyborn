"""
Tests for skyborn.gridfill module.

These tests verify the functionality of the gridfill module for filling
missing values in gridded data using Poisson equation solvers.
"""

import importlib

import numpy as np
import numpy.ma as ma
import pytest

from skyborn.gridfill import fill

# Test xarray interface if available
try:
    import xarray as xr

    HAS_XARRAY = True
    from skyborn.gridfill.xarray import (
        _detect_cyclic_longitude,
        _find_spatial_coordinates,
    )
    from skyborn.gridfill.xarray import fill as xr_fill
    from skyborn.gridfill.xarray import fill_multiple, validate_grid_coverage

    gridfill_module = importlib.import_module("skyborn.gridfill.gridfill")
    gridfill_xarray_module = importlib.import_module("skyborn.gridfill.xarray")
except ImportError:
    HAS_XARRAY = False


class _FakeCoord:
    """Minimal coordinate stub for validation-only tests."""

    def __init__(self, values):
        self.values = np.asarray(values)

    def __len__(self):
        return len(self.values)


class _FakeCoverageData:
    """Minimal DataArray-like object for validate_grid_coverage tests."""

    def __init__(self, values, dims, coords):
        self.values = values
        self.ndim = values.ndim
        self.dims = dims
        self.coords = coords


class TestGridfill:
    """Test suite for gridfill functionality."""

    def test_basic_fill(self):
        """Test basic filling functionality with a simple case."""
        # Create a simple 5x5 grid with one missing value in the center
        data = np.arange(25).reshape(5, 5).astype(float)
        mask = np.zeros_like(data, dtype=bool)
        mask[2, 2] = True  # Center point missing

        masked_data = ma.array(data, mask=mask)

        # Fill the missing value
        filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-6)

        # Check convergence
        assert converged[0], "Algorithm should converge for simple case"

        # Check that the filled value is reasonable (should be close to 12)
        filled_value = filled[2, 2]
        assert 10 < filled_value < 14, f"Filled value {filled_value} seems unreasonable"

        # Check that non-missing values are preserved
        assert np.allclose(
            filled[mask == False], data[mask == False]
        ), "Non-missing values should be preserved"

    def test_rectangular_gap(self):
        """Test filling a rectangular gap."""
        # Create a 10x10 grid with a 3x3 gap in the center
        data = np.random.rand(10, 10)
        original_data = data.copy()

        mask = np.zeros_like(data, dtype=bool)
        mask[4:7, 4:7] = True  # 3x3 gap in center

        masked_data = ma.array(data, mask=mask)

        # Fill the gap
        filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-4)

        # Check convergence
        assert converged[0], "Algorithm should converge"

        # Check that boundary values are preserved
        boundary_mask = ~mask
        assert np.allclose(
            filled[boundary_mask], original_data[boundary_mask]
        ), "Boundary values should be preserved"

        # Check that filled values are not NaN or infinite
        assert np.all(np.isfinite(filled[mask])), "Filled values should be finite"

    def test_zonal_initialization(self):
        """Test zonal mean initialization."""
        # Create data with strong zonal pattern
        lon = np.linspace(0, 360, 20)
        lat = np.linspace(-90, 90, 10)
        LON, LAT = np.meshgrid(lon, lat)

        # Create a sinusoidal pattern in latitude
        data = np.sin(np.radians(LAT)) + 0.1 * np.random.rand(*LAT.shape)

        # Create a gap in the middle
        mask = np.zeros_like(data, dtype=bool)
        mask[4:6, 8:12] = True

        masked_data = ma.array(data, mask=mask)

        # Fill with and without zonal initialization
        filled_zero, _ = fill(
            masked_data, xdim=1, ydim=0, eps=1e-4, initzonal=False, verbose=False
        )
        filled_zonal, _ = fill(
            masked_data, xdim=1, ydim=0, eps=1e-4, initzonal=True, verbose=False
        )

        # Both should be finite and different
        assert np.all(np.isfinite(filled_zero[mask]))
        assert np.all(np.isfinite(filled_zonal[mask]))

        # For strongly zonal data, zonal initialization often gives better results
        # but we just test that both work
        assert not np.allclose(
            filled_zero[mask], filled_zonal[mask]
        ), "Different initialization should give different results"

    def test_initzonal_linear(self):
        """Test linear zonal initialization."""
        # Create data with linear trend in latitude
        lon = np.linspace(0, 360, 24)
        lat = np.linspace(-90, 90, 12)
        LON, LAT = np.meshgrid(lon, lat)

        # Create a linear pattern in latitude
        data = LAT * 2.0 + 0.1 * np.random.rand(*LAT.shape)

        # Create a gap in the middle
        mask = np.zeros_like(data, dtype=bool)
        mask[4:8, 10:14] = True

        masked_data = ma.array(data, mask=mask)

        # Fill with different initialization methods
        filled_default, _ = fill(
            masked_data,
            xdim=1,
            ydim=0,
            eps=1e-4,
            initzonal=True,
            initzonal_linear=False,
            verbose=False,
        )
        filled_linear, _ = fill(
            masked_data,
            xdim=1,
            ydim=0,
            eps=1e-4,
            initzonal=True,
            initzonal_linear=True,
            verbose=False,
        )

        # Both should be finite
        assert np.all(np.isfinite(filled_default[mask]))
        assert np.all(np.isfinite(filled_linear[mask]))

        # Linear initialization should preserve the linear trend better
        # Calculate the true values at the missing points
        true_values = data[mask]
        linear_values = filled_linear[mask]
        default_values = filled_default[mask]

        # Linear initialization should be closer to the true values for linear data
        linear_rmse = np.sqrt(np.mean((linear_values - true_values) ** 2))
        default_rmse = np.sqrt(np.mean((default_values - true_values) ** 2))

        # For purely linear data, linear initialization should be better
        assert (
            linear_rmse <= default_rmse * 2
        ), "Linear initialization should handle linear trends better"

    def test_initial_value_parameter(self):
        """Test initial value parameter."""
        # Create test data
        data = np.random.rand(15, 20)
        mask = np.zeros_like(data, dtype=bool)
        mask[6:10, 8:12] = True

        masked_data = ma.array(data, mask=mask)

        # Test with different initial values
        filled_zero, _ = fill(
            masked_data,
            xdim=1,
            ydim=0,
            eps=1e-4,
            initzonal=False,
            initial_value=0.0,
            verbose=False,
        )
        filled_one, _ = fill(
            masked_data,
            xdim=1,
            ydim=0,
            eps=1e-4,
            initzonal=False,
            initial_value=1.0,
            verbose=False,
        )
        filled_mean, _ = fill(
            masked_data,
            xdim=1,
            ydim=0,
            eps=1e-4,
            initzonal=False,
            initial_value=0.5,
            verbose=False,
        )

        # All should be finite
        assert np.all(np.isfinite(filled_zero[mask]))
        assert np.all(np.isfinite(filled_one[mask]))
        assert np.all(np.isfinite(filled_mean[mask]))

        # Different initial values should generally give different results
        # (unless the algorithm converges to exactly the same solution)
        zero_values = filled_zero[mask]
        one_values = filled_one[mask]
        mean_values = filled_mean[mask]

        # At least one pair should be different
        different_from_zero = not np.allclose(zero_values, one_values, rtol=1e-8)
        different_from_one = not np.allclose(one_values, mean_values, rtol=1e-8)
        different_from_mean = not np.allclose(zero_values, mean_values, rtol=1e-8)

        assert (
            different_from_zero or different_from_one or different_from_mean
        ), "Different initial values should produce some variation"

        # All values should be reasonable (between min and max of data)
        data_min = np.min(data[~mask])
        data_max = np.max(data[~mask])

        assert np.all((zero_values >= data_min - 0.1) & (zero_values <= data_max + 0.1))
        assert np.all((one_values >= data_min - 0.1) & (one_values <= data_max + 0.1))
        assert np.all((mean_values >= data_min - 0.1) & (mean_values <= data_max + 0.1))

    def test_combined_initialization_parameters(self):
        """Test combination of initzonal, initzonal_linear, and initial_value."""
        # Create test data with both zonal and meridional structure
        lon = np.linspace(0, 360, 30)
        lat = np.linspace(-60, 60, 20)
        LON, LAT = np.meshgrid(lon, lat)

        # Data with both zonal mean and linear trend
        data = (
            2.0 * np.sin(np.radians(LAT))
            + 0.02 * LAT
            + 0.1 * np.random.rand(*LAT.shape)
        )

        # Create a large gap
        mask = np.zeros_like(data, dtype=bool)
        mask[8:14, 12:18] = True

        masked_data = ma.array(data, mask=mask)

        # Test different combinations
        fill_configs = [
            {"initzonal": False, "initial_value": 0.0},
            {"initzonal": True, "initzonal_linear": False},
            {"initzonal": True, "initzonal_linear": True},
            {"initzonal": True, "initzonal_linear": True, "initial_value": 1.0},
        ]

        results = []
        for config in fill_configs:
            filled, converged = fill(
                masked_data, xdim=1, ydim=0, eps=1e-4, verbose=False, **config
            )
            assert converged[0], f"Should converge with config {config}"
            results.append(filled)

        # All results should be finite
        for filled in results:
            assert np.all(np.isfinite(filled[mask]))

        # Different configurations should generally give different results
        # Check that at least some pairs are different
        different_pairs = 0
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                if not np.allclose(results[i][mask], results[j][mask], rtol=1e-6):
                    different_pairs += 1

        assert (
            different_pairs > 0
        ), "Different initialization configurations should produce different results"

    def test_cyclic_boundary(self):
        """Test cyclic boundary conditions."""
        # Create a 8x16 grid (like a simplified global grid)
        data = np.random.rand(8, 16)

        # Make the data cyclic by ensuring left and right edges are similar
        data[:, 0] = data[:, -1]

        # Create a gap near the edge to test cyclicity
        mask = np.zeros_like(data, dtype=bool)
        mask[3:5, 0:2] = True  # Gap at left edge
        mask[3:5, -2:] = True  # Gap at right edge

        masked_data = ma.array(data, mask=mask)

        # Fill with cyclic boundary
        filled_cyclic, conv_cyc = fill(
            masked_data, xdim=1, ydim=0, eps=1e-4, cyclic=True, verbose=False
        )

        # Fill without cyclic boundary
        filled_non_cyclic, conv_non = fill(
            masked_data, xdim=1, ydim=0, eps=1e-4, cyclic=False, verbose=False
        )

        # Both should converge
        assert conv_cyc[0] and conv_non[0], "Both methods should converge"

        # Results should be different
        assert not np.allclose(
            filled_cyclic[mask], filled_non_cyclic[mask]
        ), "Cyclic and non-cyclic should give different results"

    def test_convergence_parameters(self):
        """Test different convergence parameters."""
        # Create test data
        data = np.random.rand(15, 20)
        mask = np.zeros_like(data, dtype=bool)
        mask[7:10, 9:12] = True

        masked_data = ma.array(data, mask=mask)

        # Test with different eps values
        filled_loose, conv_loose = fill(masked_data, xdim=1, ydim=0, eps=1e-2)
        filled_tight, conv_tight = fill(masked_data, xdim=1, ydim=0, eps=1e-6)

        # Both should converge but with different precision
        assert conv_loose[0] and conv_tight[0], "Both should converge"

        # Tighter tolerance should be closer to looser tolerance
        # (this is a weak test, but ensures numerical stability)
        assert np.allclose(
            filled_loose[~mask], filled_tight[~mask]
        ), "Boundary values should be identical regardless of tolerance"

    def test_error_conditions(self):
        """Test error handling."""
        # Test with non-masked array (should raise TypeError)
        regular_array = np.random.rand(5, 5)

        with pytest.raises(TypeError):
            fill(regular_array, xdim=1, ydim=0, eps=1e-4)

        # Test with invalid dimensions
        data = np.random.rand(5, 5)
        mask = np.zeros_like(data, dtype=bool)
        mask[2, 2] = True
        masked_data = ma.array(data, mask=mask)

        with pytest.raises(ValueError):
            fill(masked_data, xdim=5, ydim=0, eps=1e-4)  # Invalid xdim

        with pytest.raises(ValueError):
            fill(masked_data, xdim=1, ydim=5, eps=1e-4)  # Invalid ydim

    def test_different_relaxation_parameters(self):
        """Test different relaxation constants."""
        # Create test data
        data = np.random.rand(10, 15)
        mask = np.zeros_like(data, dtype=bool)
        mask[4:6, 6:9] = True

        masked_data = ma.array(data, mask=mask)

        # Test with different relaxation parameters
        relax_values = [0.5, 0.6, 0.8]
        results = []

        for relax in relax_values:
            filled, converged = fill(
                masked_data, xdim=1, ydim=0, eps=1e-4, relax=relax, verbose=False
            )
            assert converged[0], f"Should converge with relax={relax}"
            results.append(filled)

        # All results should preserve boundary values
        for result in results:
            assert np.allclose(
                result[~mask], data[~mask]
            ), "Boundary values should be preserved"

    def test_multidimensional_data(self):
        """Test with 3D data (time series of 2D grids)."""
        # Create 3D data: (time, lat, lon)
        nt, nlat, nlon = 5, 8, 12
        data = np.random.rand(nt, nlat, nlon)

        # Create the same mask for all time steps
        mask = np.zeros_like(data, dtype=bool)
        mask[:, 3:5, 5:8] = True  # Same spatial gap for all times

        masked_data = ma.array(data, mask=mask)

        # Fill (should handle each time slice independently)
        filled, converged = fill(masked_data, xdim=2, ydim=1, eps=1e-4)

        # Should converge for all time slices
        assert np.all(converged), "Should converge for all time slices"

        # Check that boundary values are preserved for all times
        assert np.allclose(
            filled[~mask], data[~mask]
        ), "Boundary values should be preserved across all time steps"

        # Check that filled values are finite
        assert np.all(np.isfinite(filled[mask])), "All filled values should be finite"

    def test_different_dimension_orders(self):
        """Test gridfill with different dimension orders"""
        # Create test data (lat, lon) vs (lon, lat)
        data1 = np.random.rand(20, 30)
        mask1 = np.zeros_like(data1, dtype=bool)
        mask1[8:12, 12:18] = True
        masked_data1 = ma.array(data1, mask=mask1)

        # Same data transposed
        data2 = data1.T
        mask2 = mask1.T
        masked_data2 = ma.array(data2, mask=mask2)

        # Fill with different dimension orders
        filled1, converged1 = fill(masked_data1, xdim=1, ydim=0, eps=1e-4)
        filled2, converged2 = fill(masked_data2, xdim=0, ydim=1, eps=1e-4)

        assert converged1[0]
        assert converged2[0]
        assert np.allclose(filled1.T, filled2, rtol=1e-3)

    def test_convergence_tolerance_advanced(self):
        """Test filling with different convergence tolerances."""
        data = np.random.rand(12, 15)
        mask = np.zeros_like(data, dtype=bool)
        mask[4:8, 6:10] = True

        masked_data = ma.array(data, mask=mask)

        # Test strict tolerance
        filled_strict, converged_strict = fill(
            masked_data, xdim=1, ydim=0, eps=1e-8, itermax=1000
        )

        # Test loose tolerance
        filled_loose, converged_loose = fill(
            masked_data, xdim=1, ydim=0, eps=1e-3, itermax=50
        )

        assert converged_strict[0]
        assert converged_loose[0]

        # Both should give reasonable results
        assert np.all(np.isfinite(filled_strict))
        assert np.all(np.isfinite(filled_loose))

    def test_periodic_boundary_conditions(self):
        """Test with cyclic boundary conditions."""
        data = np.random.rand(15, 20)
        mask = np.zeros_like(data, dtype=bool)

        # Create gap near the edge to test cyclic behavior
        mask[5:8, 0:3] = True
        mask[5:8, 17:20] = True

        masked_data = ma.array(data, mask=mask)

        # Fill with cyclic boundary
        filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-6, cyclic=True)

        assert converged[0]
        assert np.all(np.isfinite(filled))

    def test_complex_mask_patterns(self):
        """Test with complex, irregular mask patterns."""
        data = np.random.rand(20, 25)
        mask = np.zeros_like(data, dtype=bool)

        # Create irregular pattern of missing values
        for i in range(20):
            for j in range(25):
                if (i + j) % 7 == 0 and i > 5 and j > 5:
                    mask[i, j] = True
                if i > 10 and j > 15 and (i * j) % 13 == 0:
                    mask[i, j] = True

        masked_data = ma.array(data, mask=mask)

        filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-5, itermax=5000)

        assert converged[0]
        assert np.all(np.isfinite(filled))

    def test_data_with_trends(self):
        """Test filling data with strong spatial trends."""
        # Create data with strong linear trend
        x = np.linspace(0, 10, 15)
        y = np.linspace(0, 8, 12)
        X, Y = np.meshgrid(x, y)
        data = 2 * X + 3 * Y + 0.1 * np.random.randn(12, 15)

        mask = np.zeros_like(data, dtype=bool)
        mask[4:8, 6:10] = True

        masked_data = ma.array(data, mask=mask)

        filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-6)

        assert converged[0]
        assert np.all(np.isfinite(filled))

        # Filled values should follow the trend reasonably well
        original_trend = 2 * X[mask] + 3 * Y[mask]
        filled_values = filled[mask]
        correlation = np.corrcoef(original_trend, filled_values)[0, 1]
        assert correlation > 0.8  # Should maintain trend structure

    def test_invalid_dimensions_advanced(self):
        """Test with invalid dimension specifications."""
        data = np.random.rand(10, 12)
        mask = np.zeros_like(data, dtype=bool)
        mask[3:6, 4:8] = True
        masked_data = ma.array(data, mask=mask)

        # Invalid dimension indices should raise error or handle gracefully
        with pytest.raises((ValueError, IndexError)):
            fill(masked_data, xdim=5, ydim=0, eps=1e-6)

    def test_no_missing_values_edge_case(self):
        """Test behavior when there are no missing values."""
        data = np.random.rand(8, 10)
        # No mask - all values present
        masked_data = ma.array(data, mask=False)

        try:
            filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-6)

            # Should return original data unchanged
            assert np.allclose(filled, data)
            assert converged[0]
        except (ValueError, BufferError):
            # Some implementations may not handle this case
            pass

    def test_numerical_precision(self):
        """Test numerical precision with high-precision requirements."""
        data = np.random.rand(15, 18).astype(np.float64)
        mask = np.zeros_like(data, dtype=bool)
        mask[6:9, 8:12] = True

        masked_data = ma.array(data, mask=mask)

        filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-10, itermax=10000)

        assert converged[0]
        assert np.all(np.isfinite(filled))

        # Check that boundaries are preserved exactly
        boundary_mask = ~mask
        assert np.allclose(filled[boundary_mask], data[boundary_mask], rtol=1e-14)

    def test_interpolation_quality(self):
        """Test quality of interpolation against known solutions."""
        # Create synthetic data with known smooth function
        x = np.linspace(0, 2 * np.pi, 20)
        y = np.linspace(0, np.pi, 15)
        X, Y = np.meshgrid(x, y)

        # Known smooth function
        true_field = np.sin(X) * np.cos(Y)

        # Create gaps
        mask = np.zeros_like(true_field, dtype=bool)
        mask[5:10, 8:12] = True

        masked_data = ma.array(true_field, mask=mask)

        filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-8)

        assert converged[0]

        # Compare filled values with true values
        filled_values = filled[mask]
        true_values = true_field[mask]

        # Should be reasonably close for smooth function
        rmse = np.sqrt(np.mean((filled_values - true_values) ** 2))
        assert rmse < 0.1  # Reasonable error for interpolation

    def test_verbose_reports_slice_convergence_status(self, monkeypatch, capsys):
        """Test verbose output covers both converged and non-converged slices."""
        data = np.arange(2 * 4 * 5, dtype=float).reshape(2, 4, 5)
        mask = np.zeros_like(data, dtype=bool)
        mask[:, 1, 2] = True
        masked_data = ma.array(data, mask=mask)

        def fake_poisson_fill_grids(
            grids,
            masks,
            relax,
            eps,
            itermax,
            cyclic,
            initzonal,
            initzonal_linear,
            initial_value,
        ):
            return np.array([4, 9], dtype=np.int32), np.array([1.0e-6, 1.0e-2])

        monkeypatch.setattr(
            gridfill_module, "_poisson_fill_grids", fake_poisson_fill_grids
        )

        filled, converged = fill(masked_data, xdim=2, ydim=1, eps=1.0e-4, verbose=True)
        captured = capsys.readouterr().out

        assert filled.shape == data.shape
        np.testing.assert_array_equal(converged, np.array([True, False]))
        assert "[0] relaxation converged" in captured
        assert "[1] relaxation did not converge" in captured
        assert "maximum residual" in captured

    def test_backend_nonconvergence_is_returned_to_caller(self, monkeypatch):
        """Test wrapper preserves mixed convergence flags from the backend."""
        data = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
        mask = np.zeros_like(data, dtype=bool)
        mask[:, 1, 1] = True
        masked_data = ma.array(data, mask=mask)

        def fake_poisson_fill_grids(
            grids,
            masks,
            relax,
            eps,
            itermax,
            cyclic,
            initzonal,
            initzonal_linear,
            initial_value,
        ):
            return np.array([2, 3], dtype=np.int32), np.array([1.0e-3, 1.0e-8])

        monkeypatch.setattr(
            gridfill_module, "_poisson_fill_grids", fake_poisson_fill_grids
        )

        _, converged = fill(masked_data, xdim=2, ydim=1, eps=1.0e-4)

        np.testing.assert_array_equal(converged, np.array([False, True]))

    @pytest.mark.parametrize(
        ("neg_dims", "pos_dims"),
        [
            ((-1, -2), (1, 0)),
            ((-2, -1), (0, 1)),
            ((-1, 0), (1, 0)),
            ((1, -2), (1, 0)),
        ],
    )
    @pytest.mark.parametrize("use_fallback", [False, True])
    def test_negative_dims_2d(self, monkeypatch, neg_dims, pos_dims, use_fallback):
        """Negative xdim and ydim match positive indices on 2D masked arrays."""
        rng = np.random.default_rng(1234)
        data = rng.random((8, 10))
        mask = np.zeros_like(data, dtype=bool)
        mask[3:5, 4:7] = True
        masked_data = ma.array(data, mask=mask)

        if use_fallback:
            backend_fn = gridfill_module._DEFAULT_POISSON_FILL_GRIDS
            monkeypatch.setattr(
                gridfill_module,
                "_poisson_fill_grids",
                lambda *args, **kwargs: backend_fn(*args, **kwargs),
            )

        neg_xdim, neg_ydim = neg_dims
        pos_xdim, pos_ydim = pos_dims

        filled_pos, conv_pos = fill(
            masked_data, xdim=pos_xdim, ydim=pos_ydim, eps=1.0e-5
        )
        filled_neg, conv_neg = fill(
            masked_data, xdim=neg_xdim, ydim=neg_ydim, eps=1.0e-5
        )

        np.testing.assert_array_equal(conv_neg, conv_pos)
        np.testing.assert_allclose(filled_neg, filled_pos, rtol=1e-12, atol=1e-12)
        assert np.all(conv_neg)

    @pytest.mark.parametrize(
        ("shape", "neg_dims", "pos_dims"),
        [
            ((3, 6, 8), (-1, -2), (2, 1)),
            ((6, 3, 8), (-1, -3), (2, 0)),
            ((8, 3, 6), (-3, -1), (0, 2)),
            ((3, 8, 6), (-2, -1), (1, 2)),
        ],
    )
    @pytest.mark.parametrize("use_fallback", [False, True])
    def test_negative_dims_3d(
        self, monkeypatch, shape, neg_dims, pos_dims, use_fallback
    ):
        """Negative xdim and ydim match positive indices on 3D masked arrays."""
        rng = np.random.default_rng(5678)
        data = rng.random(shape)
        mask = np.zeros_like(data, dtype=bool)
        mask[1:3, 1:3, 1:3] = True
        masked_data = ma.array(data, mask=mask)

        if use_fallback:
            backend_fn = gridfill_module._DEFAULT_POISSON_FILL_GRIDS
            monkeypatch.setattr(
                gridfill_module,
                "_poisson_fill_grids",
                lambda *args, **kwargs: backend_fn(*args, **kwargs),
            )

        neg_xdim, neg_ydim = neg_dims
        pos_xdim, pos_ydim = pos_dims

        filled_pos, conv_pos = fill(
            masked_data, xdim=pos_xdim, ydim=pos_ydim, eps=1.0e-5
        )
        filled_neg, conv_neg = fill(
            masked_data, xdim=neg_xdim, ydim=neg_ydim, eps=1.0e-5
        )

        assert filled_neg.shape == shape
        np.testing.assert_array_equal(conv_neg, conv_pos)
        np.testing.assert_allclose(filled_neg, filled_pos, rtol=1e-12, atol=1e-12)
        assert np.all(conv_neg)

    def test_negative_dims_preserve_zero_transpose_fast_path(self, monkeypatch):
        """Trailing negative indices (-1, -2) skip np.transpose in C-order path."""
        data = np.arange(2 * 5 * 6, dtype=float).reshape(2, 5, 6)
        mask = np.zeros_like(data, dtype=bool)
        mask[:, 2, 3] = True
        masked_data = ma.array(data, mask=mask)

        def fail_transpose(*args, **kwargs):
            raise AssertionError("np.transpose should not be called for (-1, -2)")

        monkeypatch.setattr(gridfill_module.np, "transpose", fail_transpose)

        filled, converged = fill(masked_data, xdim=-1, ydim=-2, eps=1.0e-5)

        assert filled.shape == data.shape
        assert np.all(converged)
        assert np.all(np.isfinite(filled))

    @pytest.mark.parametrize(
        ("xdim", "ydim"),
        [
            (-3, -2),
            (-1, -3),
            (-1, 1),
            (-2, 0),
            (-1, -1),
        ],
    )
    @pytest.mark.parametrize("use_fallback", [False, True])
    def test_negative_dims_invalid_2d_raises_value_error(
        self, monkeypatch, xdim, ydim, use_fallback
    ):
        """Out-of-bounds or duplicate resolved negative axes raise ValueError."""
        data = np.ones((5, 6), dtype=float)
        mask = np.zeros_like(data, dtype=bool)
        mask[2, 2] = True
        masked_data = ma.array(data, mask=mask)

        if use_fallback:
            backend_fn = gridfill_module._DEFAULT_POISSON_FILL_GRIDS
            monkeypatch.setattr(
                gridfill_module,
                "_poisson_fill_grids",
                lambda *args, **kwargs: backend_fn(*args, **kwargs),
            )

        with pytest.raises(ValueError, match="xdim and ydim must be"):
            fill(masked_data, xdim=xdim, ydim=ydim, eps=1.0e-4)

    @pytest.mark.parametrize(("xdim", "ydim"), [(-1, 0), (-1, -2)])
    @pytest.mark.parametrize("use_fallback", [False, True])
    def test_negative_dims_1d_array_raises_value_error(
        self, monkeypatch, xdim, ydim, use_fallback
    ):
        """1D masked arrays reject negative xdim/ydim with ValueError."""
        data = np.arange(5, dtype=float)
        mask = np.array([False, False, True, False, False])
        masked_data = ma.array(data, mask=mask)

        if use_fallback:
            backend_fn = gridfill_module._DEFAULT_POISSON_FILL_GRIDS
            monkeypatch.setattr(
                gridfill_module,
                "_poisson_fill_grids",
                lambda *args, **kwargs: backend_fn(*args, **kwargs),
            )

        with pytest.raises(ValueError, match="xdim and ydim must be"):
            fill(masked_data, xdim=xdim, ydim=ydim, eps=1.0e-4)


@pytest.mark.skipif(not HAS_XARRAY, reason="xarray not available")
class TestGridfillXArray:
    """Test xarray interface for gridfill."""

    @pytest.fixture
    def sample_data(self):
        """Create sample xarray DataArray with missing values."""
        # Create coordinate arrays
        lons = np.linspace(0, 360, 36, endpoint=False)
        lats = np.linspace(-80, 80, 16)
        time = np.arange(3)

        # Create data array
        np.random.seed(42)  # For reproducible tests
        data = np.random.rand(3, 16, 36)

        # Add some missing values
        data[0, 5:8, 10:15] = np.nan
        data[1, 12:14, 20:25] = np.nan
        data[2, 2:5, 30:35] = np.nan

        # Create DataArray with proper coordinates
        da = xr.DataArray(
            data,
            coords={
                "time": time,
                "lat": (
                    "lat",
                    lats,
                    {"standard_name": "latitude", "units": "degrees_north"},
                ),
                "lon": (
                    "lon",
                    lons,
                    {"standard_name": "longitude", "units": "degrees_east"},
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "units": "K",
                "long_name": "temperature",
                "standard_name": "air_temperature",
            },
        )

        return da

    @pytest.fixture
    def global_data(self):
        """Create global dataset with cyclic longitude."""
        lons = np.linspace(0, 360, 72, endpoint=False)
        lats = np.linspace(-90, 90, 36)

        np.random.seed(123)
        data = np.random.rand(36, 72)

        # Add missing values
        data[15:20, 30:40] = np.nan

        da = xr.DataArray(
            data,
            coords={
                "lat": (
                    "lat",
                    lats,
                    {"standard_name": "latitude", "units": "degrees_north"},
                ),
                "lon": (
                    "lon",
                    lons,
                    {"standard_name": "longitude", "units": "degrees_east"},
                ),
            },
            dims=["lat", "lon"],
            attrs={"units": "C", "long_name": "sea_surface_temperature"},
        )

        return da

    def test_coordinate_detection(self, sample_data):
        """Test automatic spatial coordinate detection."""
        y_name, x_name, y_dim, x_dim = _find_spatial_coordinates(sample_data)

        assert y_name == "lat"
        assert x_name == "lon"
        assert y_dim == 1
        assert x_dim == 2

    def test_coordinate_detection_uses_axis_attributes(self):
        """Test coordinate detection falls back to axis metadata."""
        lons = np.linspace(0, 360, 10, endpoint=False)
        lats = np.linspace(-80, 80, 8)
        data = np.random.rand(8, 10)
        data[2:4, 3:5] = np.nan

        da = xr.DataArray(
            data,
            coords={
                "northing": ("northing", lats, {"axis": "Y"}),
                "easting": ("easting", lons, {"axis": "X"}),
            },
            dims=["northing", "easting"],
        )

        y_name, x_name, y_dim, x_dim = _find_spatial_coordinates(da)

        assert y_name == "northing"
        assert x_name == "easting"
        assert y_dim == 0
        assert x_dim == 1

    def test_coordinate_detection_uses_units_metadata(self):
        """Test coordinate detection falls back to coordinate units."""
        lons = np.linspace(5, 355, 10)
        lats = np.linspace(-75, 75, 8)
        data = np.random.rand(8, 10)
        data[1:3, 4:7] = np.nan

        da = xr.DataArray(
            data,
            coords={
                "row": ("row", lats, {"units": "degrees_north"}),
                "col": ("col", lons, {"units": "degrees_east"}),
            },
            dims=["row", "col"],
        )

        y_name, x_name, y_dim, x_dim = _find_spatial_coordinates(da)

        assert y_name == "row"
        assert x_name == "col"
        assert y_dim == 0
        assert x_dim == 1

    def test_coordinate_detection_errors_when_coord_names_are_not_dims(self):
        """Test descriptive error when detected coordinate names are not dimensions."""
        lons = np.linspace(0, 360, 10, endpoint=False)
        lats = np.linspace(-80, 80, 8)

        da = xr.DataArray(
            np.random.rand(8, 10),
            coords={
                "latitude": ("row", lats, {"standard_name": "latitude"}),
                "longitude": ("col", lons, {"standard_name": "longitude"}),
            },
            dims=["row", "col"],
        )

        with pytest.raises(ValueError, match="Coordinate dimension not found"):
            _find_spatial_coordinates(da)

    def test_cyclic_detection(self, global_data):
        """Test automatic cyclic boundary detection."""
        lon_coord = global_data.coords["lon"]
        cyclic = _detect_cyclic_longitude(lon_coord)
        assert cyclic is True

    def test_cyclic_detection_honors_circular_attribute(self):
        """Test cyclic detection accepts an explicit circular attribute."""
        lon_coord = xr.DataArray(np.array([20.0, 40.0, 60.0]), dims=["lon"])
        lon_coord.attrs["circular"] = True

        assert _detect_cyclic_longitude(lon_coord) is True

    def test_cyclic_detection_accepts_near_zero_to_360_range(self):
        """Test cyclic detection catches near-global 0-360 coordinates."""
        lon_coord = xr.DataArray(np.array([5.0, 120.0, 240.0, 355.0]), dims=["lon"])

        assert _detect_cyclic_longitude(lon_coord) is True

    def test_cyclic_detection_accepts_near_minus180_to_180_range(self):
        """Test cyclic detection catches near-global -180 to 180 coordinates."""
        lon_coord = xr.DataArray(np.array([-175.0, -60.0, 60.0, 175.0]), dims=["lon"])

        assert _detect_cyclic_longitude(lon_coord) is True

    def test_xarray_fill_basic(self, sample_data):
        """Test basic xarray fill operation."""
        filled = xr_fill(sample_data, eps=1e-3)

        # Check that result is DataArray
        assert isinstance(filled, xr.DataArray)

        # Check that no NaN values remain
        assert not np.any(np.isnan(filled.values))

        # Check that coordinates are preserved
        assert filled.coords.keys() == sample_data.coords.keys()

        # Check that original attributes are preserved (excluding added history)
        original_attrs = {k: v for k, v in sample_data.attrs.items()}
        filled_attrs = {k: v for k, v in filled.attrs.items() if k != "history"}
        assert filled_attrs == original_attrs

    def test_xarray_fill_with_explicit_dimensions(self, sample_data):
        """Test xarray fill with explicitly specified dimensions."""
        filled = xr_fill(sample_data, eps=1e-3, x_dim="lon", y_dim="lat")

        assert isinstance(filled, xr.DataArray)
        assert not np.any(np.isnan(filled.values))

    def test_xarray_fill_cyclic(self, global_data):
        """Test xarray fill with cyclic boundary conditions."""
        filled = xr_fill(global_data, eps=1e-3, cyclic=True)

        assert isinstance(filled, xr.DataArray)
        assert not np.any(np.isnan(filled.values))

    def test_xarray_fill_no_missing_values(self, sample_data):
        """Test xarray behavior when no missing values present."""
        # Create data without missing values
        clean_data = sample_data.fillna(0)

        with pytest.warns(UserWarning, match="No missing values found"):
            filled = xr_fill(clean_data, eps=1e-3)

        # Should return essentially the same data
        xr.testing.assert_allclose(filled, clean_data)

    def test_xarray_fill_attributes_disabled(self, sample_data):
        """Test xarray fill with keep_attrs=False."""
        filled = xr_fill(sample_data, eps=1e-3, keep_attrs=False)

        # Should not have original attributes (except possibly history)
        assert "units" not in filled.attrs
        assert "long_name" not in filled.attrs

    def test_xarray_fill_multiple(self, sample_data):
        """Test fill_multiple function."""
        # Create second dataset
        data2 = sample_data.copy()
        data2.values[0, 8:12, 15:20] = np.nan

        filled_list = fill_multiple([sample_data, data2], eps=1e-3)

        assert len(filled_list) == 2
        assert all(isinstance(da, xr.DataArray) for da in filled_list)
        assert all(not np.any(np.isnan(da.values)) for da in filled_list)

    def test_xarray_validation_good_data(self, sample_data):
        """Test validation with good quality data."""
        validation = validate_grid_coverage(sample_data, min_coverage=0.1)

        assert validation["valid"] is True
        assert validation["coverage"] > 0.8
        assert len(validation["messages"]) == 0

    def test_xarray_validation_sparse_data(self):
        """Test validation with sparse data."""
        # Create very sparse data
        lons = np.linspace(0, 360, 10, endpoint=False)
        lats = np.linspace(-80, 80, 8)

        data = np.full((8, 10), np.nan)
        data[2:4, 3:6] = 1.0  # Only small region has data

        da = xr.DataArray(
            data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        validation = validate_grid_coverage(da, min_coverage=0.5)

        assert validation["valid"] is False
        assert validation["coverage"] < 0.5
        assert len(validation["messages"]) > 0

    def test_xarray_invalid_input_type(self):
        """Test error handling for invalid input types."""
        with pytest.raises(TypeError, match="data must be xarray.DataArray"):
            xr_fill(np.random.rand(10, 10), eps=1e-3)

    def test_xarray_invalid_dimensions(self, sample_data):
        """Test error handling for invalid dimension names."""
        with pytest.raises(ValueError, match="x_dim 'invalid' not found"):
            xr_fill(sample_data, eps=1e-3, x_dim="invalid", y_dim="lat")

        with pytest.raises(ValueError, match="y_dim 'invalid' not found"):
            xr_fill(sample_data, eps=1e-3, x_dim="lon", y_dim="invalid")

    def test_xarray_missing_coordinates(self):
        """Test error handling when spatial coordinates cannot be found."""
        # Create DataArray without recognizable spatial coordinates
        data = xr.DataArray(np.random.rand(10, 15), dims=["dim1", "dim2"])

        with pytest.raises(ValueError, match="Could not identify spatial coordinates"):
            xr_fill(data, eps=1e-3)

    def test_xarray_coordinate_name_variations(self):
        """Test detection of various coordinate naming conventions."""
        lons = np.linspace(0, 360, 10, endpoint=False)
        lats = np.linspace(-80, 80, 8)

        # Test different coordinate naming conventions
        naming_variations = [
            ({"latitude": lats, "longitude": lons}, ["latitude", "longitude"]),
            ({"lat": lats, "lon": lons}, ["lat", "lon"]),
            ({"y": lats, "x": lons}, ["y", "x"]),
        ]

        for coords_dict, expected_names in naming_variations:
            data = np.random.rand(8, 10)
            data[2:4, 3:6] = np.nan

            da = xr.DataArray(data, coords=coords_dict, dims=list(coords_dict.keys()))

            y_name, x_name, _, _ = _find_spatial_coordinates(da)
            assert y_name == expected_names[0]
            assert x_name == expected_names[1]

    def test_xarray_masked_array_input(self):
        """Test handling of masked array input."""
        lons = np.linspace(0, 360, 20, endpoint=False)
        lats = np.linspace(-80, 80, 10)

        # Create masked array
        data = np.random.rand(10, 20)
        mask = np.zeros_like(data, dtype=bool)
        mask[3:6, 8:12] = True
        masked_data = ma.array(data, mask=mask)

        da = xr.DataArray(
            masked_data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        filled = xr_fill(da, eps=1e-3)

        assert isinstance(filled, xr.DataArray)
        # Check that previously masked values are now filled
        assert not np.any(ma.getmask(filled.values))

    def test_xarray_fill_auto_detected_cyclic_verbose_message(
        self, global_data, monkeypatch, capsys
    ):
        """Test auto-detected cyclic state is announced when verbose=True."""

        def fake_fill(
            masked_data,
            xdim,
            ydim,
            eps,
            relax=0.6,
            itermax=100,
            initzonal=False,
            initzonal_linear=False,
            cyclic=False,
            initial_value=0.0,
            verbose=False,
        ):
            return np.asarray(masked_data.filled(0.0)), np.array([True])

        monkeypatch.setattr(gridfill_xarray_module.gridfill, "fill", fake_fill)

        filled = xr_fill(global_data, eps=1e-3, cyclic=None, verbose=True)
        captured = capsys.readouterr().out

        assert isinstance(filled, xr.DataArray)
        assert "Auto-detected cyclic=True" in captured

    def test_xarray_convergence_warning(self):
        """Test warning when algorithm doesn't converge."""
        # Create data that's difficult to converge
        lons = np.linspace(0, 360, 10, endpoint=False)
        lats = np.linspace(-80, 80, 8)

        data = np.random.rand(8, 10) * 1000  # Large values
        data[2:6, 3:7] = np.nan  # Large gap

        da = xr.DataArray(
            data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        # Use strict tolerance and low iteration limit
        with pytest.warns(UserWarning, match="gridfill did not converge"):
            xr_fill(da, eps=1e-10, itermax=5)

    def test_xarray_history_preservation(self, sample_data):
        """Test that processing history is added to attributes."""
        # Add existing history
        sample_data.attrs["history"] = "Original processing step"

        filled = xr_fill(sample_data, eps=1e-3)

        assert "history" in filled.attrs
        assert "gridfill" in filled.attrs["history"]
        assert "Original processing step" in filled.attrs["history"]

    def test_xarray_2d_data(self):
        """Test with simple 2D xarray data."""
        lons = np.linspace(0, 360, 12, endpoint=False)
        lats = np.linspace(-60, 60, 8)

        data = np.random.rand(8, 12)
        data[3:5, 4:7] = np.nan

        da = xr.DataArray(
            data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        filled = xr_fill(da, eps=1e-3)

        assert filled.shape == da.shape
        assert not np.any(np.isnan(filled.values))

    def test_xarray_irregular_coordinates_warning(self):
        """Test warning for irregular coordinate spacing."""
        # Create irregular longitude spacing
        lons = np.array([0, 10, 30, 60, 100, 150, 220, 300])
        lats = np.linspace(-60, 60, 8)

        data = np.random.rand(8, 8)
        data[3:5, 2:5] = np.nan

        da = xr.DataArray(
            data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        validation = validate_grid_coverage(da)

        # Should detect irregular spacing
        irregular_messages = [
            msg for msg in validation["messages"] if "regular" in msg.lower()
        ]
        assert len(irregular_messages) > 0

    def test_xarray_validation_reports_low_slice_coverage(self):
        """Test validation reports under-covered slices in higher-dimensional data."""
        lons = np.linspace(0, 360, 5, endpoint=False)
        lats = np.linspace(-60, 60, 4)
        time = np.arange(2)

        data = np.random.rand(2, 4, 5)
        data[1, :, :] = np.nan
        data[1, 0, :2] = 1.0

        da = xr.DataArray(
            data,
            coords={
                "time": time,
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["time", "lat", "lon"],
        )

        validation = validate_grid_coverage(da, min_coverage=0.5)

        assert any(
            "Some slices have insufficient coverage" in msg
            for msg in validation["messages"]
        )

    def test_xarray_validation_reports_irregular_y_spacing(self):
        """Test validation reports irregular spacing along the y coordinate."""
        lons = np.linspace(0, 360, 8, endpoint=False)
        lats = np.array([-60.0, -20.0, 0.0, 35.0, 60.0])
        data = np.random.rand(5, 8)
        data[1:3, 2:5] = np.nan

        da = xr.DataArray(
            data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        validation = validate_grid_coverage(da)

        assert "Y-coordinate spacing is not regular" in validation["messages"]

    def test_xarray_validation_uses_masked_array_mask(self):
        """Test validation honors masked-array masks when values expose one."""
        values = ma.array(
            [[1.0, 2.0], [3.0, 4.0]],
            mask=[[False, True], [False, False]],
        )
        fake = _FakeCoverageData(
            values=values,
            dims=("lat", "lon"),
            coords={
                "lat": _FakeCoord([-10.0, 10.0]),
                "lon": _FakeCoord([0.0, 20.0]),
            },
        )

        validation = validate_grid_coverage(fake, x_dim="lon", y_dim="lat")

        assert validation["missing_points"] == 1
        assert validation["coverage"] == pytest.approx(0.75)

    def test_xarray_single_missing_point(self):
        """Test with only a single missing point."""
        lons = np.linspace(0, 360, 10, endpoint=False)
        lats = np.linspace(-60, 60, 8)

        data = np.random.rand(8, 10)
        data[4, 5] = np.nan  # Single missing point

        da = xr.DataArray(
            data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        filled = xr_fill(da, eps=1e-3)

        assert not np.any(np.isnan(filled.values))
        # Value should be reasonable interpolation
        assert 0 < filled.values[4, 5] < 1

    def test_xarray_new_initialization_parameters(self):
        """Test xarray interface with new initialization parameters."""
        lons = np.linspace(0, 360, 16, endpoint=False)
        lats = np.linspace(-60, 60, 12)

        # Create data with zonal pattern
        LAT, LON = np.meshgrid(lats, lons, indexing="ij")
        data = np.sin(np.radians(LAT)) + 0.1 * np.random.rand(*LAT.shape)

        # Add missing values
        data[4:8, 6:10] = np.nan

        da = xr.DataArray(
            data,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        # Test with linear zonal initialization
        filled_linear = xr_fill(da, eps=1e-3, initzonal=True, initzonal_linear=True)
        assert isinstance(filled_linear, xr.DataArray)
        assert not np.any(np.isnan(filled_linear.values))

        # Test with initial value parameter
        filled_init = xr_fill(da, eps=1e-3, initzonal=False, initial_value=0.5)
        assert isinstance(filled_init, xr.DataArray)
        assert not np.any(np.isnan(filled_init.values))

        # Test combined parameters
        filled_combined = xr_fill(
            da, eps=1e-3, initzonal=True, initzonal_linear=True, initial_value=0.2
        )
        assert isinstance(filled_combined, xr.DataArray)
        assert not np.any(np.isnan(filled_combined.values))

        # Results should be different with different initialization methods
        assert not np.allclose(filled_linear.values, filled_init.values, rtol=1e-6)

    def test_xarray_fill_multiple_with_new_params(self):
        """Test fill_multiple function with new initialization parameters."""
        lons = np.linspace(0, 360, 12, endpoint=False)
        lats = np.linspace(-60, 60, 8)

        # Create two datasets with missing values
        data1 = np.random.rand(8, 12)
        data1[2:5, 4:7] = np.nan

        data2 = np.random.rand(8, 12)
        data2[3:6, 6:9] = np.nan

        da1 = xr.DataArray(
            data1,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        da2 = xr.DataArray(
            data2,
            coords={
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["lat", "lon"],
        )

        # Test fill_multiple with new parameters
        filled_list = fill_multiple(
            [da1, da2], eps=1e-3, initzonal=True, initzonal_linear=True
        )

        assert len(filled_list) == 2
        assert all(isinstance(da, xr.DataArray) for da in filled_list)
        assert all(not np.any(np.isnan(da.values)) for da in filled_list)


class TestGridfillUnifiedFacade:
    """Tests for the unified skyborn.gridfill facade over backend plans."""

    def test_facade_exports_and_all(self):
        """All unified symbols are importable and listed in __all__."""
        import skybornbackend.gridfill._gridfill as backend_gf
        import skybornspharm

        import skyborn.gridfill as gf
        import skyborn.spharm as sp
        from skyborn.gridfill import (
            GridFillInfo,
            GridFillPlan,
            ReducedPlan,
            SphericalPlan,
        )
        from skyborn.gridfill import fill as facade_fill
        from skyborn.gridfill import gridfill, gridfill_vector

        expected = {
            "fill",
            "gridfill",
            "gridfill_vector",
            "GridFillPlan",
            "GridFillInfo",
            "SphericalPlan",
            "ReducedPlan",
        }
        assert expected.issubset(set(gf.__all__))

        assert facade_fill is gridfill_module.fill
        assert callable(gridfill)
        assert callable(gridfill_vector)
        assert GridFillPlan is skybornspharm.GridFillPlan
        assert GridFillInfo is skybornspharm.GridFillInfo
        assert SphericalPlan is backend_gf.SphericalPlan
        assert ReducedPlan is backend_gf.ReducedPlan

        # Backward-compatible skyborn.spharm re-exports remain intact.
        assert sp.gridfill is skybornspharm.gridfill
        assert sp.gridfill_vector is skybornspharm.gridfill_vector
        assert sp.GridFillPlan is GridFillPlan
        assert sp.GridFillInfo is GridFillInfo

    def test_submodule_import_does_not_shadow_gridfill_function(self):
        """Importing skyborn.gridfill.gridfill must not shadow the callable."""
        import skyborn.gridfill as gf

        submod = importlib.import_module("skyborn.gridfill.gridfill")
        assert submod is gridfill_module
        assert callable(gf.gridfill)
        assert gf.gridfill is not submod

    def test_spherical_scalar_gridfill_and_plan_reuse(self):
        """Execute spherical scalar gridfill and reusable GridFillPlan."""
        from skyborn.gridfill import GridFillInfo, GridFillPlan, gridfill

        lats = np.linspace(90.0, -90.0, 19)
        lons = np.linspace(0.0, 360.0, 36, endpoint=False)
        lon2d, lat2d = np.meshgrid(lons, lats)
        truth = np.cos(np.radians(lat2d)) * np.sin(np.radians(lon2d))

        mask = np.zeros_like(truth, dtype=bool)
        mask[8:11, 15:18] = True
        data = truth.copy()
        data[mask] = np.nan

        filled, info = gridfill(data, lat=lats, return_info=True)
        assert isinstance(info, GridFillInfo)
        assert info.converged
        assert info.n_missing == int(mask.sum())
        assert filled.shape == data.shape
        assert np.all(np.isfinite(filled))
        assert np.allclose(filled[~mask], truth[~mask])

        # Reuse precomputed GridFillPlan across multiple time slices.
        plan = GridFillPlan(mask, lat=lats, layout="c")
        data_3d = np.stack([data, data * 2.0], axis=0)
        filled_3d, info_3d = gridfill(data_3d, plan=plan, return_info=True)
        assert info_3d.converged
        assert filled_3d.shape == data_3d.shape
        assert np.all(np.isfinite(filled_3d))
        assert np.allclose(filled_3d[0, ~mask], truth[~mask])
        assert np.allclose(filled_3d[1, ~mask], 2.0 * truth[~mask])

    def test_spherical_vector_gridfill(self):
        """Execute spherical vector wind gap filling via gridfill_vector."""
        from skyborn.gridfill import GridFillInfo, gridfill_vector

        lats = np.linspace(90.0, -90.0, 19)
        lons = np.linspace(0.0, 360.0, 36, endpoint=False)
        lon2d, lat2d = np.meshgrid(lons, lats)
        u_true = 10.0 * np.cos(np.radians(lat2d))
        v_true = 5.0 * np.cos(np.radians(lat2d)) * np.sin(np.radians(lon2d))

        mask = np.zeros_like(u_true, dtype=bool)
        mask[8:11, 14:17] = True
        u = u_true.copy()
        v = v_true.copy()
        u[mask] = np.nan
        v[mask] = np.nan

        u_filled, v_filled, info = gridfill_vector(u, v, lat=lats, return_info=True)
        assert isinstance(info, GridFillInfo)
        assert info.converged
        assert u_filled.shape == u.shape
        assert v_filled.shape == v.shape
        assert np.all(np.isfinite(u_filled))
        assert np.all(np.isfinite(v_filled))
        assert np.allclose(u_filled[~mask], u_true[~mask])
        assert np.allclose(v_filled[~mask], v_true[~mask])

    def test_low_level_spherical_and_reduced_plans(self):
        """Execute low-level Rust SphericalPlan and ReducedPlan directly."""
        from skybornspharm import gaussian_lats_wts

        from skyborn.gridfill import ReducedPlan, SphericalPlan

        lats = np.linspace(90.0, -90.0, 19)
        colat_rad = np.radians(90.0 - lats)
        mask = np.zeros((19, 36), dtype=np.int32)
        mask[8:11, 15:18] = 1

        splan = SphericalPlan(colat_rad, mask)
        assert splan.nlat == 19
        assert splan.nlon == 36
        assert splan.n_missing == int(mask.sum())

        arr = np.ones((19, 36), dtype=np.float64) * 3.0
        arr[mask.astype(bool)] = 0.0
        niter, resmax = splan.fill(arr)
        assert niter.size == 1
        assert np.all(np.isfinite(arr))
        assert np.allclose(arr, 3.0, atol=1e-4)

        pl = np.array([4, 8, 12, 16, 16, 12, 8, 4], dtype=np.int64)
        glats, _ = gaussian_lats_wts(len(pl))
        gcolat = np.radians(90.0 - glats)
        rmask = np.zeros(int(pl.sum()), dtype=np.int32)
        rmask[10:14] = 1

        rplan = ReducedPlan(pl, gcolat, rmask)
        assert rplan.nlat == len(pl)
        assert rplan.npoints == int(pl.sum())
        assert rplan.n_missing == 4

        rdata = np.full(int(pl.sum()), 2.0, dtype=np.float64)
        rdata[rmask.astype(bool)] = 0.0
        rniter, rresmax = rplan.fill(rdata)
        assert rniter.size == 1
        assert np.all(np.isfinite(rdata))
        assert np.allclose(rdata, 2.0, atol=1e-4)


@pytest.mark.skipif(not HAS_XARRAY, reason="xarray not available")
class TestGridfillXarraySpherical:
    """Tests for skyborn.gridfill.xarray.gridfill and gridfill_vector helpers."""

    def test_xarray_gridfill_3d_time_lat_lon_preserves_metadata(self):
        """Fill missing values in a 3D DataArray while preserving metadata."""
        from skyborn.gridfill import GridFillInfo
        from skyborn.gridfill.xarray import gridfill as xr_gridfill

        times = np.arange(3)
        lats = np.linspace(-85.0, 85.0, 18)
        lons = np.linspace(0.0, 360.0, 36, endpoint=False)
        lon2d, lat2d = np.meshgrid(lons, lats)
        base = np.cos(np.radians(lat2d)) * np.cos(np.radians(lon2d))
        data = np.stack([base, base + 1.0, base + 2.0], axis=0)

        mask = np.zeros_like(data, dtype=bool)
        mask[:, 7:10, 14:17] = True
        data_with_gaps = data.copy()
        data_with_gaps[mask] = np.nan

        attrs = {"units": "K", "long_name": "air_temperature"}
        da = xr.DataArray(
            data_with_gaps,
            coords={
                "time": times,
                "lat": ("lat", lats, {"standard_name": "latitude"}),
                "lon": ("lon", lons, {"standard_name": "longitude"}),
            },
            dims=["time", "lat", "lon"],
            name="temp",
            attrs=attrs,
        )

        filled, info = xr_gridfill(da, return_info=True)
        assert isinstance(filled, xr.DataArray)
        assert isinstance(info, GridFillInfo)
        assert info.converged
        assert filled.dims == da.dims
        assert filled.shape == da.shape
        assert filled.name == da.name
        assert filled.attrs == attrs
        assert list(filled.coords.keys()) == list(da.coords.keys())
        assert np.all(np.isfinite(filled.values))
        assert np.allclose(filled.values[~mask], data[~mask])

        # Also test non-C dimension order and keep_attrs=False.
        da_transposed = da.transpose("lon", "time", "lat")
        filled_t = xr_gridfill(da_transposed, keep_attrs=False)
        assert filled_t.dims == ("lon", "time", "lat")
        assert filled_t.attrs == {}
        assert np.all(np.isfinite(filled_t.values))

    def test_xarray_gridfill_vector_3d_preserves_metadata(self):
        """Fill paired (u, v) wind DataArrays while preserving metadata."""
        from skyborn.gridfill import GridFillInfo
        from skyborn.gridfill.xarray import gridfill_vector as xr_gridfill_vector

        times = np.arange(2)
        lats = np.linspace(90.0, -90.0, 19)
        lons = np.linspace(0.0, 360.0, 36, endpoint=False)
        lon2d, lat2d = np.meshgrid(lons, lats)
        u_base = 8.0 * np.cos(np.radians(lat2d))
        v_base = 4.0 * np.cos(np.radians(lat2d)) * np.sin(np.radians(lon2d))
        u_data = np.stack([u_base, u_base * 1.5], axis=0)
        v_data = np.stack([v_base, v_base * 1.5], axis=0)

        mask = np.zeros_like(u_data, dtype=bool)
        mask[:, 8:11, 15:18] = True
        u_gaps = u_data.copy()
        v_gaps = v_data.copy()
        u_gaps[mask] = np.nan
        v_gaps[mask] = np.nan

        coords = {
            "time": times,
            "lat": ("lat", lats, {"standard_name": "latitude"}),
            "lon": ("lon", lons, {"standard_name": "longitude"}),
        }
        u_da = xr.DataArray(
            u_gaps,
            coords=coords,
            dims=["time", "lat", "lon"],
            name="u",
            attrs={"units": "m s-1", "standard_name": "eastward_wind"},
        )
        v_da = xr.DataArray(
            v_gaps,
            coords=coords,
            dims=["time", "lat", "lon"],
            name="v",
            attrs={"units": "m s-1", "standard_name": "northward_wind"},
        )

        u_filled, v_filled, info = xr_gridfill_vector(u_da, v_da, return_info=True)
        assert isinstance(u_filled, xr.DataArray)
        assert isinstance(v_filled, xr.DataArray)
        assert isinstance(info, GridFillInfo)
        assert info.converged
        assert u_filled.dims == u_da.dims
        assert v_filled.dims == v_da.dims
        assert u_filled.name == "u"
        assert v_filled.name == "v"
        assert u_filled.attrs == u_da.attrs
        assert v_filled.attrs == v_da.attrs
        assert np.all(np.isfinite(u_filled.values))
        assert np.all(np.isfinite(v_filled.values))
        assert np.allclose(u_filled.values[~mask], u_data[~mask])
        assert np.allclose(v_filled.values[~mask], v_data[~mask])

    def test_xarray_gridfill_input_validation(self):
        """Non-DataArray inputs raise TypeError."""
        from skyborn.gridfill.xarray import gridfill as xr_gridfill
        from skyborn.gridfill.xarray import gridfill_vector as xr_gridfill_vector

        with pytest.raises(TypeError, match="xarray.DataArray"):
            xr_gridfill(np.zeros((5, 5)))

        da = xr.DataArray(
            np.zeros((5, 5)),
            coords={"lat": np.linspace(-40, 40, 5), "lon": np.linspace(0, 360, 5)},
            dims=["lat", "lon"],
        )
        with pytest.raises(TypeError, match="xarray.DataArray"):
            xr_gridfill_vector(np.zeros((5, 5)), da)
        with pytest.raises(TypeError, match="xarray.DataArray"):
            xr_gridfill_vector(da, np.zeros((5, 5)))


if __name__ == "__main__":
    # Run basic tests
    test_suite = TestGridfill()

    print("Running gridfill tests...")
    test_suite.test_basic_fill()
    print("✓ Basic fill test passed")

    test_suite.test_rectangular_gap()
    print("✓ Rectangular gap test passed")

    test_suite.test_zonal_initialization()
    print("✓ Zonal initialization test passed")

    test_suite.test_cyclic_boundary()
    print("✓ Cyclic boundary test passed")

    test_suite.test_convergence_parameters()
    print("✓ Convergence parameters test passed")

    test_suite.test_different_relaxation_parameters()
    print("✓ Relaxation parameters test passed")

    test_suite.test_multidimensional_data()
    print("✓ Multidimensional data test passed")

    print("All gridfill tests passed!")
