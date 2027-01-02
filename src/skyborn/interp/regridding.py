"""
This scripts contains functions that performs nearest, bilinear, and conservative interpolation
on xarray.Datasets. The original version of this script is available at WeatherBench2.

Qianye Su
suqianye2000@gmail.com

Reference
 - WeatherBench2 regridding:
     https://github.com/google-research/weatherbench2/blob/main/weatherbench2/regridding.py
"""

from __future__ import annotations

import dataclasses

import numpy as np
import xarray
from skybornbackend.interp import regrid as _native_regrid

from skyborn._optional import import_optional_dependency

_native_nearest_neighbor_indices = _native_regrid.nearest_neighbor_indices
_native_nearest_regrid_apply = _native_regrid.nearest_regrid_apply
_native_bilinear_regrid = _native_regrid.bilinear_regrid
_native_bilinear_regrid_nd = _native_regrid.bilinear_regrid_nd
_native_conservative_latitude_weights = _native_regrid.conservative_latitude_weights
_native_conservative_longitude_weights = _native_regrid.conservative_longitude_weights
_native_conservative_regrid = _native_regrid.conservative_regrid


# Keep BallTree as the default nearest-neighbor backend until the compiled helper
# matches sklearn's haversine tie-breaking on midpoint-heavy regular grids.
_ENABLE_NATIVE_NEAREST = False

__all__ = [
    "Grid",
    "Regridder",
    "NearestRegridder",
    "BilinearRegridder",
    "ConservativeRegridder",
    "nearest_neighbor_indices",
    "regrid_dataset",
]

Array = np.ndarray


def _monotonic_direction_1d(values: np.ndarray) -> int:
    """Classify a 1D coordinate array as ascending (+1), descending (-1), or non-monotonic (0)."""
    arr = np.asarray(values)
    if arr.size <= 1:
        return 1
    if bool(np.all(arr[1:] > arr[:-1])):
        return 1
    if bool(np.all(arr[1:] < arr[:-1])):
        return -1
    return 0


def _is_strictly_increasing_1d(values: np.ndarray) -> bool:
    """Return True when a 1D coordinate array is strictly increasing."""
    return _monotonic_direction_1d(values) == 1


def _format_coordinate_violation(
    arr: np.ndarray, *, in_radians: bool, require_increasing: bool
) -> str:
    """Summarize the first non-monotonic step without dumping the full coordinate array."""
    display = np.rad2deg(arr) if in_radians else arr
    unit = " deg" if in_radians else ""
    if require_increasing:
        bad = np.flatnonzero(~(arr[1:] > arr[:-1]))
    elif not bool(arr[1] != arr[0]):
        bad = np.array([0], dtype=np.intp)
    elif bool(arr[1] > arr[0]):
        bad = np.flatnonzero(~(arr[1:] > arr[:-1]))
    else:
        bad = np.flatnonzero(~(arr[1:] < arr[:-1]))
    idx = int(bad[0]) if bad.size > 0 else 0
    return (
        f"first violation at index {idx}: "
        f"{float(display[idx]):.6g}{unit} -> {float(display[idx + 1]):.6g}{unit}, "
        f"length={arr.size}"
    )


def _normalize_monotonic_axis(
    values: np.ndarray, *, axis_name: str, in_radians: bool = True
) -> tuple[np.ndarray, bool]:
    """Validate strict monotonicity and return a contiguous ascending float64 array plus reversal flag."""
    arr = np.asarray(values, dtype=np.float64)
    direction = _monotonic_direction_1d(arr)
    if direction == 0:
        detail = _format_coordinate_violation(
            arr, in_radians=in_radians, require_increasing=False
        )
        raise ValueError(
            f"{axis_name} must be strictly monotonic "
            f"(Array is not increasing or decreasing; {detail})"
        )
    if direction < 0:
        return np.ascontiguousarray(arr[::-1], dtype=np.float64), True
    return np.ascontiguousarray(arr, dtype=np.float64), False


def _supports_native_regular_grid(source: Grid, target: Grid) -> bool:
    """Check whether both grids satisfy the monotone 1D requirements of the native helpers."""
    return (
        len(source.lon) > 1
        and len(source.lat) > 1
        and len(target.lon) > 0
        and len(target.lat) > 0
        and _is_strictly_increasing_1d(source.lon)
        and _monotonic_direction_1d(source.lat) != 0
        and _is_strictly_increasing_1d(target.lon)
        and _monotonic_direction_1d(target.lat) != 0
    )


def _detect_coordinate_names(dataset: xarray.Dataset) -> tuple[str, str]:
    """
    Detect latitude and longitude coordinate names in the dataset.

    Args:
        dataset: xarray Dataset

    Returns:
        Tuple of (longitude_name, latitude_name)

    Raises:
        ValueError: If coordinate names cannot be detected
    """
    # Common variations of coordinate names
    lon_names = ["longitude", "lon", "long", "x"]
    lat_names = ["latitude", "lat", "y"]

    # Find longitude coordinate
    lon_coord = None
    for name in lon_names:
        if name in dataset.dims:
            lon_coord = name
            break

    # Find latitude coordinate
    lat_coord = None
    for name in lat_names:
        if name in dataset.dims:
            lat_coord = name
            break

    if lon_coord is None or lat_coord is None:
        available_dims = list(dataset.sizes.keys())
        raise ValueError(
            f"Could not detect longitude/latitude coordinates. "
            f"Available dimensions: {available_dims}. "
            f"Expected one of: lon={lon_names}, lat={lat_names}"
        )

    return lon_coord, lat_coord


def _grid_allclose(left: Grid, right: Grid) -> bool:
    """Return True when two grids describe the same 1D lon/lat coordinates."""
    return bool(
        left.lon.shape == right.lon.shape
        and left.lat.shape == right.lat.shape
        and np.allclose(left.lon, right.lon)
        and np.allclose(left.lat, right.lat)
    )


def _has_partial_spatial_dims(
    variable: xarray.DataArray, lon_dim: str, lat_dim: str
) -> bool:
    """Return True when a variable depends on only one horizontal dimension."""
    has_lon = lon_dim in variable.dims
    has_lat = lat_dim in variable.dims
    return has_lon != has_lat


def _validate_no_partial_spatial_variables(
    dataset: xarray.Dataset, lon_dim: str, lat_dim: str
) -> None:
    """Reject variables that would be misaligned after replacing the target grid."""
    for name, variable in dataset.data_vars.items():
        if _has_partial_spatial_dims(variable, lon_dim, lat_dim):
            raise ValueError(
                f"Variable {name!r} has only one horizontal dimension. "
                f"Variables must contain both {lon_dim!r} and {lat_dim!r}, or neither."
            )

    for name, coordinate in dataset.coords.items():
        if name in {lon_dim, lat_dim}:
            continue
        if _has_partial_spatial_dims(coordinate, lon_dim, lat_dim):
            raise ValueError(
                f"Coordinate {name!r} has only one horizontal dimension. "
                f"Coordinates must contain both {lon_dim!r} and {lat_dim!r}, or neither."
            )


def _select_regridder(
    source_grid: Grid,
    target_grid: Grid,
    method: str,
) -> Regridder:
    """Construct the regridder for a supported method."""
    if method == "nearest":
        return NearestRegridder(source_grid, target_grid)
    if method == "bilinear":
        return BilinearRegridder(source_grid, target_grid)
    if method == "conservative":
        return ConservativeRegridder(source_grid, target_grid)
    raise ValueError(
        f"Unknown method: {method}. Choose from 'nearest', 'bilinear', 'conservative'"
    )


@dataclasses.dataclass(frozen=True)
class Grid:
    """Representation of a rectilinear grid."""

    lon: np.ndarray
    lat: np.ndarray

    @classmethod
    def from_degrees(cls, lon: np.ndarray, lat: np.ndarray) -> Grid:
        return cls(np.deg2rad(lon), np.deg2rad(lat))

    @classmethod
    def from_dataset(cls, dataset: xarray.Dataset) -> Grid:
        """Create a Grid from an xarray Dataset by auto-detecting coordinates."""
        lon_name, lat_name = _detect_coordinate_names(dataset)
        lon_values = dataset[lon_name].values
        lat_values = dataset[lat_name].values
        return cls.from_degrees(lon_values, lat_values)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.lon), len(self.lat))

    def _to_tuple(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return tuple(self.lon.tolist()), tuple(self.lat.tolist())

    def __eq__(self, other):  # needed for hashability
        return isinstance(other, Grid) and self._to_tuple() == other._to_tuple()

    def __hash__(self):
        return hash(self._to_tuple())


@dataclasses.dataclass(frozen=True)
class Regridder:
    """Base class for regridding."""

    source: Grid
    target: Grid

    def regrid_array(self, field: Array) -> np.ndarray:
        """Regrid an array with dimensions (..., lon, lat) from source to target."""
        raise NotImplementedError

    def regrid_dataset(
        self,
        dataset: xarray.Dataset,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
    ) -> xarray.Dataset:
        """
        Regrid an xarray.Dataset from source to target.

        Args:
            dataset: Input xarray Dataset
            lon_dim: Name of longitude dimension (auto-detected if None)
            lat_dim: Name of latitude dimension (auto-detected if None)

        Returns:
            Regridded xarray Dataset with preserved dimension order
        """
        # Auto-detect coordinate names if not provided
        if lon_dim is None or lat_dim is None:
            detected_lon, detected_lat = _detect_coordinate_names(dataset)
            lon_dim = lon_dim or detected_lon
            lat_dim = lat_dim or detected_lat

        # Ensure latitude is in ascending order
        lat_vals = np.asarray(dataset[lat_dim].values)
        lat_direction = _monotonic_direction_1d(lat_vals)
        if lat_direction < 0:
            dataset = dataset.isel({lat_dim: slice(None, None, -1)})  # Reverse
            lat_vals = lat_vals[::-1]
        elif lat_direction == 0:
            raise ValueError(
                f"Latitude coordinate {lat_dim!r} must be strictly monotonic"
            )
        _validate_no_partial_spatial_variables(dataset, lon_dim, lat_dim)

        dataset_source_grid = Grid.from_degrees(
            dataset[lon_dim].values,
            lat_vals,
        )
        active_regridder = self
        if not _grid_allclose(self.source, dataset_source_grid):
            reversed_source_grid = Grid(self.source.lon, self.source.lat[::-1])
            if not _grid_allclose(reversed_source_grid, dataset_source_grid):
                raise ValueError(
                    "Regridder source grid does not match dataset coordinates"
                )
            active_regridder = self.__class__(dataset_source_grid, self.target)

        # Create target grid coordinates
        target_lon_deg = np.rad2deg(self.target.lon)
        target_lat_deg = np.rad2deg(self.target.lat)

        # Process each variable separately to maintain dimension order
        regridded_vars = {}
        for var_name, var in dataset.data_vars.items():
            if lon_dim in var.dims and lat_dim in var.dims:
                target_dims = list(var.dims)
                # Dispatch the full ND array directly (no vectorize=True Python loop)
                regridded_var = xarray.apply_ufunc(
                    active_regridder.regrid_array,
                    var,
                    input_core_dims=[[lon_dim, lat_dim]],
                    output_core_dims=[[lon_dim, lat_dim]],
                    exclude_dims={lon_dim, lat_dim},
                    vectorize=False,
                    dask="allowed",
                    output_dtypes=[var.dtype],
                    keep_attrs=True,
                )

                # Transpose to match original order if needed
                if list(regridded_var.dims) != target_dims:
                    regridded_var = regridded_var.transpose(*target_dims)

                regridded_vars[var_name] = regridded_var
            else:
                # Variables without spatial dimensions remain unchanged
                regridded_vars[var_name] = var

        # Create new dataset with regridded variables
        regridded_dataset = xarray.Dataset(
            regridded_vars,
            coords={
                **{
                    k: v
                    for k, v in dataset.coords.items()
                    if k not in (lon_dim, lat_dim)
                },
                lon_dim: target_lon_deg,
                lat_dim: target_lat_deg,
            },
            attrs=dataset.attrs,
        )

        return regridded_dataset


def nearest_neighbor_indices(source_grid: Grid, target_grid: Grid) -> np.ndarray:
    """Returns Haversine nearest neighbor indices from source_grid to target_grid."""
    src_lon = np.asarray(source_grid.lon, dtype=np.float64)
    src_lat = np.asarray(source_grid.lat, dtype=np.float64)
    tgt_lon = np.asarray(target_grid.lon, dtype=np.float64)
    tgt_lat = np.asarray(target_grid.lat, dtype=np.float64)

    if _ENABLE_NATIVE_NEAREST and _native_nearest_neighbor_indices is not None:
        return _native_nearest_neighbor_indices(src_lon, src_lat, tgt_lon, tgt_lat)

    BallTree = import_optional_dependency(
        "sklearn.neighbors",
        extra="regrid",
        feature="nearest_neighbor_indices",
        package_name="scikit-learn",
    ).BallTree

    # Build (N, 2) [lat, lon] arrays directly without intermediate 2D meshgrids.
    index_coords = np.empty((src_lon.size, src_lat.size, 2), dtype=np.float64)
    index_coords[..., 0] = src_lat
    index_coords[..., 1] = src_lon[:, np.newaxis]

    query_coords = np.empty((tgt_lon.size, tgt_lat.size, 2), dtype=np.float64)
    query_coords[..., 0] = tgt_lat
    query_coords[..., 1] = tgt_lon[:, np.newaxis]

    tree = BallTree(index_coords.reshape(-1, 2), metric="haversine")
    indices = tree.query(query_coords.reshape(-1, 2), return_distance=False).squeeze(
        axis=-1
    )
    return indices


def _gather_flat_spatial(
    field_arr: np.ndarray,
    indices: np.ndarray,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Apply flat spatial indices across arbitrary leading dimensions."""
    src_size = source_shape[0] * source_shape[1]
    flat = field_arr.reshape(-1, src_size)
    gathered = np.take(flat, indices, axis=1)
    return gathered.reshape(field_arr.shape[:-2] + target_shape)


class NearestRegridder(Regridder):
    """Regrid with nearest neighbor interpolation."""

    def __init__(self, source: Grid, target: Grid):
        super().__init__(source, target)
        self._indices = None

    @property
    def indices(self):
        """The interpolation indices associated with source_grid."""
        if self._indices is None:
            self._indices = nearest_neighbor_indices(self.source, self.target)
        return self._indices

    def _nearest_neighbor_2d(self, array: Array) -> np.ndarray:
        """2D nearest neighbor interpolation using BallTree with optimized indexing."""
        if array.shape != self.source.shape:
            raise ValueError(
                f"Expected array.shape={array.shape} to match source.shape={self.source.shape}"
            )
        # Use advanced indexing for better performance
        array_flat = array.ravel()
        interpolated = array_flat[self.indices]
        return interpolated.reshape(self.target.shape)

    def _nearest_neighbor_nd(self, field: Array) -> np.ndarray:
        """Apply the cached flat indices across leading dimensions."""
        field_arr = np.asarray(field)
        if field_arr.shape[-2:] != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape[-2:]}"
            )

        if _native_nearest_regrid_apply is not None and not field_arr.dtype.hasobject:
            return _native_nearest_regrid_apply(
                field_arr,
                self.indices,
                self.target.shape[0],
                self.target.shape[1],
            )

        return _gather_flat_spatial(
            field_arr,
            self.indices,
            self.source.shape,
            self.target.shape,
        )

    def regrid_array(self, field: Array) -> np.ndarray:
        return self._nearest_neighbor_nd(field)


class BilinearRegridder(Regridder):
    """Regrid with bilinear interpolation."""

    def __init__(self, source: Grid, target: Grid):
        super().__init__(source, target)
        object.__setattr__(self, "_supports_native_grid", None)
        object.__setattr__(self, "_prepared_coords", None)

    def _can_use_native(self) -> bool:
        if self._supports_native_grid is None:
            object.__setattr__(
                self,
                "_supports_native_grid",
                _supports_native_regular_grid(self.source, self.target),
            )
        return bool(self._supports_native_grid)

    def _prepare_coords(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool]:
        """Validate coordinates and return ascending arrays with latitude reversal flags."""
        if self._prepared_coords is None:
            _assert_increasing(
                self.source.lon,
                axis_name="source longitude",
                in_radians=True,
            )
            _assert_increasing(
                self.target.lon,
                axis_name="target longitude",
                in_radians=True,
            )
            lat_source, reverse_src_lat = _normalize_monotonic_axis(
                self.source.lat,
                axis_name="source latitude",
                in_radians=True,
            )
            lat_target, reverse_tgt_lat = _normalize_monotonic_axis(
                self.target.lat,
                axis_name="target latitude",
                in_radians=True,
            )
            prepared = (
                np.ascontiguousarray(self.source.lon, dtype=np.float64),
                lat_source,
                np.ascontiguousarray(self.target.lon, dtype=np.float64),
                lat_target,
                reverse_src_lat,
                reverse_tgt_lat,
            )
            object.__setattr__(self, "_prepared_coords", prepared)
        return self._prepared_coords

    def _bilinear_2d(self, field: Array) -> np.ndarray:
        field_arr = np.asarray(field)
        # Ensure the field has the correct shape (lon, lat)
        if field_arr.shape != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, " f"got {field_arr.shape}"
            )

        (
            lon_source,
            lat_source,
            lon_target,
            lat_target,
            reverse_src_lat,
            reverse_tgt_lat,
        ) = self._prepare_coords()

        field_oriented = field_arr[..., ::-1] if reverse_src_lat else field_arr

        if _native_bilinear_regrid is not None and self._can_use_native():
            result = _native_bilinear_regrid(
                np.asarray(field_oriented, dtype=np.float64),
                lon_source,
                lat_source,
                lon_target,
                lat_target,
            )
            return result[..., ::-1] if reverse_tgt_lat else result

        # Interpolate over latitude first (for each longitude)
        lat_interp = np.empty((len(lon_source), len(lat_target)), dtype=np.float64)
        for i, lon_slice in enumerate(field_oriented):
            lat_interp[i, :] = np.interp(lat_target, lat_source, lon_slice)

        # Interpolate over longitude (for each target latitude)
        result = np.empty((len(lon_target), len(lat_target)), dtype=np.float64)
        for j in range(len(lat_target)):
            result[:, j] = np.interp(lon_target, lon_source, lat_interp[:, j])

        return result[..., ::-1] if reverse_tgt_lat else result

    def _bilinear_nd(self, field: Array) -> np.ndarray:
        """Apply bilinear interpolation across arbitrary leading dimensions."""
        field_arr = np.asarray(field)
        if field_arr.shape[-2:] != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape[-2:]}"
            )

        if field_arr.ndim == 2:
            return self._bilinear_2d(field_arr)

        (
            lon_source,
            lat_source,
            lon_target,
            lat_target,
            reverse_src_lat,
            reverse_tgt_lat,
        ) = self._prepare_coords()

        if _native_bilinear_regrid_nd is not None and self._can_use_native():
            field_oriented = field_arr[..., ::-1] if reverse_src_lat else field_arr
            result = _native_bilinear_regrid_nd(
                np.asarray(field_oriented, dtype=np.float64),
                lon_source,
                lat_source,
                lon_target,
                lat_target,
            )
            return result[..., ::-1] if reverse_tgt_lat else result

        leading_shape = field_arr.shape[:-2]
        result = np.empty(leading_shape + self.target.shape, dtype=np.float64)
        for index in np.ndindex(leading_shape):
            result[index] = self._bilinear_2d(field_arr[index])
        return result

    def regrid_array(self, field: Array) -> np.ndarray:
        return self._bilinear_nd(field)


def _assert_increasing(
    x: np.ndarray, *, axis_name: str | None = None, in_radians: bool = False
) -> None:
    arr = np.asarray(x)
    if arr.size > 1 and not bool(np.all(arr[1:] > arr[:-1])):
        detail = _format_coordinate_violation(
            arr, in_radians=in_radians, require_increasing=True
        )
        if axis_name is not None:
            raise ValueError(
                f"{axis_name} must be strictly increasing "
                f"(Array is not increasing; {detail})"
            )
        raise ValueError(f"Array is not increasing ({detail})")


def _latitude_cell_bounds(x: Array) -> np.ndarray:
    pi_over_2 = np.array([np.pi / 2], dtype=x.dtype)
    return np.concatenate((-pi_over_2, (x[:-1] + x[1:]) / 2, pi_over_2))


def _latitude_overlap(
    source_points: Array,
    target_points: Array,
) -> np.ndarray:
    """Calculate the area overlap as a function of latitude."""
    source_bounds = _latitude_cell_bounds(source_points)
    target_bounds = _latitude_cell_bounds(target_points)
    upper = np.minimum(target_bounds[1:, np.newaxis], source_bounds[np.newaxis, 1:])
    lower = np.maximum(target_bounds[:-1, np.newaxis], source_bounds[np.newaxis, :-1])
    # Normalized cell area: integral from lower to upper of cos(latitude)
    overlap = (upper > lower) * (np.sin(upper) - np.sin(lower))
    return overlap


def _conservative_latitude_weights(
    source_points: Array, target_points: Array
) -> np.ndarray:
    """Create a weight matrix for conservative regridding along latitude.

    Args:
        source_points: 1D latitude coordinates in radians for centers of source cells.
        target_points: 1D latitude coordinates in radians for centers of target cells.

    Returns:
        NumPy array with shape (target_size, source_size). Rows sum to 1.
    """
    source_asc, reverse_source = _normalize_monotonic_axis(
        source_points, axis_name="source latitude", in_radians=True
    )
    target_asc, reverse_target = _normalize_monotonic_axis(
        target_points, axis_name="target latitude", in_radians=True
    )
    if _native_conservative_latitude_weights is not None:
        result = _native_conservative_latitude_weights(source_asc, target_asc)
    else:
        weights = _latitude_overlap(source_asc, target_asc)

        # Handle zero-sum rows to avoid division by zero
        row_sums = np.sum(weights, axis=1, keepdims=True)
        nonzero_mask = row_sums[:, 0] > 1e-15
        result = np.empty_like(weights, dtype=np.float64)
        if np.any(nonzero_mask):
            result[nonzero_mask] = weights[nonzero_mask] / row_sums[nonzero_mask]
        if not np.all(nonzero_mask):
            result[~nonzero_mask] = 1.0 / result.shape[1]

    if reverse_source:
        result = result[:, ::-1]
    if reverse_target:
        result = result[::-1, :]
    if reverse_source or reverse_target:
        result = np.ascontiguousarray(result)
    return result


def _align_phase_with(x, target, period):
    """Align the phase of a periodic number to match another."""
    shift_down = x > target + period / 2
    shift_up = x < target - period / 2
    return x + period * shift_up - period * shift_down


def _periodic_upper_bounds(x, period):
    x_plus = _align_phase_with(np.roll(x, -1), x, period)
    return (x + x_plus) / 2


def _periodic_lower_bounds(x, period):
    x_minus = _align_phase_with(np.roll(x, +1), x, period)
    return (x_minus + x) / 2


def _periodic_overlap(x0, x1, y0, y1, period):
    """Calculate the overlap between two intervals considering periodicity."""
    y0 = _align_phase_with(y0, x0, period)
    y1 = _align_phase_with(y1, x0, period)
    upper = np.minimum(x1, y1)
    lower = np.maximum(x0, y0)
    return np.maximum(upper - lower, 0)


def _longitude_overlap(
    first_points: Array,
    second_points: Array,
    period: float = 2 * np.pi,
) -> np.ndarray:
    """Calculate the area overlap as a function of longitude."""
    first_points = first_points % period
    first_upper = _periodic_upper_bounds(first_points, period)
    first_lower = _periodic_lower_bounds(first_points, period)

    second_points = second_points % period
    second_upper = _periodic_upper_bounds(second_points, period)
    second_lower = _periodic_lower_bounds(second_points, period)

    x0 = first_lower[:, np.newaxis]
    x1 = first_upper[:, np.newaxis]
    y0 = second_lower[np.newaxis, :]
    y1 = second_upper[np.newaxis, :]

    return _periodic_overlap(x0, x1, y0, y1, period=period)


def _conservative_longitude_weights(
    source_points: np.ndarray, target_points: np.ndarray
) -> np.ndarray:
    """Create a weight matrix for conservative regridding along longitude.

    Args:
        source_points: 1D longitude coordinates in radians for centers of source cells.
        target_points: 1D longitude coordinates in radians for centers of target cells.

    Returns:
        NumPy array with shape (target_size, source_size). Rows sum to 1.
    """
    _assert_increasing(source_points, axis_name="source longitude", in_radians=True)
    _assert_increasing(target_points, axis_name="target longitude", in_radians=True)
    if _native_conservative_longitude_weights is not None:
        return _native_conservative_longitude_weights(
            np.ascontiguousarray(source_points, dtype=np.float64),
            np.ascontiguousarray(target_points, dtype=np.float64),
        )

    weights = _longitude_overlap(target_points, source_points)

    # Handle zero-sum rows to avoid division by zero
    row_sums = np.sum(weights, axis=1, keepdims=True)
    nonzero_mask = row_sums[:, 0] > 1e-15
    result = np.empty_like(weights, dtype=np.float64)
    if np.any(nonzero_mask):
        result[nonzero_mask] = weights[nonzero_mask] / row_sums[nonzero_mask]
    if not np.all(nonzero_mask):
        result[~nonzero_mask] = 1.0 / result.shape[1]

    return result


class ConservativeRegridder(Regridder):
    """Regrid with linear conservative regridding."""

    def __init__(self, source: Grid, target: Grid):
        super().__init__(source, target)
        # Pre-compute weights for better performance
        self._lon_weights = None
        self._lat_weights = None

    @property
    def lon_weights(self):
        """Cached longitude weights for performance."""
        if self._lon_weights is None:
            self._lon_weights = _conservative_longitude_weights(
                self.source.lon, self.target.lon
            )
        return self._lon_weights

    @property
    def lat_weights(self):
        """Cached latitude weights for performance."""
        if self._lat_weights is None:
            self._lat_weights = _conservative_latitude_weights(
                self.source.lat, self.target.lat
            )
        return self._lat_weights

    def _mean(self, field: Array) -> np.ndarray:
        """Computes cell-averages of field on the target grid with optimized einsum."""
        # Use cached weights for better performance
        result = np.einsum(
            "ac,bd,...cd->...ab",
            self.lon_weights,
            self.lat_weights,
            field,
            optimize=True,
        )
        return result

    def _python_nanmean(self, field: Array) -> np.ndarray:
        """Compute cell-averages skipping NaNs using the Python fallback path."""
        nulls = np.isnan(field)
        if not nulls.any():
            return self._mean(field)
        total = self._mean(np.where(nulls, 0, field))
        count = self._mean(~nulls)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.true_divide(total, count)
            result[count == 0] = np.nan  # Set divisions by zero to NaN
        return result

    def _conservative_2d(self, field: Array) -> np.ndarray:
        """Apply conservative regridding to a single 2D lon/lat field."""
        field_arr = np.asarray(field)
        if field_arr.shape != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape}"
            )

        if _native_conservative_regrid is not None:
            return _native_conservative_regrid(
                np.asarray(field_arr, dtype=np.float64),
                self.lon_weights,
                self.lat_weights,
            )

        return self._python_nanmean(field_arr)

    def _conservative_nd(self, field: Array) -> np.ndarray:
        """Apply conservative regridding across arbitrary leading dimensions."""
        field_arr = np.asarray(field)
        if field_arr.ndim < 2 or field_arr.shape[-2:] != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape[-2:]}"
            )

        if _native_conservative_regrid is not None:
            return _native_conservative_regrid(
                np.asarray(field_arr, dtype=np.float64),
                self.lon_weights,
                self.lat_weights,
            )

        return self._python_nanmean(field_arr)

    def regrid_array(self, field: Array) -> np.ndarray:
        return self._conservative_nd(field)


# Convenience function for easy regridding
def regrid_dataset(
    dataset: xarray.Dataset,
    target_grid: Grid,
    method: str = "bilinear",
    lon_dim: str | None = None,
    lat_dim: str | None = None,
) -> xarray.Dataset:
    """
    Convenience function to regrid a dataset with optimized performance.

    Args:
        dataset: Input xarray Dataset
        target_grid: Target grid for regridding
        method: Interpolation method ('nearest', 'bilinear', 'conservative')
        lon_dim: Name of longitude dimension (auto-detected if None)
        lat_dim: Name of latitude dimension (auto-detected if None)

    Returns:
        Regridded xarray Dataset with preserved dimension order
    """
    if lon_dim is None or lat_dim is None:
        detected_lon, detected_lat = _detect_coordinate_names(dataset)
        lon_dim = lon_dim or detected_lon
        lat_dim = lat_dim or detected_lat

    source_grid = Grid.from_degrees(dataset[lon_dim].values, dataset[lat_dim].values)

    return _select_regridder(source_grid, target_grid, method).regrid_dataset(
        dataset,
        lon_dim=lon_dim,
        lat_dim=lat_dim,
    )
