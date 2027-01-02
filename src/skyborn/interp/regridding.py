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
import inspect
import warnings
from typing import Any, cast, overload

import numpy as np
import xarray
from skybornbackend.interp import regrid as _native_regrid

from skyborn._optional import import_optional_dependency
from skyborn.calc._xarray_coords import classify_dimension_axis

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


_SUPPORTED_EXTRAP_METHODS = (None, "nearest_s2d")


def _native_supports_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True when a native callable accepts *kwarg*."""
    if fn is None:
        return False
    if getattr(_native_regrid, "SUPPORTS_EXTENDED_REGRID", False) and fn is getattr(
        _native_regrid, getattr(fn, "__name__", ""), None
    ):
        return True
    try:
        return kwarg in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _validate_na_thres(na_thres: float) -> float:
    """Validate that *na_thres* is a finite float in [0.0, 1.0]."""
    val = float(na_thres)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(
            f"na_thres must be finite and between 0.0 and 1.0, got {na_thres!r}"
        )
    return val


def _validate_extrap_method(extrap_method: str | None) -> str | None:
    """Validate the extrapolation method name."""
    if extrap_method not in _SUPPORTED_EXTRAP_METHODS:
        raise ValueError(
            f"Unsupported extrap_method {extrap_method!r}. "
            f"Supported values are {list(_SUPPORTED_EXTRAP_METHODS)!r}."
        )
    return extrap_method


def _normalize_mask(
    mask: Array | None, source_shape: tuple[int, int]
) -> np.ndarray | None:
    """Validate and convert an optional 2D source mask to contiguous bool."""
    if mask is None:
        return None
    arr = np.ascontiguousarray(mask, dtype=np.bool_)
    if arr.shape != source_shape:
        raise ValueError(f"Expected mask shape {source_shape}, got {arr.shape}")
    return arr


def _validate_cell_bounds(
    bounds: Array, expected_centers: int, label: str
) -> np.ndarray:
    """Validate 1D cell bounds (length N+1, finite, strictly monotonic)."""
    arr = np.asarray(bounds, dtype=np.float64)
    if arr.ndim != 1 or arr.size != expected_centers + 1:
        raise ValueError(
            f"{label} bounds must be 1D with length {expected_centers + 1}, "
            f"got shape {arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} cell bounds must be finite")
    if arr.size > 1:
        diffs = np.diff(arr)
        if not (bool(np.all(diffs > 0)) or bool(np.all(diffs < 0))):
            raise ValueError(f"{label} cell bounds must be strictly monotonic")
    return arr


def _infer_cell_bounds_1d(
    centers: Array, *, clip_range: tuple[float, float] | None = None
) -> np.ndarray:
    """Infer 1D cell bounds with local half-step outer edges."""
    arr = np.asarray(centers, dtype=np.float64)
    _assert_increasing(arr)
    n = arr.size
    if n == 0:
        raise ValueError("Coordinate array must not be empty")
    if n == 1:
        if clip_range is not None:
            return np.array([clip_range[0], clip_range[1]], dtype=np.float64)
        raise ValueError(
            "Cannot infer non-periodic cell bounds for a single-point grid "
            "without explicit bounds"
        )
    mid = 0.5 * (arr[:-1] + arr[1:])
    lo = arr[0] - 0.5 * (arr[1] - arr[0])
    hi = arr[-1] + 0.5 * (arr[-1] - arr[-2])
    bounds = np.concatenate(([lo], mid, [hi]))
    if clip_range is not None:
        bounds = np.clip(bounds, clip_range[0], clip_range[1])
    return bounds


def _check_global_longitude(
    lon: Array,
    *,
    periodic: bool,
    lon_bounds: Array | None = None,
) -> None:
    """Warn when periodic setting mismatches the source longitude span."""
    arr = np.asarray(lon, dtype=np.float64)
    if lon_bounds is not None:
        b = np.asarray(lon_bounds, dtype=np.float64)
        span = abs(float(b[-1] - b[0]))
    elif arr.size >= 2:
        span = abs(float(arr[-1] - arr[0])) + 0.5 * (
            abs(float(arr[1] - arr[0])) + abs(float(arr[-1] - arr[-2]))
        )
    else:
        span = 0.0

    is_global = span >= (2.0 * np.pi - 1e-3)
    if periodic and not is_global:
        warnings.warn(
            f"Source longitude span ({np.rad2deg(span):.2f} deg) is less than 360 deg; "
            "setting periodic=True on a non-global grid may introduce wrap-around artifacts.",
            UserWarning,
            stacklevel=3,
        )
    elif not periodic and is_global:
        warnings.warn(
            f"Source longitude spans {np.rad2deg(span):.2f} deg (global domain); "
            "consider setting periodic=True to avoid meridian seam artifacts.",
            UserWarning,
            stacklevel=3,
        )


def _cf_bounds_names(dataset: xarray.Dataset, lon_dim: str, lat_dim: str) -> set[str]:
    """Return variable/coordinate names explicitly referenced by CF bounds attrs."""
    names: set[str] = set()
    for coord_name in (lon_dim, lat_dim):
        if coord_name in dataset:
            bnds = dataset[coord_name].attrs.get("bounds")
            if isinstance(bnds, str) and bnds in dataset:
                names.add(bnds)
    return names


def _extract_cf_bounds_1d(
    dataset: xarray.Dataset, coord_name: str
) -> np.ndarray | None:
    """Auto-detect 1D cell bounds (in coordinate units) from CF attrs or xESMF lon_b/lat_b."""
    n = dataset.sizes[coord_name]
    bnds_name = dataset[coord_name].attrs.get("bounds")
    if isinstance(bnds_name, str) and bnds_name in dataset:
        da = dataset[bnds_name]
        if da.ndim == 1:
            return np.asarray(da.values, dtype=np.float64)
        if da.ndim == 2:
            if coord_name in da.dims and da.dims[0] != coord_name:
                other_dim = next(d for d in da.dims if d != coord_name)
                da = da.transpose(coord_name, other_dim)
            arr = np.asarray(da.values, dtype=np.float64)
            if arr.shape != (n, 2):
                raise ValueError(
                    f"CF bounds variable {bnds_name!r} has shape {arr.shape}, "
                    f"expected ({n}, 2)"
                )
            if n == 1:
                return np.asarray(arr[0].copy(), dtype=np.float64)
            if np.allclose(arr[:-1, 1], arr[1:, 0], rtol=1e-6, atol=1e-9):
                return np.concatenate((arr[:, 0], arr[-1:, 1]))
            if np.allclose(arr[:-1, 0], arr[1:, 1], rtol=1e-6, atol=1e-9):
                return np.concatenate((arr[:, 1], arr[-1:, 0]))
            raise ValueError(
                f"CF bounds variable {bnds_name!r} has non-contiguous cell edges"
            )
        raise ValueError(
            f"CF bounds variable {bnds_name!r} must be 1D or 2D, got {da.ndim}D"
        )

    alt_candidates = (
        ("lon_b",)
        if coord_name in ("lon", "longitude")
        else ("lat_b",) if coord_name in ("lat", "latitude") else ()
    )
    for alt in alt_candidates:
        if alt in dataset.coords:
            da = dataset.coords[alt]
            if da.ndim == 1 and da.size == n + 1:
                return np.asarray(da.values, dtype=np.float64)
    return None


def _monotonic_direction_1d(values: np.ndarray) -> int:
    """Classify a 1D coordinate array as ascending (+1), descending (-1), or non-monotonic (0)."""
    arr = np.asarray(values)
    if arr.size <= 1:
        return 1
    if not bool(np.all(np.isfinite(arr))):
        return 0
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


def _dataarray_to_temp_dataset(
    dataarray: xarray.DataArray,
) -> tuple[xarray.Dataset, str]:
    """Wrap a DataArray in a single-variable Dataset with a collision-free name."""
    var_name = "__skyborn_regrid_dataarray__"
    while var_name in dataarray.coords:
        var_name = f"_{var_name}"
    return dataarray.to_dataset(name=var_name), var_name


def _detect_coordinate_names(
    dataset: xarray.Dataset | xarray.DataArray,
) -> tuple[str, str]:
    """
    Detect latitude and longitude coordinate names in a Dataset or DataArray.

    Args:
        dataset: xarray Dataset or DataArray

    Returns:
        Tuple of (longitude_name, latitude_name)

    Raises:
        ValueError: If coordinate names cannot be detected
    """
    # Common variations of coordinate names
    lon_names = ["longitude", "lon", "long", "x"]
    lat_names = ["latitude", "lat", "y"]

    # Find longitude coordinate
    lon_coord: str | None = None
    for name in lon_names:
        if name in dataset.dims:
            lon_coord = name
            break

    # Find latitude coordinate
    lat_coord: str | None = None
    for name in lat_names:
        if name in dataset.dims:
            lat_coord = name
            break

    # Fall back to CF-convention metadata and token-delimited axis detection
    if lon_coord is None or lat_coord is None:
        probe: xarray.DataArray | xarray.Dataset = dataset
        for dim_name in dataset.dims:
            if not isinstance(dim_name, str):
                continue
            axis = classify_dimension_axis(probe, dim_name)  # type: ignore[arg-type]
            if axis == "x" and lon_coord is None:
                lon_coord = dim_name
            elif axis == "y" and lat_coord is None:
                lat_coord = dim_name

    if lon_coord is None or lat_coord is None:
        available_dims = list(dataset.sizes.keys())
        raise ValueError(
            f"Could not detect longitude/latitude coordinates. "
            f"Available dimensions: {available_dims}. "
            f"Expected one of: lon={lon_names}, lat={lat_names}"
        )

    return lon_coord, lat_coord


def _bounds_allclose(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    return bool(left.shape == right.shape and np.allclose(left, right))


def _grid_allclose(left: Grid, right: Grid) -> bool:
    """Return True when two grids describe the same 1D lon/lat coordinates and bounds."""
    return bool(
        left.lon.shape == right.lon.shape
        and left.lat.shape == right.lat.shape
        and np.allclose(left.lon, right.lon)
        and np.allclose(left.lat, right.lat)
        and _bounds_allclose(left.lon_bounds, right.lon_bounds)
        and _bounds_allclose(left.lat_bounds, right.lat_bounds)
    )


def _has_partial_spatial_dims(
    variable: xarray.DataArray, lon_dim: str, lat_dim: str
) -> bool:
    """Return True when a variable depends on only one horizontal dimension."""
    has_lon = lon_dim in variable.dims
    has_lat = lat_dim in variable.dims
    return has_lon != has_lat


def _validate_no_partial_spatial_variables(
    dataset: xarray.Dataset,
    lon_dim: str,
    lat_dim: str,
    *,
    ignore_names: set[str] | None = None,
) -> None:
    """Reject variables that would be misaligned after replacing the target grid."""
    ignored = ignore_names or set()
    for name, variable in dataset.data_vars.items():
        if name in ignored:
            continue
        if _has_partial_spatial_dims(variable, lon_dim, lat_dim):
            raise ValueError(
                f"Variable {name!r} has only one horizontal dimension. "
                f"Variables must contain both {lon_dim!r} and {lat_dim!r}, or neither."
            )

    for name, coordinate in dataset.coords.items():
        if name in {lon_dim, lat_dim} or name in ignored:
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
    *,
    periodic: bool = False,
    unmapped_to_nan: bool = False,
    extrap_method: str | None = None,
    skipna: bool | None = None,
    na_thres: float = 1.0,
    mask: np.ndarray | None = None,
) -> Regridder:
    """Construct the regridder for a supported method."""
    if method == "nearest":
        return NearestRegridder(source_grid, target_grid)
    if method == "bilinear":
        return BilinearRegridder(
            source_grid,
            target_grid,
            periodic=periodic,
            unmapped_to_nan=unmapped_to_nan,
            extrap_method=extrap_method,
            skipna=False if skipna is None else skipna,
            na_thres=na_thres,
            mask=mask,
        )
    if method == "conservative":
        return ConservativeRegridder(
            source_grid,
            target_grid,
            periodic=periodic,
            unmapped_to_nan=unmapped_to_nan,
            extrap_method=extrap_method,
            skipna=True if skipna is None else skipna,
            na_thres=na_thres,
            mask=mask,
        )
    raise ValueError(
        f"Unknown method: {method}. Choose from 'nearest', 'bilinear', 'conservative'"
    )


@dataclasses.dataclass(frozen=True)
class Grid:
    """Representation of a rectilinear grid.

    Parameters
    ----------
    lon : np.ndarray
        1D longitude center coordinates in radians.
    lat : np.ndarray
        1D latitude center coordinates in radians.
    lon_bounds : np.ndarray, optional
        1D longitude cell edge coordinates in radians with length ``len(lon) + 1``.
    lat_bounds : np.ndarray, optional
        1D latitude cell edge coordinates in radians with length ``len(lat) + 1``.
    """

    lon: np.ndarray
    lat: np.ndarray
    lon_bounds: np.ndarray | None = None
    lat_bounds: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.lon_bounds is not None:
            validated_lon_b = _validate_cell_bounds(
                self.lon_bounds, len(self.lon), "longitude"
            )
            object.__setattr__(self, "lon_bounds", validated_lon_b)
        if self.lat_bounds is not None:
            validated_lat_b = _validate_cell_bounds(
                self.lat_bounds, len(self.lat), "latitude"
            )
            object.__setattr__(self, "lat_bounds", validated_lat_b)

    @classmethod
    def from_degrees(
        cls,
        lon: np.ndarray,
        lat: np.ndarray,
        lon_bounds: np.ndarray | None = None,
        lat_bounds: np.ndarray | None = None,
    ) -> Grid:
        lon_b = None if lon_bounds is None else np.deg2rad(lon_bounds)
        lat_b = None if lat_bounds is None else np.deg2rad(lat_bounds)
        return cls(
            np.deg2rad(lon),
            np.deg2rad(lat),
            lon_bounds=lon_b,
            lat_bounds=lat_b,
        )

    @classmethod
    def from_dataset(
        cls,
        dataset: xarray.Dataset | xarray.DataArray,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
    ) -> Grid:
        """Create a Grid from an xarray Dataset or DataArray by auto-detecting coordinates and CF bounds."""
        if isinstance(dataset, xarray.DataArray):
            dataset, _ = _dataarray_to_temp_dataset(dataset)
        if lon_dim is None or lat_dim is None:
            detected_lon, detected_lat = _detect_coordinate_names(dataset)
            lon_dim = lon_dim or detected_lon
            lat_dim = lat_dim or detected_lat
        lon_values = dataset[lon_dim].values
        lat_values = dataset[lat_dim].values
        lon_bounds = _extract_cf_bounds_1d(dataset, lon_dim)
        lat_bounds = _extract_cf_bounds_1d(dataset, lat_dim)
        return cls.from_degrees(
            lon_values,
            lat_values,
            lon_bounds=lon_bounds,
            lat_bounds=lat_bounds,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.lon), len(self.lat))

    def _to_tuple(
        self,
    ) -> tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...] | None,
        tuple[float, ...] | None,
    ]:
        return (
            tuple(self.lon.tolist()),
            tuple(self.lat.tolist()),
            None if self.lon_bounds is None else tuple(self.lon_bounds.tolist()),
            None if self.lat_bounds is None else tuple(self.lat_bounds.tolist()),
        )

    def __eq__(self, other):  # needed for hashability
        return isinstance(other, Grid) and self._to_tuple() == other._to_tuple()

    def __hash__(self):
        return hash(self._to_tuple())


@dataclasses.dataclass(frozen=True)
class Regridder:
    """Base class for regridding."""

    source: Grid
    target: Grid

    def _with_reversed_source(self, reversed_source: Grid) -> Regridder:
        """Return a regridder for a latitude-reversed source grid."""
        return self.__class__(reversed_source, self.target)

    def regrid_array(self, field: Array) -> np.ndarray:
        """Regrid an array with dimensions (..., lon, lat) from source to target."""
        raise NotImplementedError

    def regrid_dataarray(
        self,
        dataarray: xarray.DataArray,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> xarray.DataArray:
        """
        Regrid an xarray.DataArray from source to target.

        Preserves original dimension order, variable name, attributes,
        non-spatial coordinates, and Dask laziness.

        Args:
            dataarray: Input xarray DataArray
            lon_dim: Name of longitude dimension (auto-detected if None)
            lat_dim: Name of latitude dimension (auto-detected if None)
            skipna: Optional override for NaN skipping behavior
            na_thres: Optional override for missing-weight NaN threshold in [0.0, 1.0]

        Returns:
            Regridded xarray DataArray with preserved dimension order and attributes
        """
        if not isinstance(dataarray, xarray.DataArray):
            raise TypeError(
                f"regrid_dataarray() expects an xarray.DataArray, "
                f"got {type(dataarray).__name__}"
            )
        tmp_ds, var_name = _dataarray_to_temp_dataset(dataarray)
        regridded_ds = self.regrid_dataset(
            tmp_ds,
            lon_dim=lon_dim,
            lat_dim=lat_dim,
            skipna=skipna,
            na_thres=na_thres,
        )
        result = regridded_ds[var_name].rename(dataarray.name)
        result.attrs = dict(dataarray.attrs)
        return result  # type: ignore[no-any-return, unused-ignore]

    @overload
    def regrid_dataset(
        self,
        dataset: xarray.Dataset,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> xarray.Dataset: ...

    @overload
    def regrid_dataset(
        self,
        dataset: xarray.DataArray,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> xarray.DataArray: ...

    def regrid_dataset(
        self,
        dataset: xarray.Dataset | xarray.DataArray,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> xarray.Dataset | xarray.DataArray:
        """
        Regrid an xarray.Dataset or xarray.DataArray from source to target.

        Args:
            dataset: Input xarray Dataset or DataArray
            lon_dim: Name of longitude dimension (auto-detected if None)
            lat_dim: Name of latitude dimension (auto-detected if None)
            skipna: Optional override for NaN skipping behavior
            na_thres: Optional override for missing-weight NaN threshold in [0.0, 1.0]

        Returns:
            Regridded xarray Dataset or DataArray with preserved dimension order
            and attributes
        """
        if isinstance(dataset, xarray.DataArray):
            return self.regrid_dataarray(
                dataset,
                lon_dim=lon_dim,
                lat_dim=lat_dim,
                skipna=skipna,
                na_thres=na_thres,
            )
        # Auto-detect coordinate names if not provided
        if lon_dim is None or lat_dim is None:
            detected_lon, detected_lat = _detect_coordinate_names(dataset)
            lon_dim = lon_dim or detected_lon
            lat_dim = lat_dim or detected_lat

        cf_bounds_vars = _cf_bounds_names(dataset, lon_dim, lat_dim)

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
        assert isinstance(dataset, xarray.Dataset)
        _validate_no_partial_spatial_variables(
            dataset, lon_dim, lat_dim, ignore_names=cf_bounds_vars
        )

        dataset_source_grid = Grid.from_dataset(
            dataset, lon_dim=lon_dim, lat_dim=lat_dim
        )
        active_regridder = self
        if not _grid_allclose(self.source, dataset_source_grid):
            reversed_lat_b = (
                None
                if self.source.lat_bounds is None
                else self.source.lat_bounds[::-1].copy()
            )
            reversed_source_grid = Grid(
                self.source.lon,
                self.source.lat[::-1],
                lon_bounds=self.source.lon_bounds,
                lat_bounds=reversed_lat_b,
            )
            if not _grid_allclose(reversed_source_grid, dataset_source_grid):
                raise ValueError(
                    "Regridder source grid does not match dataset coordinates"
                )
            active_regridder = self._with_reversed_source(dataset_source_grid)

        # Create target grid coordinates
        target_lon_deg = np.rad2deg(self.target.lon)
        target_lat_deg = np.rad2deg(self.target.lat)

        ufunc_kwargs: dict[str, Any] = {}
        if skipna is not None:
            ufunc_kwargs["skipna"] = skipna
        if na_thres is not None:
            ufunc_kwargs["na_thres"] = na_thres

        # Process each variable separately to maintain dimension order
        regridded_vars = {}
        for var_name, var in dataset.data_vars.items():
            if var_name in cf_bounds_vars:
                continue
            if lon_dim in var.dims and lat_dim in var.dims:
                target_dims = list(var.dims)
                # Dispatch the full ND array directly (no vectorize=True Python loop)
                regridded_var = xarray.apply_ufunc(
                    active_regridder.regrid_array,
                    var,
                    kwargs=ufunc_kwargs,
                    input_core_dims=[[lon_dim, lat_dim]],
                    output_core_dims=[[lon_dim, lat_dim]],
                    exclude_dims={lon_dim, lat_dim},
                    vectorize=False,
                    dask="parallelized",
                    dask_gufunc_kwargs={
                        "output_sizes": {
                            lon_dim: self.target.shape[0],
                            lat_dim: self.target.shape[1],
                        },
                        "allow_rechunk": True,
                    },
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
                    if k not in (lon_dim, lat_dim) and k not in cf_bounds_vars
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
        return cast(
            np.ndarray,
            _native_nearest_neighbor_indices(src_lon, src_lat, tgt_lon, tgt_lat),
        )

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
    return cast(np.ndarray, indices)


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
    return cast(np.ndarray, gathered.reshape(field_arr.shape[:-2] + target_shape))


class NearestRegridder(Regridder):
    """Regrid with nearest neighbor interpolation.

    Parameters
    ----------
    source : Grid
        Source rectilinear grid definition.
    target : Grid
        Target rectilinear grid definition.
    """

    def __init__(self, source: Grid, target: Grid):
        super().__init__(source, target)
        self._indices: np.ndarray | None = None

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
        return cast(np.ndarray, interpolated.reshape(self.target.shape))

    def _nearest_neighbor_nd(self, field: Array) -> np.ndarray:
        """Apply the cached flat indices across leading dimensions."""
        field_arr = np.asarray(field)
        if field_arr.shape[-2:] != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape[-2:]}"
            )

        if _native_nearest_regrid_apply is not None and not field_arr.dtype.hasobject:
            return cast(
                np.ndarray,
                _native_nearest_regrid_apply(
                    field_arr,
                    self.indices,
                    self.target.shape[0],
                    self.target.shape[1],
                ),
            )

        return _gather_flat_spatial(
            field_arr,
            self.indices,
            self.source.shape,
            self.target.shape,
        )

    def regrid_array(self, field: Array) -> np.ndarray:
        return self._nearest_neighbor_nd(field)


def _bilinear_brackets_nonperiodic(
    targets: np.ndarray, sources: np.ndarray, unmapped_to_nan: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (left, right, frac, unmapped) 1D brackets for non-periodic coordinates."""
    n = sources.size
    m = targets.size
    if n == 1:
        left = np.zeros(m, dtype=np.intp)
        right = np.zeros(m, dtype=np.intp)
        frac = np.zeros(m, dtype=np.float64)
        unmapped = (
            (targets != sources[0]) if unmapped_to_nan else np.zeros(m, dtype=bool)
        )
        return left, right, frac, unmapped

    idx = np.searchsorted(sources, targets, side="right") - 1
    below = targets < sources[0]
    above = targets > sources[-1]
    at_end = targets == sources[-1]

    left = np.clip(idx, 0, n - 2)
    right = left + 1
    denom = sources[right] - sources[left]
    frac = (targets - sources[left]) / denom
    frac = np.where(below, 0.0, np.where(above | at_end, 1.0, frac))
    left = np.where(below, 0, np.where(above | at_end, n - 2, left))
    right = np.where(below, 1, np.where(above | at_end, n - 1, right))
    unmapped = (below | above) if unmapped_to_nan else np.zeros(m, dtype=bool)
    return left.astype(np.intp), right.astype(np.intp), frac, unmapped


def _bilinear_brackets_periodic(
    targets: np.ndarray, sources: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (left, right, frac, unmapped) 1D brackets wrapping across 2*pi."""
    n = sources.size
    m = targets.size
    unmapped = np.zeros(m, dtype=bool)
    if n == 1:
        return (
            np.zeros(m, dtype=np.intp),
            np.zeros(m, dtype=np.intp),
            np.zeros(m, dtype=np.float64),
            unmapped,
        )

    period = 2.0 * np.pi
    base = sources[0]
    xm = np.mod(targets - base, period) + base
    xm = np.where(xm >= base + period, xm - period, xm)

    left, right, frac, _ = _bilinear_brackets_nonperiodic(
        xm, sources, unmapped_to_nan=False
    )
    in_seam = xm > sources[-1]
    if np.any(in_seam):
        seam_denom = (base + period) - sources[-1]
        seam_frac = (
            (xm - sources[-1]) / seam_denom if seam_denom > 0.0 else np.zeros_like(xm)
        )
        left = np.where(in_seam, n - 1, left)
        right = np.where(in_seam, 0, right)
        frac = np.where(in_seam, seam_frac, frac)
    return left.astype(np.intp), right.astype(np.intp), frac, unmapped


class BilinearRegridder(Regridder):
    """Regrid with bilinear interpolation.

    Parameters
    ----------
    source : Grid
        Source rectilinear grid definition.
    target : Grid
        Target rectilinear grid definition.
    periodic : bool, default False
        Whether source longitude wraps periodically across 360 degrees (2*pi radians).
    unmapped_to_nan : bool, default False
        If ``True``, set target points outside the source domain to NaN instead of clamping.
    extrap_method : str, optional
        Out-of-domain extrapolation mode (``None`` or ``'nearest_s2d'``).
    skipna : bool, default False
        Whether to ignore NaN or masked source cells and renormalize remaining weights.
    na_thres : float, default 1.0
        Maximum missing-weight fraction in ``[0.0, 1.0]`` allowed before masking a target
        cell as NaN when ``skipna=True``.
    mask : np.ndarray, optional
        Optional 2D boolean source mask matching ``source.shape`` where ``True`` marks
        valid source cells.
    """

    periodic: bool
    unmapped_to_nan: bool
    extrap_method: str | None
    skipna: bool
    na_thres: float
    mask: np.ndarray | None
    _supports_native_grid: bool | None
    _prepared_coords: (
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool] | None
    )

    def __init__(
        self,
        source: Grid,
        target: Grid,
        *,
        periodic: bool = False,
        unmapped_to_nan: bool = False,
        extrap_method: str | None = None,
        skipna: bool = False,
        na_thres: float = 1.0,
        mask: Array | None = None,
    ):
        super().__init__(source, target)
        validated_extrap = _validate_extrap_method(extrap_method)
        validated_na_thres = _validate_na_thres(na_thres)
        normalized_mask = _normalize_mask(mask, source.shape)
        _check_global_longitude(
            source.lon, periodic=periodic, lon_bounds=source.lon_bounds
        )
        object.__setattr__(self, "periodic", bool(periodic))
        object.__setattr__(self, "unmapped_to_nan", bool(unmapped_to_nan))
        object.__setattr__(self, "extrap_method", validated_extrap)
        object.__setattr__(self, "skipna", bool(skipna))
        object.__setattr__(self, "na_thres", validated_na_thres)
        object.__setattr__(self, "mask", normalized_mask)
        object.__setattr__(self, "_supports_native_grid", None)
        object.__setattr__(self, "_prepared_coords", None)

    def _with_reversed_source(self, reversed_source: Grid) -> BilinearRegridder:
        reversed_mask = (
            None if self.mask is None else np.ascontiguousarray(self.mask[:, ::-1])
        )
        return BilinearRegridder(
            reversed_source,
            self.target,
            periodic=self.periodic,
            unmapped_to_nan=self.unmapped_to_nan,
            extrap_method=self.extrap_method,
            skipna=self.skipna,
            na_thres=self.na_thres,
            mask=reversed_mask,
        )

    def _effective_unmapped_to_nan(self) -> bool:
        return bool(self.unmapped_to_nan and self.extrap_method is None)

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
        assert self._prepared_coords is not None
        return self._prepared_coords

    def _resolve_nan_options(
        self, skipna: bool | None, na_thres: float | None
    ) -> tuple[bool, float]:
        eff_skipna = self.skipna if skipna is None else bool(skipna)
        eff_na_thres = (
            self.na_thres if na_thres is None else _validate_na_thres(na_thres)
        )
        return eff_skipna, eff_na_thres

    def _python_bilinear_nd(
        self, field_arr: np.ndarray, *, skipna: bool, na_thres: float
    ) -> np.ndarray:
        """Pure-Python bilinear interpolation with full Rust parity."""
        arr = np.asarray(field_arr, dtype=np.float64)
        (
            src_lon,
            src_lat,
            tgt_lon,
            tgt_lat,
            reverse_src_lat,
            reverse_tgt_lat,
        ) = self._prepare_coords()

        out_of_domain_nan = self._effective_unmapped_to_nan()
        if self.periodic:
            l0, l1, fx, lon_unmapped = _bilinear_brackets_periodic(tgt_lon, src_lon)
        else:
            l0, l1, fx, lon_unmapped = _bilinear_brackets_nonperiodic(
                tgt_lon, src_lon, unmapped_to_nan=out_of_domain_nan
            )
        a0, a1, fy, lat_unmapped = _bilinear_brackets_nonperiodic(
            tgt_lat, src_lat, unmapped_to_nan=out_of_domain_nan
        )

        leading_shape = arr.shape[:-2]
        arr_oriented = arr[..., ::-1] if reverse_src_lat else arr
        flat = arr_oriented.reshape(-1, src_lon.size, src_lat.size)
        v00 = flat[:, l0[:, None], a0[None, :]]
        v10 = flat[:, l1[:, None], a0[None, :]]
        v01 = flat[:, l0[:, None], a1[None, :]]
        v11 = flat[:, l1[:, None], a1[None, :]]

        fx2 = fx[:, None]
        fy2 = fy[None, :]
        mask_oriented = (
            None
            if self.mask is None
            else (
                np.ascontiguousarray(self.mask[:, ::-1])
                if reverse_src_lat
                else self.mask
            )
        )
        active_mask = (
            mask_oriented
            if (mask_oriented is not None and not bool(np.all(mask_oriented)))
            else None
        )
        has_nan_or_mask = active_mask is not None or bool(np.isnan(flat).any())

        if not has_nan_or_mask:
            v0 = v00 + fx2 * (v10 - v00)
            v1 = v01 + fx2 * (v11 - v01)
            out = v0 + fy2 * (v1 - v0)
        else:
            omx = 1.0 - fx2
            omy = 1.0 - fy2
            w00 = omx * omy
            w10 = fx2 * omy
            w01 = omx * fy2
            w11 = fx2 * fy2

            if active_mask is not None:
                m00 = active_mask[l0[:, None], a0[None, :]]
                m10 = active_mask[l1[:, None], a0[None, :]]
                m01 = active_mask[l0[:, None], a1[None, :]]
                m11 = active_mask[l1[:, None], a1[None, :]]
            else:
                m00 = m10 = m01 = m11 = True

            ok00 = m00 & ~np.isnan(v00)
            ok10 = m10 & ~np.isnan(v10)
            ok01 = m01 & ~np.isnan(v01)
            ok11 = m11 & ~np.isnan(v11)

            pos00 = w00 > 0.0
            pos10 = w10 > 0.0
            pos01 = w01 > 0.0
            pos11 = w11 > 0.0

            num = (
                np.where(pos00 & ok00, w00 * np.where(ok00, v00, 0.0), 0.0)
                + np.where(pos10 & ok10, w10 * np.where(ok10, v10, 0.0), 0.0)
                + np.where(pos01 & ok01, w01 * np.where(ok01, v01, 0.0), 0.0)
                + np.where(pos11 & ok11, w11 * np.where(ok11, v11, 0.0), 0.0)
            )
            valid_w = (
                np.where(pos00 & ok00, w00, 0.0)
                + np.where(pos10 & ok10, w10, 0.0)
                + np.where(pos01 & ok01, w01, 0.0)
                + np.where(pos11 & ok11, w11, 0.0)
            )
            missing_w = (
                np.where(pos00 & ~ok00, w00, 0.0)
                + np.where(pos10 & ~ok10, w10, 0.0)
                + np.where(pos01 & ~ok01, w01, 0.0)
                + np.where(pos11 & ~ok11, w11, 0.0)
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.true_divide(num, valid_w)

            if not skipna or na_thres == 0.0:
                keep = (missing_w == 0.0) & (valid_w > 0.0)
            elif na_thres >= 1.0:
                keep = valid_w > 0.0
            else:
                keep = (valid_w > 0.0) & (missing_w <= na_thres)
            out = np.where(keep, ratio, np.nan)

        if np.any(lon_unmapped) or np.any(lat_unmapped):
            oob = lon_unmapped[:, None] | lat_unmapped[None, :]
            out = np.where(oob[None, :, :], np.nan, out)

        result = out.reshape(leading_shape + self.target.shape)
        return cast(np.ndarray, result[..., ::-1] if reverse_tgt_lat else result)

    def _bilinear_2d(
        self,
        field: Array,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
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
        mask_oriented = (
            None
            if self.mask is None
            else (
                np.ascontiguousarray(self.mask[:, ::-1])
                if reverse_src_lat
                else self.mask
            )
        )
        eff_skipna, eff_na_thres = self._resolve_nan_options(skipna, na_thres)
        out_of_domain_nan = self._effective_unmapped_to_nan()
        uses_legacy = (
            not self.periodic
            and not out_of_domain_nan
            and not eff_skipna
            and self.mask is None
        )

        if _native_bilinear_regrid is not None and self._can_use_native():
            supports_ext = _native_supports_kwarg(_native_bilinear_regrid, "periodic")
            if uses_legacy and (
                supports_ext or not bool(np.isnan(field_oriented).any())
            ):
                result = _native_bilinear_regrid(
                    np.asarray(field_oriented, dtype=np.float64),
                    lon_source,
                    lat_source,
                    lon_target,
                    lat_target,
                )
                return cast(
                    np.ndarray, result[..., ::-1] if reverse_tgt_lat else result
                )
            if supports_ext:
                result = _native_bilinear_regrid(
                    np.asarray(field_oriented, dtype=np.float64),
                    lon_source,
                    lat_source,
                    lon_target,
                    lat_target,
                    periodic=self.periodic,
                    unmapped_to_nan=out_of_domain_nan,
                    skipna=eff_skipna,
                    na_thres=eff_na_thres,
                    mask=mask_oriented,
                )
                return cast(
                    np.ndarray, result[..., ::-1] if reverse_tgt_lat else result
                )

        return self._python_bilinear_nd(
            field_arr, skipna=eff_skipna, na_thres=eff_na_thres
        )

    def _bilinear_nd(
        self,
        field: Array,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
        """Apply bilinear interpolation across arbitrary leading dimensions."""
        field_arr = np.asarray(field)
        if field_arr.shape[-2:] != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape[-2:]}"
            )

        if field_arr.ndim == 2:
            return self._bilinear_2d(field_arr, skipna=skipna, na_thres=na_thres)

        eff_skipna, eff_na_thres = self._resolve_nan_options(skipna, na_thres)
        out_of_domain_nan = self._effective_unmapped_to_nan()
        uses_legacy = (
            not self.periodic
            and not out_of_domain_nan
            and not eff_skipna
            and self.mask is None
        )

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
            mask_oriented = (
                None
                if self.mask is None
                else (
                    np.ascontiguousarray(self.mask[:, ::-1])
                    if reverse_src_lat
                    else self.mask
                )
            )
            supports_ext = _native_supports_kwarg(
                _native_bilinear_regrid_nd, "periodic"
            )
            if uses_legacy and (
                supports_ext or not bool(np.isnan(field_oriented).any())
            ):
                result = _native_bilinear_regrid_nd(
                    np.asarray(field_oriented, dtype=np.float64),
                    lon_source,
                    lat_source,
                    lon_target,
                    lat_target,
                )
                return cast(
                    np.ndarray, result[..., ::-1] if reverse_tgt_lat else result
                )
            if supports_ext:
                result = _native_bilinear_regrid_nd(
                    np.asarray(field_oriented, dtype=np.float64),
                    lon_source,
                    lat_source,
                    lon_target,
                    lat_target,
                    periodic=self.periodic,
                    unmapped_to_nan=out_of_domain_nan,
                    skipna=eff_skipna,
                    na_thres=eff_na_thres,
                    mask=mask_oriented,
                )
                return cast(
                    np.ndarray, result[..., ::-1] if reverse_tgt_lat else result
                )

        return self._python_bilinear_nd(
            field_arr, skipna=eff_skipna, na_thres=eff_na_thres
        )

    def regrid_array(
        self,
        field: Array,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
        return self._bilinear_nd(field, skipna=skipna, na_thres=na_thres)


def _assert_increasing(
    x: np.ndarray, *, axis_name: str | None = None, in_radians: bool = False
) -> None:
    arr = np.asarray(x)
    if arr.size > 1 and not bool(
        np.all(np.isfinite(arr)) and np.all(arr[1:] > arr[:-1])
    ):
        detail = _format_coordinate_violation(
            arr, in_radians=in_radians, require_increasing=True
        )
        if axis_name is not None:
            raise ValueError(
                f"{axis_name} must be strictly increasing "
                f"(Array is not increasing; {detail})"
            )
        raise ValueError(f"Array is not increasing ({detail})")


def _latitude_cell_bounds(x: Array, *, infer_local: bool = False) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if infer_local:
        return _infer_cell_bounds_1d(arr, clip_range=(-np.pi / 2.0, np.pi / 2.0))
    pi_over_2 = np.array([np.pi / 2.0], dtype=arr.dtype)
    return np.concatenate((-pi_over_2, (arr[:-1] + arr[1:]) / 2.0, pi_over_2))


def _latitude_overlap(
    source_points: Array,
    target_points: Array,
    *,
    source_bounds: Array | None = None,
    target_bounds: Array | None = None,
    infer_local_bounds: bool = False,
) -> np.ndarray:
    """Calculate the area overlap as a function of latitude."""
    sb = (
        _validate_cell_bounds(source_bounds, len(source_points), "source latitude")
        if source_bounds is not None
        else _latitude_cell_bounds(source_points, infer_local=infer_local_bounds)
    )
    tb = (
        _validate_cell_bounds(target_bounds, len(target_points), "target latitude")
        if target_bounds is not None
        else _latitude_cell_bounds(target_points, infer_local=infer_local_bounds)
    )
    _assert_increasing(sb)
    _assert_increasing(tb)
    upper = np.minimum(tb[1:, np.newaxis], sb[np.newaxis, 1:])
    lower = np.maximum(tb[:-1, np.newaxis], sb[np.newaxis, :-1])
    # Normalized cell area: integral from lower to upper of cos(latitude)
    overlap = (upper > lower) * (np.sin(upper) - np.sin(lower))
    return cast(np.ndarray, overlap)


def _normalize_conservative_weights(
    weights: np.ndarray, *, unmapped_to_nan: bool
) -> np.ndarray:
    """Normalize weight rows; leave zero-overlap rows as 0.0 when unmapped_to_nan=True."""
    row_sums = np.sum(weights, axis=1, keepdims=True)
    nonzero_mask = row_sums[:, 0] > 1e-15
    result = np.zeros_like(weights, dtype=np.float64)
    if np.any(nonzero_mask):
        result[nonzero_mask] = weights[nonzero_mask] / row_sums[nonzero_mask]
    if not unmapped_to_nan and not np.all(nonzero_mask):
        result[~nonzero_mask] = 1.0 / result.shape[1]
    return result


def _conservative_latitude_weights(
    source_points: Array,
    target_points: Array,
    *,
    source_bounds: Array | None = None,
    target_bounds: Array | None = None,
    unmapped_to_nan: bool = False,
    infer_local_bounds: bool = False,
) -> np.ndarray:
    """Create a weight matrix for conservative regridding along latitude.

    Args:
        source_points: 1D latitude coordinates in radians for centers of source cells.
        target_points: 1D latitude coordinates in radians for centers of target cells.
        source_bounds: Optional 1D source cell edges in radians (length N+1).
        target_bounds: Optional 1D target cell edges in radians (length M+1).
        unmapped_to_nan: If True, leave zero-overlap rows as 0.0 instead of 1/N.
        infer_local_bounds: If True, infer local half-step edges clipped to [-pi/2, pi/2].

    Returns:
        NumPy array with shape (target_size, source_size). Mapped rows sum to 1.
    """
    source_asc, reverse_source = _normalize_monotonic_axis(
        source_points, axis_name="source latitude", in_radians=True
    )
    target_asc, reverse_target = _normalize_monotonic_axis(
        target_points, axis_name="target latitude", in_radians=True
    )
    sb = (
        None
        if source_bounds is None
        else _validate_cell_bounds(source_bounds, len(source_points), "source latitude")
    )
    tb = (
        None
        if target_bounds is None
        else _validate_cell_bounds(target_bounds, len(target_points), "target latitude")
    )
    if sb is not None:
        if reverse_source:
            sb = np.ascontiguousarray(sb[::-1], dtype=np.float64)
        _assert_increasing(sb, axis_name="source latitude bounds", in_radians=True)
    if tb is not None:
        if reverse_target:
            tb = np.ascontiguousarray(tb[::-1], dtype=np.float64)
        _assert_increasing(tb, axis_name="target latitude bounds", in_radians=True)

    uses_legacy = (
        sb is None and tb is None and not unmapped_to_nan and not infer_local_bounds
    )
    result: np.ndarray | None = None
    if _native_conservative_latitude_weights is not None:
        if uses_legacy:
            result = _native_conservative_latitude_weights(source_asc, target_asc)
        elif _native_supports_kwarg(
            _native_conservative_latitude_weights, "unmapped_to_nan"
        ):
            result = _native_conservative_latitude_weights(
                source_asc,
                target_asc,
                src_bounds=sb,
                tgt_bounds=tb,
                unmapped_to_nan=unmapped_to_nan,
                infer_local_bounds=infer_local_bounds,
            )

    if result is None:
        if sb is None and tb is None and not infer_local_bounds:
            weights = _latitude_overlap(source_asc, target_asc)
        else:
            weights = _latitude_overlap(
                source_asc,
                target_asc,
                source_bounds=sb,
                target_bounds=tb,
                infer_local_bounds=infer_local_bounds,
            )
        result = _normalize_conservative_weights(
            weights, unmapped_to_nan=unmapped_to_nan
        )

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


def _periodic_interval_overlap_matrix(
    tgt_lower: np.ndarray,
    tgt_upper: np.ndarray,
    src_lower: np.ndarray,
    src_upper: np.ndarray,
    period: float = 2.0 * np.pi,
) -> np.ndarray:
    """Exact periodic overlap matrix via (-period, 0, +period) interval shifts."""
    tw = tgt_upper - tgt_lower
    sw = src_upper - src_lower
    tl_mod = np.mod(tgt_lower, period)[:, np.newaxis]
    tu_mod = tl_mod + tw[:, np.newaxis]
    sl_mod = np.mod(src_lower, period)[np.newaxis, :]
    su_mod = sl_mod + sw[np.newaxis, :]
    overlap = np.zeros((tgt_lower.size, src_lower.size), dtype=np.float64)
    for shift in (-period, 0.0, period):
        upper = np.minimum(tu_mod, su_mod + shift)
        lower = np.maximum(tl_mod, sl_mod + shift)
        overlap += np.maximum(upper - lower, 0.0)
    return overlap


def _longitude_overlap(
    first_points: Array,
    second_points: Array,
    period: float = 2 * np.pi,
    *,
    first_bounds: Array | None = None,
    second_bounds: Array | None = None,
    periodic: bool = True,
) -> np.ndarray:
    """Calculate the area overlap as a function of longitude."""
    if not periodic:
        tb = (
            _validate_cell_bounds(first_bounds, len(first_points), "target longitude")
            if first_bounds is not None
            else _infer_cell_bounds_1d(first_points)
        )
        sb = (
            _validate_cell_bounds(second_bounds, len(second_points), "source longitude")
            if second_bounds is not None
            else _infer_cell_bounds_1d(second_points)
        )
        _assert_increasing(tb)
        _assert_increasing(sb)
        upper = np.minimum(tb[1:, np.newaxis], sb[np.newaxis, 1:])
        lower = np.maximum(tb[:-1, np.newaxis], sb[np.newaxis, :-1])
        return cast(np.ndarray, np.maximum(upper - lower, 0.0))

    if first_bounds is not None or second_bounds is not None:
        if first_bounds is not None:
            fb = _validate_cell_bounds(
                first_bounds, len(first_points), "target longitude"
            )
            _assert_increasing(fb)
            first_lower, first_upper = fb[:-1], fb[1:]
        elif len(first_points) == 1:
            p0 = float(first_points[0])
            first_lower = np.array([p0 - np.pi], dtype=np.float64)
            first_upper = np.array([p0 + np.pi], dtype=np.float64)
        else:
            fp = np.asarray(first_points, dtype=np.float64) % period
            first_lower = _periodic_lower_bounds(fp, period)
            first_upper = _periodic_upper_bounds(fp, period)

        if second_bounds is not None:
            sb = _validate_cell_bounds(
                second_bounds, len(second_points), "source longitude"
            )
            _assert_increasing(sb)
            second_lower, second_upper = sb[:-1], sb[1:]
        elif len(second_points) == 1:
            p0 = float(second_points[0])
            second_lower = np.array([p0 - np.pi], dtype=np.float64)
            second_upper = np.array([p0 + np.pi], dtype=np.float64)
        else:
            sp = np.asarray(second_points, dtype=np.float64) % period
            second_lower = _periodic_lower_bounds(sp, period)
            second_upper = _periodic_upper_bounds(sp, period)

        return _periodic_interval_overlap_matrix(
            first_lower, first_upper, second_lower, second_upper, period=period
        )

    first_points = np.asarray(first_points, dtype=np.float64) % period
    first_upper = _periodic_upper_bounds(first_points, period)
    first_lower = _periodic_lower_bounds(first_points, period)

    second_points = np.asarray(second_points, dtype=np.float64) % period
    second_upper = _periodic_upper_bounds(second_points, period)
    second_lower = _periodic_lower_bounds(second_points, period)

    x0 = first_lower[:, np.newaxis]
    x1 = first_upper[:, np.newaxis]
    y0 = second_lower[np.newaxis, :]
    y1 = second_upper[np.newaxis, :]

    return cast(np.ndarray, _periodic_overlap(x0, x1, y0, y1, period=period))


def _conservative_longitude_weights(
    source_points: np.ndarray,
    target_points: np.ndarray,
    *,
    source_bounds: Array | None = None,
    target_bounds: Array | None = None,
    periodic: bool = True,
    unmapped_to_nan: bool = False,
) -> np.ndarray:
    """Create a weight matrix for conservative regridding along longitude.

    Args:
        source_points: 1D longitude coordinates in radians for centers of source cells.
        target_points: 1D longitude coordinates in radians for centers of target cells.
        source_bounds: Optional 1D source cell edges in radians (length N+1).
        target_bounds: Optional 1D target cell edges in radians (length M+1).
        periodic: If True, wrap longitudes modulo 2*pi; if False, use regional bounds.
        unmapped_to_nan: If True, leave zero-overlap rows as 0.0 instead of 1/N.

    Returns:
        NumPy array with shape (target_size, source_size). Mapped rows sum to 1.
    """
    _assert_increasing(source_points, axis_name="source longitude", in_radians=True)
    _assert_increasing(target_points, axis_name="target longitude", in_radians=True)
    sb = (
        None
        if source_bounds is None
        else _validate_cell_bounds(
            source_bounds, len(source_points), "source longitude"
        )
    )
    tb = (
        None
        if target_bounds is None
        else _validate_cell_bounds(
            target_bounds, len(target_points), "target longitude"
        )
    )
    if sb is not None:
        _assert_increasing(sb)
    if tb is not None:
        _assert_increasing(tb)

    uses_legacy = sb is None and tb is None and periodic and not unmapped_to_nan
    if _native_conservative_longitude_weights is not None:
        if uses_legacy:
            return cast(
                np.ndarray,
                _native_conservative_longitude_weights(
                    np.asarray(source_points, dtype=np.float64),
                    np.asarray(target_points, dtype=np.float64),
                ),
            )
        if _native_supports_kwarg(_native_conservative_longitude_weights, "periodic"):
            return cast(
                np.ndarray,
                _native_conservative_longitude_weights(
                    np.asarray(source_points, dtype=np.float64),
                    np.asarray(target_points, dtype=np.float64),
                    src_bounds=sb,
                    tgt_bounds=tb,
                    periodic=periodic,
                    unmapped_to_nan=unmapped_to_nan,
                ),
            )

    if sb is None and tb is None and periodic:
        weights = _longitude_overlap(target_points, source_points)
    else:
        weights = _longitude_overlap(
            target_points,
            source_points,
            first_bounds=tb,
            second_bounds=sb,
            periodic=periodic,
        )
    return _normalize_conservative_weights(weights, unmapped_to_nan=unmapped_to_nan)


class ConservativeRegridder(Regridder):
    """Regrid with linear conservative regridding.

    Parameters
    ----------
    source : Grid
        Source rectilinear grid definition.
    target : Grid
        Target rectilinear grid definition.
    periodic : bool, default False
        Whether source longitude wraps periodically across 360 degrees (2*pi radians).
    unmapped_to_nan : bool, default False
        If ``True``, set target cells with zero overlap against the source domain to NaN.
    extrap_method : str, optional
        Out-of-domain extrapolation mode (``None`` or ``'nearest_s2d'``).
    skipna : bool, default True
        Whether to ignore NaN or masked source cells and renormalize overlapping area weights.
    na_thres : float, default 1.0
        Maximum missing-weight fraction in ``[0.0, 1.0]`` allowed before masking a target
        cell as NaN when ``skipna=True``.
    mask : np.ndarray, optional
        Optional 2D boolean source mask matching ``source.shape`` where ``True`` marks
        valid source cells.
    """

    periodic: bool
    unmapped_to_nan: bool
    extrap_method: str | None
    skipna: bool
    na_thres: float
    mask: np.ndarray | None
    _lon_weights: np.ndarray | None
    _lat_weights: np.ndarray | None

    def __init__(
        self,
        source: Grid,
        target: Grid,
        *,
        periodic: bool = False,
        unmapped_to_nan: bool = False,
        extrap_method: str | None = None,
        skipna: bool = True,
        na_thres: float = 1.0,
        mask: Array | None = None,
    ):
        super().__init__(source, target)
        validated_extrap = _validate_extrap_method(extrap_method)
        validated_na_thres = _validate_na_thres(na_thres)
        normalized_mask = _normalize_mask(mask, source.shape)
        _check_global_longitude(
            source.lon, periodic=periodic, lon_bounds=source.lon_bounds
        )
        object.__setattr__(self, "periodic", bool(periodic))
        object.__setattr__(self, "unmapped_to_nan", bool(unmapped_to_nan))
        object.__setattr__(self, "extrap_method", validated_extrap)
        object.__setattr__(self, "skipna", bool(skipna))
        object.__setattr__(self, "na_thres", validated_na_thres)
        object.__setattr__(self, "mask", normalized_mask)
        # Pre-compute weights for better performance
        object.__setattr__(self, "_lon_weights", None)
        object.__setattr__(self, "_lat_weights", None)

    def _with_reversed_source(self, reversed_source: Grid) -> ConservativeRegridder:
        reversed_mask = (
            None if self.mask is None else np.ascontiguousarray(self.mask[:, ::-1])
        )
        return ConservativeRegridder(
            reversed_source,
            self.target,
            periodic=self.periodic,
            unmapped_to_nan=self.unmapped_to_nan,
            extrap_method=self.extrap_method,
            skipna=self.skipna,
            na_thres=self.na_thres,
            mask=reversed_mask,
        )

    def _resolve_nan_options(
        self, skipna: bool | None, na_thres: float | None
    ) -> tuple[bool, float]:
        eff_skipna = self.skipna if skipna is None else bool(skipna)
        eff_na_thres = (
            self.na_thres if na_thres is None else _validate_na_thres(na_thres)
        )
        return eff_skipna, eff_na_thres

    @property
    def lon_weights(self):
        """Cached longitude weights for performance."""
        if self._lon_weights is None:
            weights = _conservative_longitude_weights(
                self.source.lon,
                self.target.lon,
                source_bounds=self.source.lon_bounds,
                target_bounds=self.target.lon_bounds,
                periodic=self.periodic,
                unmapped_to_nan=self.unmapped_to_nan,
            )
            object.__setattr__(self, "_lon_weights", weights)
        return self._lon_weights

    @property
    def lat_weights(self):
        """Cached latitude weights for performance."""
        if self._lat_weights is None:
            weights = _conservative_latitude_weights(
                self.source.lat,
                self.target.lat,
                source_bounds=self.source.lat_bounds,
                target_bounds=self.target.lat_bounds,
                unmapped_to_nan=self.unmapped_to_nan,
                infer_local_bounds=True,
            )
            object.__setattr__(self, "_lat_weights", weights)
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
        return cast(np.ndarray, result)

    def _python_nanmean(
        self,
        field: Array,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
        """Compute cell-averages with skipna, na_thres, and 2D mask using Python fallback."""
        eff_skipna, eff_na_thres = self._resolve_nan_options(skipna, na_thres)
        arr = np.asarray(field, dtype=np.float64)
        total_w = np.outer(
            np.sum(self.lon_weights, axis=1), np.sum(self.lat_weights, axis=1)
        )
        invalid = np.isnan(arr)
        if self.mask is not None:
            invalid = invalid | (~self.mask)

        if not bool(invalid.any()):
            raw = self._mean(arr)
            with np.errstate(divide="ignore", invalid="ignore"):
                result = np.true_divide(raw, total_w)
            out: np.ndarray = np.where(total_w > 0.0, result, np.nan)
            return out

        total = self._mean(np.where(invalid, 0.0, arr))
        if not eff_skipna or eff_na_thres == 0.0:
            inv_w = self._mean(invalid.astype(np.float64))
            with np.errstate(divide="ignore", invalid="ignore"):
                result = np.true_divide(total, total_w)
            return np.where((total_w > 0.0) & (inv_w == 0.0), result, np.nan)  # type: ignore[no-any-return, unused-ignore]

        valid_w = self._mean((~invalid).astype(np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.true_divide(total, valid_w)
        if eff_na_thres >= 1.0:
            return np.where((total_w > 0.0) & (valid_w > 0.0), result, np.nan)  # type: ignore[no-any-return, unused-ignore]
        with np.errstate(divide="ignore", invalid="ignore"):
            missing_frac = np.maximum(0.0, 1.0 - np.true_divide(valid_w, total_w))
        keep = (total_w > 0.0) & (valid_w > 0.0) & (missing_frac <= eff_na_thres)
        masked_out: np.ndarray = np.where(keep, result, np.nan)
        return masked_out

    def _conservative_2d(
        self,
        field: Array,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
        """Apply conservative regridding to a single 2D lon/lat field."""
        field_arr = np.asarray(field)
        if field_arr.shape != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape}"
            )
        return self._dispatch_conservative(field_arr, skipna=skipna, na_thres=na_thres)

    def _conservative_nd(
        self,
        field: Array,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
        """Apply conservative regridding across arbitrary leading dimensions."""
        field_arr = np.asarray(field)
        if field_arr.ndim < 2 or field_arr.shape[-2:] != self.source.shape:
            raise ValueError(
                f"Expected field shape {self.source.shape}, got {field_arr.shape[-2:]}"
            )
        return self._dispatch_conservative(field_arr, skipna=skipna, na_thres=na_thres)

    def _dispatch_conservative(
        self,
        field_arr: np.ndarray,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
        eff_skipna, eff_na_thres = self._resolve_nan_options(skipna, na_thres)
        uses_legacy = eff_skipna and eff_na_thres == 1.0 and self.mask is None
        if _native_conservative_regrid is not None:
            if uses_legacy:
                return cast(
                    np.ndarray,
                    _native_conservative_regrid(
                        np.asarray(field_arr, dtype=np.float64),
                        self.lon_weights,
                        self.lat_weights,
                    ),
                )
            if _native_supports_kwarg(_native_conservative_regrid, "na_thres"):
                return cast(
                    np.ndarray,
                    _native_conservative_regrid(
                        np.asarray(field_arr, dtype=np.float64),
                        self.lon_weights,
                        self.lat_weights,
                        skipna=eff_skipna,
                        na_thres=eff_na_thres,
                        mask=self.mask,
                    ),
                )
        return self._python_nanmean(field_arr, skipna=eff_skipna, na_thres=eff_na_thres)

    def regrid_array(
        self,
        field: Array,
        *,
        skipna: bool | None = None,
        na_thres: float | None = None,
    ) -> np.ndarray:
        return self._conservative_nd(field, skipna=skipna, na_thres=na_thres)


def _resolve_dataset_mask(
    dataset: xarray.Dataset,
    mask: Array | xarray.DataArray | str | None,
    lon_dim: str,
    lat_dim: str,
) -> np.ndarray | None:
    """Resolve a dataset mask (name, DataArray, or ndarray) into (lon, lat) order."""
    if mask is None:
        return None
    if isinstance(mask, str):
        if mask not in dataset:
            raise ValueError(f"Mask variable {mask!r} not found in dataset")
        mask = dataset[mask]
    if isinstance(mask, xarray.DataArray):
        if set(mask.dims) != {lon_dim, lat_dim}:
            raise ValueError(
                f"Mask DataArray must have dims ({lon_dim!r}, {lat_dim!r}), "
                f"got {mask.dims!r}"
            )
        mask = mask.transpose(lon_dim, lat_dim).values
    return np.ascontiguousarray(mask, dtype=np.bool_)


# Convenience function for easy regridding
@overload
def regrid_dataset(
    dataset: xarray.Dataset,
    target_grid: Grid,
    method: str = "bilinear",
    lon_dim: str | None = None,
    lat_dim: str | None = None,
    *,
    periodic: bool = False,
    unmapped_to_nan: bool = False,
    extrap_method: str | None = None,
    skipna: bool | None = None,
    na_thres: float = 1.0,
    mask: Array | xarray.DataArray | str | None = None,
) -> xarray.Dataset: ...


@overload
def regrid_dataset(
    dataset: xarray.DataArray,
    target_grid: Grid,
    method: str = "bilinear",
    lon_dim: str | None = None,
    lat_dim: str | None = None,
    *,
    periodic: bool = False,
    unmapped_to_nan: bool = False,
    extrap_method: str | None = None,
    skipna: bool | None = None,
    na_thres: float = 1.0,
    mask: Array | xarray.DataArray | str | None = None,
) -> xarray.DataArray: ...


def regrid_dataset(
    dataset: xarray.Dataset | xarray.DataArray,
    target_grid: Grid,
    method: str = "bilinear",
    lon_dim: str | None = None,
    lat_dim: str | None = None,
    *,
    periodic: bool = False,
    unmapped_to_nan: bool = False,
    extrap_method: str | None = None,
    skipna: bool | None = None,
    na_thres: float = 1.0,
    mask: Array | xarray.DataArray | str | None = None,
) -> xarray.Dataset | xarray.DataArray:
    """
    Convenience function to regrid an xarray Dataset or DataArray with optimized performance.

    Args:
        dataset: Input xarray Dataset or DataArray
        target_grid: Target grid for regridding
        method: Interpolation method ('nearest', 'bilinear', 'conservative')
        lon_dim: Name of longitude dimension (auto-detected if None)
        lat_dim: Name of latitude dimension (auto-detected if None)
        periodic: Whether source longitude is periodic across 360 degrees
        unmapped_to_nan: If True, mark out-of-domain target cells as NaN
        extrap_method: Extrapolation method (None or 'nearest_s2d')
        skipna: Whether to ignore NaN/masked source cells (defaults to True for
            conservative, False for bilinear)
        na_thres: Maximum missing weight fraction in [0.0, 1.0] before masking
            a target cell as NaN when skipna=True
        mask: Optional 2D source mask (array, DataArray, or variable name in dataset)

    Returns:
        Regridded xarray Dataset or DataArray with preserved dimension order
        and attributes
    """
    if isinstance(dataset, xarray.DataArray):
        work_dataset, _ = _dataarray_to_temp_dataset(dataset)
    else:
        work_dataset = dataset

    if lon_dim is None or lat_dim is None:
        detected_lon, detected_lat = _detect_coordinate_names(work_dataset)
        lon_dim = lon_dim or detected_lon
        lat_dim = lat_dim or detected_lat

    resolved_mask = _resolve_dataset_mask(work_dataset, mask, lon_dim, lat_dim)
    source_grid = Grid.from_dataset(work_dataset, lon_dim=lon_dim, lat_dim=lat_dim)

    regridder = _select_regridder(
        source_grid,
        target_grid,
        method,
        periodic=periodic,
        unmapped_to_nan=unmapped_to_nan,
        extrap_method=extrap_method,
        skipna=skipna,
        na_thres=na_thres,
        mask=resolved_mask,
    )
    if isinstance(dataset, xarray.DataArray):
        return regridder.regrid_dataarray(
            dataset,
            lon_dim=lon_dim,
            lat_dim=lat_dim,
        )
    return regridder.regrid_dataset(
        work_dataset,
        lon_dim=lon_dim,
        lat_dim=lat_dim,
    )
