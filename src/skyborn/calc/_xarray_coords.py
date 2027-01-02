"""Shared CF-aware exact and token-delimited axis detection for xarray DataArrays.

This module resolves longitude, latitude, vertical, and time axes using
CF-convention coordinate metadata first (``standard_name``, ``axis``,
``units`` / ``positive``), followed by exact lowercase name sets (including
single-letter names ``x``, ``y``, ``z``, ``p``, ``t``) and token-delimited
matching for unambiguous multi-character aliases.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Iterable
from typing import Literal

import xarray as xr

AxisKey = Literal["x", "y", "z", "t"]

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_LON_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "longitude",
        "grid_longitude",
        "projection_x_coordinate",
    }
)
_LAT_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "latitude",
        "grid_latitude",
        "projection_y_coordinate",
    }
)
_LEV_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "air_pressure",
        "altitude",
        "atmosphere_hybrid_height_coordinate",
        "atmosphere_hybrid_sigma_pressure_coordinate",
        "atmosphere_ln_pressure_coordinate",
        "atmosphere_sigma_coordinate",
        "atmosphere_sleve_coordinate",
        "depth",
        "geopotential_height",
        "height",
        "height_above_geopotential_datum",
        "height_above_mean_sea_level",
        "height_above_reference_ellipsoid",
        "model_level_number",
    }
)
_TIME_STANDARD_NAMES: frozenset[str] = frozenset({"time"})

_AXIS_ATTR_MAP: dict[str, AxisKey] = {
    "X": "x",
    "Y": "y",
    "Z": "z",
    "T": "t",
}

_LON_UNITS: frozenset[str] = frozenset(
    {
        "degrees_east",
        "degree_east",
        "degree_e",
        "degrees_e",
        "degreee",
        "degreese",
    }
)
_LAT_UNITS: frozenset[str] = frozenset(
    {
        "degrees_north",
        "degree_north",
        "degree_n",
        "degrees_n",
        "degreen",
        "degreesn",
    }
)
_PRESSURE_UNITS: frozenset[str] = frozenset(
    {
        "pa",
        "hpa",
        "kpa",
        "mb",
        "mbar",
        "millibar",
        "millibars",
        "bar",
        "bars",
        "dbar",
        "decibar",
        "pascal",
        "pascals",
        "hectopascal",
        "hectopascals",
    }
)
_POSITIVE_VALUES: frozenset[str] = frozenset({"up", "down"})

_LON_NAMES: frozenset[str] = frozenset(
    {
        "lon",
        "lng",
        "longitude",
        "x",
        "xlon",
        "lons",
        "long",
        "mlon",
    }
)
_LAT_NAMES: frozenset[str] = frozenset(
    {
        "lat",
        "latitude",
        "y",
        "ylat",
        "lats",
        "lati",
        "nlat",
    }
)
_LEV_NAMES: frozenset[str] = frozenset(
    {
        "level",
        "lev",
        "plev",
        "plevel",
        "p",
        "plevs",
        "pressure",
        "pressure_level",
        "z",
        "pres",
        "pres_level",
        "height",
        "altitude",
        "depth",
        "isobaric",
        "model_level",
    }
)
_TIME_NAMES: frozenset[str] = frozenset(
    {
        "time",
        "t",
        "year",
        "month",
        "day",
        "yr",
        "mn",
        "season",
    }
)

# Multi-character unambiguous aliases eligible for token-delimited matching
# (e.g., "lat_0", "lon_grid", "pressure_level_0", "valid_time").
# Single-letter names ("x", "y", "z", "p", "t") and ambiguous words ("long")
# are intentionally excluded and only match via exact name matching.
_LON_TOKEN_NAMES: frozenset[str] = frozenset(
    {
        "lon",
        "lng",
        "longitude",
        "xlon",
        "lons",
        "mlon",
    }
)
_LAT_TOKEN_NAMES: frozenset[str] = frozenset(
    {
        "lat",
        "latitude",
        "ylat",
        "lats",
        "lati",
        "nlat",
    }
)
_LEV_TOKEN_NAMES: frozenset[str] = frozenset(
    {
        "level",
        "lev",
        "plev",
        "plevel",
        "plevs",
        "pressure",
        "pres",
        "height",
        "altitude",
        "depth",
        "isobaric",
    }
)
_TIME_TOKEN_NAMES: frozenset[str] = frozenset(
    {
        "time",
        "year",
        "month",
        "day",
        "yr",
        "mn",
        "season",
    }
)


def _get_str_attr(coord: xr.DataArray | None, key: str) -> str | None:
    """Return a stripped string attribute from a coordinate if present."""
    if coord is None:
        return None
    val = coord.attrs.get(key)
    if isinstance(val, str):
        return val.strip()
    return None


def _axis_from_standard_name(
    _name: Hashable, coord: xr.DataArray | None
) -> AxisKey | None:
    """Identify an axis from CF ``standard_name`` attribute."""
    std_name = _get_str_attr(coord, "standard_name")
    if not std_name:
        return None
    std_lower = std_name.lower()
    if std_lower in _LON_STANDARD_NAMES:
        return "x"
    if std_lower in _LAT_STANDARD_NAMES:
        return "y"
    if std_lower in _LEV_STANDARD_NAMES:
        return "z"
    if std_lower in _TIME_STANDARD_NAMES:
        return "t"
    return None


def _axis_from_axis_attr(_name: Hashable, coord: xr.DataArray | None) -> AxisKey | None:
    """Identify an axis from CF ``axis`` attribute (X/Y/Z/T)."""
    axis = _get_str_attr(coord, "axis")
    if not axis:
        return None
    return _AXIS_ATTR_MAP.get(axis.upper())


def _axis_from_units_or_positive(
    _name: Hashable, coord: xr.DataArray | None
) -> AxisKey | None:
    """Identify an axis from CF ``units`` or vertical ``positive`` attribute."""
    units = _get_str_attr(coord, "units")
    if units:
        units_lower = units.lower()
        if units_lower in _LON_UNITS:
            return "x"
        if units_lower in _LAT_UNITS:
            return "y"
        if units_lower in _PRESSURE_UNITS:
            return "z"
        if " since " in units_lower:
            return "t"

    positive = _get_str_attr(coord, "positive")
    if positive and positive.lower() in _POSITIVE_VALUES:
        return "z"

    return None


def _axis_from_exact_name(
    name: Hashable, _coord: xr.DataArray | None
) -> AxisKey | None:
    """Identify an axis from exact lowercase dimension or coordinate name."""
    name_lower = str(name).lower()
    if name_lower in _LON_NAMES:
        return "x"
    if name_lower in _LAT_NAMES:
        return "y"
    if name_lower in _LEV_NAMES:
        return "z"
    if name_lower in _TIME_NAMES:
        return "t"
    return None


def _axis_from_token_name(
    name: Hashable, _coord: xr.DataArray | None
) -> AxisKey | None:
    """Identify an axis from delimiter-separated multi-character tokens."""
    name_lower = str(name).lower()
    tokens = [tok for tok in _TOKEN_SPLIT_RE.split(name_lower) if tok]
    if len(tokens) < 2:
        return None
    token_set = set(tokens)
    if token_set & _LON_TOKEN_NAMES:
        return "x"
    if token_set & _LAT_TOKEN_NAMES:
        return "y"
    if token_set & _LEV_TOKEN_NAMES:
        return "z"
    if token_set & _TIME_TOKEN_NAMES:
        return "t"
    return None


_AXIS_DETECTORS: tuple[
    Callable[[Hashable, xr.DataArray | None], AxisKey | None], ...
] = (
    _axis_from_standard_name,
    _axis_from_axis_attr,
    _axis_from_units_or_positive,
    _axis_from_exact_name,
    _axis_from_token_name,
)


def classify_dimension_axis(
    data_array: xr.DataArray, dim_name: Hashable
) -> AxisKey | None:
    """Classify a single dimension using CF metadata, exact names, then tokens."""
    coord = data_array.coords[dim_name] if dim_name in data_array.coords else None
    for detector in _AXIS_DETECTORS:
        axis = detector(dim_name, coord)
        if axis is not None:
            return axis
    return None


def detect_axis_indices(
    data_array: xr.DataArray,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Detect ``(xdim, ydim, levdim, timedim)`` indices on an xarray DataArray.

    Detection priority (highest to lowest):
    1. CF ``standard_name`` attribute on the dimension coordinate
    2. CF ``axis`` attribute (``X``, ``Y``, ``Z``, ``T``)
    3. CF ``units`` (degrees_east/north, pressure units, ``<unit> since <ref>``)
       or vertical ``positive`` (``up``/``down``) attribute
    4. Exact lowercase dimension name sets (including single-letter names)
    5. Token-delimited multi-character aliases (e.g., ``lat_0``, ``valid_time``)

    Once a dimension is assigned to an axis, it is not reassigned to another
    axis, and an already detected axis is not overwritten by subsequent dims.
    """
    found: dict[AxisKey, int | None] = {"x": None, "y": None, "z": None, "t": None}
    claimed_indices: set[int] = set()
    dim_entries = [
        (
            i,
            dim_name,
            data_array.coords[dim_name] if dim_name in data_array.coords else None,
        )
        for i, dim_name in enumerate(data_array.dims)
    ]

    for detector in _AXIS_DETECTORS:
        for i, dim_name, coord in dim_entries:
            if i in claimed_indices:
                continue
            axis = detector(dim_name, coord)
            if axis is not None and found[axis] is None:
                found[axis] = i
                claimed_indices.add(i)

    return found["x"], found["y"], found["z"], found["t"]


def _detect_spatial_from_coords(
    coords: Iterable[tuple[Hashable, xr.DataArray]],
    *,
    lon_coord: Hashable | None = None,
    lat_coord: Hashable | None = None,
) -> tuple[Hashable | None, Hashable | None]:
    """Resolve missing spatial coordinate names from a coordinate mapping."""
    coord_entries = list(coords)
    claimed_names: set[Hashable] = set()
    if lon_coord is not None:
        claimed_names.add(lon_coord)
    if lat_coord is not None:
        claimed_names.add(lat_coord)

    for detector in _AXIS_DETECTORS:
        for coord_name, coord in coord_entries:
            if coord_name in claimed_names:
                continue
            axis = detector(coord_name, coord)
            if axis == "x" and lon_coord is None:
                lon_coord = coord_name
                claimed_names.add(coord_name)
            elif axis == "y" and lat_coord is None:
                lat_coord = coord_name
                claimed_names.add(coord_name)
        if lon_coord is not None and lat_coord is not None:
            break

    return lon_coord, lat_coord


def detect_spatial_coordinate_names(
    data_array: xr.DataArray,
) -> tuple[Hashable | None, Hashable | None]:
    """Resolve longitude and latitude coordinate names for a DataArray.

    Prefers coordinates attached to the detected spatial dimensions so
    unrelated coordinates cannot overwrite them. Falls back to CF-aware exact
    and token-delimited lookup over ``data_array.coords`` only for any axis
    not resolved via its dimension coordinate.
    """
    xdim, ydim, _, _ = detect_axis_indices(data_array)
    coords = data_array.coords
    dims = data_array.dims

    lon_coord: Hashable | None = None
    lat_coord: Hashable | None = None

    if xdim is not None and dims[xdim] in coords:
        lon_coord = dims[xdim]
    if ydim is not None and dims[ydim] in coords:
        lat_coord = dims[ydim]

    if lon_coord is None or lat_coord is None:
        lon_coord, lat_coord = _detect_spatial_from_coords(
            coords.items(), lon_coord=lon_coord, lat_coord=lat_coord
        )

    return lon_coord, lat_coord
