"""Shared Pint and CF unit normalization helpers backed lazily by MetPy's registry.

This internal module avoids importing ``metpy`` or ``pint`` until a unit-bearing
input actually arrives, preserving Skyborn's lightweight package import time and
zero-copy fast paths for unitless NumPy / xarray inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr

STANDARD_GRAVITY: float = 9.80665  # m s^-2

_UNITS_REGISTRY: Any = None

# Case-insensitive exact-match table for common CF and meteorological unit
# strings that Pint either rejects or misinterprets (e.g. "mb" -> millibarn,
# "C" -> coulomb, "F" -> farad).
_UNIT_ALIAS_MAP: dict[str, str] = {
    # Geopotential height
    "gpm": "m",
    "gp m": "m",
    "geopotential_meter": "m",
    "geopotential_meters": "m",
    "geopotential meter": "m",
    "geopotential meters": "m",
    "geopotential_metre": "m",
    "geopotential_metres": "m",
    # Pressure
    "pa": "Pa",
    "pascal": "Pa",
    "pascals": "Pa",
    "n/m^2": "Pa",
    "n/m2": "Pa",
    "n m^-2": "Pa",
    "n m-2": "Pa",
    "n.m-2": "Pa",
    "n·m^-2": "Pa",
    "newton/m^2": "Pa",
    "hpa": "hPa",
    "hpascal": "hPa",
    "hectopascal": "hPa",
    "hectopascals": "hPa",
    "hecto-pascal": "hPa",
    "hecto pascal": "hPa",
    "mb": "hPa",
    "mbar": "hPa",
    "mbars": "hPa",
    "millibar": "hPa",
    "millibars": "hPa",
    "kpa": "kPa",
    "kpascal": "kPa",
    "kilopascal": "kPa",
    "kilopascals": "kPa",
    "kilo-pascal": "kPa",
    "kilo pascal": "kPa",
    "atm": "atm",
    "atmosphere": "atm",
    "atmospheres": "atm",
    "standard atmosphere": "atm",
    # Temperature (Celsius)
    "c": "degC",
    "°c": "degC",
    "℃": "degC",
    "ºc": "degC",
    "oc": "degC",
    "degc": "degC",
    "deg c": "degC",
    "deg_c": "degC",
    "degree_c": "degC",
    "degrees_c": "degC",
    "degrees c": "degC",
    "degree_celsius": "degC",
    "degrees_celsius": "degC",
    "degree celsius": "degC",
    "degrees celsius": "degC",
    "celsius": "degC",
    "celcius": "degC",
    # Temperature (Fahrenheit)
    "f": "degF",
    "°f": "degF",
    "℉": "degF",
    "ºf": "degF",
    "of": "degF",
    "degf": "degF",
    "deg f": "degF",
    "deg_f": "degF",
    "degree_f": "degF",
    "degrees_f": "degF",
    "degrees f": "degF",
    "degree_fahrenheit": "degF",
    "degrees_fahrenheit": "degF",
    "degree fahrenheit": "degF",
    "degrees fahrenheit": "degF",
    "fahrenheit": "degF",
    # Temperature (Kelvin)
    "k": "K",
    "degk": "K",
    "deg k": "K",
    "deg_k": "K",
    "degree_k": "K",
    "degrees_k": "K",
    "degrees k": "K",
    "degree_kelvin": "K",
    "degrees_kelvin": "K",
    "kelvin": "K",
    # Mixing ratio / specific humidity / dimensionless
    "kg/kg": "kg / kg",
    "kg kg-1": "kg / kg",
    "kg kg^-1": "kg / kg",
    "kg.kg-1": "kg / kg",
    "kg.kg^-1": "kg / kg",
    "kg·kg^-1": "kg / kg",
    "kg*kg^-1": "kg / kg",
    "kg kg^(-1)": "kg / kg",
    "kg.kg^(-1)": "kg / kg",
    "kilograms/kilogram": "kg / kg",
    "g/kg": "g / kg",
    "g kg-1": "g / kg",
    "g kg^-1": "g / kg",
    "g.kg-1": "g / kg",
    "g.kg^-1": "g / kg",
    "g·kg^-1": "g / kg",
    "g*kg^-1": "g / kg",
    "g kg^(-1)": "g / kg",
    "g.kg^(-1)": "g / kg",
    "grams/kg": "g / kg",
    "grams per kilogram": "g / kg",
    "g/kilogram": "g / kg",
    "gram/kg": "g / kg",
    "mg/kg": "mg / kg",
    "mg kg-1": "mg / kg",
    "mg kg^-1": "mg / kg",
    "mg.kg-1": "mg / kg",
    "milligrams/kg": "mg / kg",
    "dimensionless": "dimensionless",
    "1": "dimensionless",
    "none": "dimensionless",
    "unitless": "dimensionless",
    "-": "dimensionless",
    "": "dimensionless",
    "fraction": "dimensionless",
    "ratio": "dimensionless",
    "nondimensional": "dimensionless",
    "no unit": "dimensionless",
    "%": "percent",
    "percent": "percent",
    "percentage": "percent",
    "pct": "percent",
    "％": "percent",
    # Wind speed
    "kt": "knot",
    "kts": "knot",
    "knot": "knot",
    "knots": "knot",
}

_CF_DOT_SEPARATOR_RE = re.compile(r"(?<=[A-Za-z0-9)])[·.](?=[A-Za-z])")
_CF_INLINE_EXP_RE = re.compile(r"([A-Za-z]+)(-?\d+)")


@dataclass(frozen=True)
class NormalizedInput:
    """Result of normalizing an array or DataArray to canonical units."""

    value: Any
    was_pint: bool
    was_converted: bool
    original_units: Any = None
    source_unit_str: str | None = None


def get_unit_registry() -> Any:
    """Lazily import and return MetPy's Pint UnitRegistry."""
    global _UNITS_REGISTRY
    if _UNITS_REGISTRY is None:
        try:
            from metpy.units import units
        except ImportError as exc:
            raise ImportError(
                "Pint/CF unit conversion requires the optional package 'metpy'. "
                'Install it with `pip install "skyborn[stats]"`.'
            ) from exc

        _UNITS_REGISTRY = units
    return _UNITS_REGISTRY


def is_pint_quantity(value: Any) -> bool:
    """Return True if *value* is a Pint Quantity (without importing pint)."""
    if isinstance(value, xr.DataArray):
        return False
    module_name = getattr(type(value), "__module__", "")
    return module_name.startswith("pint") or (
        hasattr(value, "magnitude") and hasattr(value, "units")
    )


def is_pint_backed(value: Any) -> bool:
    """Return True if *value* is a Pint Quantity or a Pint-backed DataArray."""
    if isinstance(value, xr.DataArray):
        return is_pint_quantity(value.data)
    return is_pint_quantity(value)


def normalize_unit_string(unit_str: str) -> str:
    """Translate CF / meteorological unit strings into Pint-parseable syntax."""
    cleaned = str(unit_str).strip()
    lower = cleaned.lower()
    if lower in _UNIT_ALIAS_MAP:
        return _UNIT_ALIAS_MAP[lower]
    # Also normalize "**" vs "^" and check alias map again
    caret_lower = lower.replace("**", "^")
    if caret_lower in _UNIT_ALIAS_MAP:
        return _UNIT_ALIAS_MAP[caret_lower]
    # Replace dot/middle-dot separators between unit tokens (e.g. "N.m-2", "g·kg^-1")
    normalized = _CF_DOT_SEPARATOR_RE.sub(" * ", cleaned)
    # Normalize "m2 s-2" / "m s-1" style exponents for Pint
    normalized = _CF_INLINE_EXP_RE.sub(r"\1**\2", normalized)
    return normalized


def parse_cf_unit(unit_str: str, *, name: str = "input") -> Any:
    """Parse a CF or Pint unit string using MetPy's lazy unit registry."""
    ureg = get_unit_registry()
    normalized = normalize_unit_string(unit_str)
    try:
        return ureg.parse_units(normalized)
    except Exception as exc:
        raise ValueError(
            f"Parameter '{name}' has unrecognized units '{unit_str}'. "
            f"Please supply a valid CF or Pint unit string (e.g. 'Pa', 'hPa', 'K', 'degC', 'm', 'm/s')."
        ) from exc


def _unit_mismatch_error(
    name: str,
    received: Any,
    src_unit: Any,
    canonical_unit: str,
    tgt_unit: Any,
) -> ValueError:
    """Build an actionable ValueError for dimensionally incompatible units."""
    return ValueError(
        f"Parameter '{name}' has incompatible units '{received}' "
        f"(dimensionality {src_unit.dimensionality}); expected units compatible "
        f"with '{canonical_unit}' (dimensionality {tgt_unit.dimensionality}). "
        f"Convert with e.g. `{name}.metpy.convert_units('{canonical_unit}')` "
        f"or update `{name}.attrs['units']`."
    )


def _is_geopotential_unit(unit_obj: Any, ureg: Any) -> bool:
    """Return True if *unit_obj* has geopotential dimensionality [length]^2 / [time]^2."""
    geopotential_dim = ureg.Unit("m**2 / s**2").dimensionality
    return bool(unit_obj.dimensionality == geopotential_dim)


def _is_length_unit(unit_obj: Any, ureg: Any) -> bool:
    """Return True if *unit_obj* has length dimensionality [length]."""
    length_dim = ureg.Unit("m").dimensionality
    return bool(unit_obj.dimensionality == length_dim)


def _convert_numeric_array(
    raw_values: Any,
    src_unit: Any,
    tgt_unit: Any,
    *,
    name: str,
    received_label: Any,
    canonical_unit: str,
    allow_geopotential: bool = False,
) -> tuple[Any, bool]:
    """Convert *raw_values* from *src_unit* to *tgt_unit*, preserving zero-copy when equal."""
    ureg = get_unit_registry()

    # Exact unit match -> zero-copy fast path
    if src_unit == tgt_unit:
        return raw_values, False

    # Geopotential (m^2 s^-2, J/kg) -> geopotential height (m) via g0
    if (
        allow_geopotential
        and _is_length_unit(tgt_unit, ureg)
        and _is_geopotential_unit(src_unit, ureg)
    ):
        geopot_unit = ureg.Unit("m**2 / s**2")
        if src_unit == geopot_unit:
            phi = raw_values
        else:
            phi = ureg.Quantity(raw_values, src_unit).to(geopot_unit).magnitude
        height_m = np.asarray(phi) / STANDARD_GRAVITY
        meter_unit = ureg.Unit("m")
        if tgt_unit != meter_unit:
            height_m = ureg.Quantity(height_m, meter_unit).to(tgt_unit).magnitude
        return height_m, True

    if not src_unit.is_compatible_with(tgt_unit):
        raise _unit_mismatch_error(
            name, received_label, src_unit, canonical_unit, tgt_unit
        )

    converted = ureg.Quantity(raw_values, src_unit).to(tgt_unit).magnitude
    return converted, True


def _replace_dataarray_data(
    da: xr.DataArray,
    new_data: Any,
    *,
    canonical_unit: str | None = None,
) -> xr.DataArray:
    """Return a DataArray with *new_data* while preserving dims, coords, name, and attrs."""
    attrs = da.attrs.copy()
    if canonical_unit is not None:
        attrs["units"] = canonical_unit
    return xr.DataArray(
        new_data,
        dims=da.dims,
        coords=da.coords,
        name=da.name,
        attrs=attrs,
    )


def normalize_input(
    value: Any,
    canonical_unit: str | None,
    *,
    name: str,
    allow_geopotential: bool = False,
) -> NormalizedInput:
    """Normalize a NumPy array, CF DataArray, Pint Quantity, or Pint DataArray.

    Parameters
    ----------
    value : array-like, xr.DataArray, or pint.Quantity
        Input data to normalize.
    canonical_unit : str or None
        Target canonical unit string (e.g. ``"Pa"``, ``"hPa"``, ``"K"``,
        ``"degC"``, ``"m"``, ``"m/s"``). If ``None``, Pint-backed inputs are
        unwrapped to their magnitude without unit conversion and their original
        Pint units are returned in ``NormalizedInput.original_units``.
    name : str
        Parameter name used in error messages.
    allow_geopotential : bool, default False
        When True and ``canonical_unit`` has length dimensionality, accept
        geopotential inputs (e.g. ``m**2 s**-2`` or ``J/kg``) and divide by
        standard gravity (9.80665 m s^-2).
    """
    is_da = isinstance(value, xr.DataArray)

    # Case 1: Arbitrary-unit pass-through (unwrap Pint if present, no conversion)
    if canonical_unit is None:
        if is_da:
            if is_pint_quantity(value.data):
                qty = value.data
                unwrapped = _replace_dataarray_data(value, qty.magnitude)
                return NormalizedInput(
                    value=unwrapped,
                    was_pint=True,
                    was_converted=False,
                    original_units=qty.units,
                    source_unit_str=str(qty.units),
                )
            return NormalizedInput(
                value=value,
                was_pint=False,
                was_converted=False,
                original_units=None,
                source_unit_str=value.attrs.get("units"),
            )
        if is_pint_quantity(value):
            return NormalizedInput(
                value=value.magnitude,
                was_pint=True,
                was_converted=False,
                original_units=value.units,
                source_unit_str=str(value.units),
            )
        return NormalizedInput(
            value=value,
            was_pint=False,
            was_converted=False,
            original_units=None,
            source_unit_str=None,
        )

    # Case 2: Pint-backed xr.DataArray
    if is_da and is_pint_quantity(value.data):
        qty = value.data
        src_unit = qty.units
        tgt_unit = parse_cf_unit(canonical_unit, name=name)
        converted, was_converted = _convert_numeric_array(
            qty.magnitude,
            src_unit,
            tgt_unit,
            name=name,
            received_label=src_unit,
            canonical_unit=canonical_unit,
            allow_geopotential=allow_geopotential,
        )
        out_da = _replace_dataarray_data(
            value, converted, canonical_unit=canonical_unit
        )
        return NormalizedInput(
            value=out_da,
            was_pint=True,
            was_converted=was_converted,
            original_units=src_unit,
            source_unit_str=str(src_unit),
        )

    # Case 3: Plain Pint Quantity
    if is_pint_quantity(value):
        src_unit = value.units
        tgt_unit = parse_cf_unit(canonical_unit, name=name)
        converted, was_converted = _convert_numeric_array(
            value.magnitude,
            src_unit,
            tgt_unit,
            name=name,
            received_label=src_unit,
            canonical_unit=canonical_unit,
            allow_geopotential=allow_geopotential,
        )
        return NormalizedInput(
            value=converted,
            was_pint=True,
            was_converted=was_converted,
            original_units=src_unit,
            source_unit_str=str(src_unit),
        )

    # Case 4: CF-annotated xr.DataArray (not Pint-backed)
    if is_da:
        raw_unit_attr = value.attrs.get("units")
        if raw_unit_attr is None:
            # Zero-copy unitless pass-through (never imports Pint)
            return NormalizedInput(
                value=value,
                was_pint=False,
                was_converted=False,
                original_units=None,
                source_unit_str=None,
            )
        unit_str = str(raw_unit_attr).strip()
        if normalize_unit_string(unit_str) == normalize_unit_string(canonical_unit):
            # Already in canonical units — zero-copy pass-through without importing Pint
            return NormalizedInput(
                value=value,
                was_pint=False,
                was_converted=False,
                original_units=None,
                source_unit_str=unit_str,
            )
        src_unit = parse_cf_unit(unit_str, name=name)
        tgt_unit = parse_cf_unit(canonical_unit, name=name)
        converted, was_converted = _convert_numeric_array(
            value.data,
            src_unit,
            tgt_unit,
            name=name,
            received_label=unit_str,
            canonical_unit=canonical_unit,
            allow_geopotential=allow_geopotential,
        )
        if not was_converted:
            return NormalizedInput(
                value=value,
                was_pint=False,
                was_converted=False,
                original_units=src_unit,
                source_unit_str=unit_str,
            )
        out_da = _replace_dataarray_data(
            value, converted, canonical_unit=canonical_unit
        )
        return NormalizedInput(
            value=out_da,
            was_pint=False,
            was_converted=True,
            original_units=src_unit,
            source_unit_str=unit_str,
        )

    # Case 5: Plain NumPy array or Python sequence (unitless fast path)
    return NormalizedInput(
        value=value,
        was_pint=False,
        was_converted=False,
        original_units=None,
        source_unit_str=None,
    )


def normalize_scalar(
    value: Any,
    canonical_unit: str,
    *,
    name: str,
) -> tuple[float, bool]:
    """Normalize a scalar parameter (float, int, Pint Quantity, or 0-D DataArray)."""
    if is_pint_backed(value) or (
        isinstance(value, xr.DataArray) and "units" in value.attrs
    ):
        norm = normalize_input(value, canonical_unit, name=name)
        raw = norm.value.data if isinstance(norm.value, xr.DataArray) else norm.value
        return float(np.asarray(raw).item()), norm.was_pint
    if isinstance(value, xr.DataArray):
        return float(np.asarray(value.data).item()), False
    return float(value), False


def convert_level_to_coord_units(
    level_value: float,
    level_unit: str,
    coord: xr.DataArray,
    *,
    name: str,
) -> Any:
    """Convert a target pressure level (e.g. 200 hPa) into *coord*'s native units.

    If *coord* has no unit metadata and is not Pint-backed, returns
    ``level_value`` unchanged for backward compatibility.
    """
    if is_pint_quantity(coord.data):
        ureg = get_unit_registry()
        coord_unit = coord.data.units
        src_unit = parse_cf_unit(level_unit, name=name)
        if not coord_unit.is_compatible_with(src_unit):
            raise _unit_mismatch_error(
                name, coord_unit, coord_unit, level_unit, src_unit
            )
        return ureg.Quantity(level_value, src_unit).to(coord_unit)

    raw_unit_attr = coord.attrs.get("units")
    if raw_unit_attr is None:
        return level_value

    unit_str = str(raw_unit_attr).strip()
    if normalize_unit_string(unit_str) == normalize_unit_string(level_unit):
        return level_value
    ureg = get_unit_registry()
    coord_unit = parse_cf_unit(unit_str, name=name)
    src_unit = parse_cf_unit(level_unit, name=name)
    if not coord_unit.is_compatible_with(src_unit):
        raise _unit_mismatch_error(name, unit_str, coord_unit, level_unit, src_unit)
    if coord_unit == src_unit:
        return level_value
    return float(ureg.Quantity(level_value, src_unit).to(coord_unit).magnitude)


def attach_pint_units(result: Any, unit_spec: Any) -> Any:
    """Attach Pint units to a scalar, NumPy array, or xarray DataArray output.

    Preserves CF ``attrs`` on ``xr.DataArray`` outputs.
    """
    ureg = get_unit_registry()
    if isinstance(unit_spec, str):
        pint_unit = parse_cf_unit(unit_spec, name="output")
    else:
        pint_unit = unit_spec

    if isinstance(result, xr.DataArray):
        if is_pint_quantity(result.data):
            return result
        return xr.DataArray(
            ureg.Quantity(result.data, pint_unit),
            dims=result.dims,
            coords=result.coords,
            name=result.name,
            attrs=result.attrs.copy(),
        )
    if is_pint_quantity(result):
        return result
    return ureg.Quantity(result, pint_unit)
