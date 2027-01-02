"""Lightweight type-detection and lazy dispatch helpers for xarray auto-dispatch.

This module intentionally avoids importing ``xarray`` or ``numpy`` at import time
so that importing ``skyborn`` or NumPy-only code paths does not pay the startup
cost of loading ``xarray`` until a caller actually passes an
``xarray.DataArray``.
"""

from __future__ import annotations

import numbers
import sys
from collections.abc import Collection, Mapping
from importlib import import_module
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from xarray import DataArray

__all__ = [
    "any_xarray_dataarray",
    "extract_uv_xarray_args",
    "is_real_scalar",
    "is_xarray_dataarray",
    "load_xarray_attr",
    "reject_unsupported_kwargs",
    "validate_all_xarray_dataarrays",
]


def is_xarray_dataarray(obj: Any) -> TypeGuard[DataArray]:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` without loading xarray."""
    xr_mod = sys.modules.get("xarray")
    if xr_mod is None:
        return False
    dataarray_cls = getattr(xr_mod, "DataArray", None)
    return dataarray_cls is not None and isinstance(obj, dataarray_cls)


def any_xarray_dataarray(*objs: Any) -> bool:
    """Return ``True`` if any object in ``objs`` is an ``xarray.DataArray``."""
    xr_mod = sys.modules.get("xarray")
    if xr_mod is None:
        return False
    dataarray_cls = getattr(xr_mod, "DataArray", None)
    if dataarray_cls is None:
        return False
    return any(isinstance(obj, dataarray_cls) for obj in objs)


def is_real_scalar(obj: Any) -> bool:
    """Return ``True`` for non-boolean real scalars without importing NumPy."""
    return isinstance(obj, numbers.Real) and not isinstance(obj, bool)


def load_xarray_attr(package_name: str, attr_name: str) -> Any:
    """Lazily import ``<package_name>.xarray`` and return ``attr_name``."""
    module = import_module(f"{package_name}.xarray")
    return getattr(module, attr_name)


def validate_all_xarray_dataarrays(
    func_name: str,
    named_values: Mapping[str, Any],
    *,
    allow_scalar_names: Collection[str] = (),
) -> None:
    """Validate that all named inputs are ``xarray.DataArray`` objects.

    Raises a descriptive ``TypeError`` when a caller mixes ``xarray.DataArray``
    and NumPy/non-DataArray inputs.
    """
    allow_scalars = set(allow_scalar_names)
    invalid_names: list[str] = []
    for name, value in named_values.items():
        if is_xarray_dataarray(value):
            continue
        if name in allow_scalars and is_real_scalar(value):
            continue
        invalid_names.append(name)

    if not invalid_names:
        return

    joined = ", ".join(invalid_names)
    if allow_scalars and all(name in allow_scalars for name in invalid_names):
        raise TypeError(
            f"Mixed xarray.DataArray and NumPy inputs are not supported in "
            f"{func_name}(): pass {joined} as xarray.DataArray objects "
            f"(or real scalars for 1D profiles), or pass all inputs as NumPy arrays."
        )
    raise TypeError(
        f"Mixed xarray.DataArray and NumPy inputs are not supported in "
        f"{func_name}(): pass {joined} as xarray.DataArray objects, "
        f"or pass all inputs as NumPy arrays."
    )


def extract_uv_xarray_args(
    cls_name: str,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[Any, Any, dict[str, Any]] | None:
    """Extract and validate ``(u, v, remaining_kwargs)`` if either is a DataArray.

    Returns ``None`` when neither ``u`` nor ``v`` is an ``xarray.DataArray``.
    Raises ``TypeError`` on duplicate/missing ``u``/``v`` or mixed inputs.
    """
    has_u_pos = len(args) >= 1
    has_v_pos = len(args) >= 2
    u_val = args[0] if has_u_pos else kwargs.get("u")
    v_val = args[1] if has_v_pos else kwargs.get("v")
    if not any_xarray_dataarray(u_val, v_val):
        return None
    remaining_kwargs = dict(kwargs)
    for name, has_pos in (("u", has_u_pos), ("v", has_v_pos)):
        if has_pos:
            if name in remaining_kwargs:
                raise TypeError(
                    f"{cls_name}() got multiple values for argument {name!r}"
                )
        elif name in remaining_kwargs:
            remaining_kwargs.pop(name)
        else:
            raise TypeError(
                f"{cls_name}() missing 1 required positional argument: {name!r}"
            )
    validate_all_xarray_dataarrays(cls_name, {"u": u_val, "v": v_val})
    return u_val, v_val, remaining_kwargs


def reject_unsupported_kwargs(
    func_name: str,
    kwargs: Mapping[str, Any],
    disallowed: Collection[str],
    *,
    context: str,
    hint: str | None = None,
) -> None:
    """Raise a clear ``TypeError`` if any disallowed keyword argument was passed."""
    bad = [name for name in disallowed if name in kwargs]
    if not bad:
        return
    formatted = ", ".join(repr(name) for name in sorted(bad))
    message = (
        f"{func_name}() got unsupported keyword argument(s) for {context}: "
        f"{formatted}."
    )
    if hint:
        message = f"{message} {hint}"
    raise TypeError(message)
