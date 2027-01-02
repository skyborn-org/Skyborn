"""Shared parameter-normalization and deprecation-shim utilities.

This module intentionally uses only the Python standard library so that
importing it adds zero startup overhead and preserves lazy ``xarray`` imports.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

__all__ = [
    "UNSET",
    "resolve_deprecated_kwargs",
    "resolve_deprecated_kwargs_with_sources",
    "warn_deprecated_param",
]

UNSET: Any = object()


def warn_deprecated_param(
    func_name: str,
    legacy_name: str,
    canonical_name: str,
    *,
    removal_version: str = "1.0",
    stacklevel: int = 3,
) -> None:
    """Emit a ``DeprecationWarning`` pointing to the caller."""
    warnings.warn(
        f"{func_name}() parameter `{legacy_name}` is deprecated and will be "
        f"removed in Skyborn {removal_version}; use `{canonical_name}` instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def resolve_deprecated_kwargs_with_sources(
    func_name: str,
    canonical_values: Mapping[str, Any],
    alias_map: Mapping[str, str],
    legacy_kwargs: dict[str, Any],
    *,
    defaults: Mapping[str, Any] | None = None,
    allow_extra: bool = False,
    removal_version: str = "1.0",
    stacklevel: int = 3,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Resolve legacy keyword aliases to canonical parameter names.

    Parameters
    ----------
    func_name : str
        Public function name used in warning and error messages.
    canonical_values : Mapping[str, Any]
        Mapping of canonical parameter names to values passed explicitly by the
        caller. Values that are ``None`` or :data:`UNSET` are treated as not
        supplied for conflict detection.
    alias_map : Mapping[str, str]
        Mapping from deprecated keyword argument name to canonical name.
    legacy_kwargs : dict[str, Any]
        Mutable keyword-argument dictionary captured via ``**legacy_kwargs``
        (or ``**kwargs``). Recognized legacy aliases are popped in place.
    defaults : Mapping[str, Any], optional
        Optional default values applied when a canonical parameter remains
        ``None`` or :data:`UNSET` after resolving aliases.
    allow_extra : bool, default False
        If ``False``, raise ``TypeError`` if unrecognized keys remain in
        ``legacy_kwargs``.
    removal_version : str, default "1.0"
        Target Skyborn release version cited in deprecation warnings.
    stacklevel : int, default 3
        Stack level forwarded to :func:`warnings.warn` so warnings point to the
        user's call site.

    Returns
    -------
    resolved : dict[str, Any]
        Mapping of canonical parameter names to resolved values.
    sources : dict[str, str]
        Mapping of canonical parameter names to the argument name actually
        supplied by the caller (either canonical or legacy).
    """
    resolved: dict[str, Any] = dict(canonical_values)
    sources: dict[str, str] = {}

    for canonical_name, value in canonical_values.items():
        if value is not None and value is not UNSET:
            sources[canonical_name] = canonical_name

    for legacy_name, canonical_name in alias_map.items():
        if legacy_name not in legacy_kwargs:
            continue

        legacy_value = legacy_kwargs.pop(legacy_name)
        if canonical_name in sources:
            existing = sources[canonical_name]
            raise TypeError(
                f"{func_name}() received conflicting arguments `{existing}` and "
                f"`{legacy_name}`; use only `{canonical_name}`."
            )

        warn_deprecated_param(
            func_name,
            legacy_name,
            canonical_name,
            removal_version=removal_version,
            stacklevel=stacklevel + 1,
        )
        resolved[canonical_name] = legacy_value
        sources[canonical_name] = legacy_name

    if not allow_extra and legacy_kwargs:
        unexpected = ", ".join(f"`{name}`" for name in sorted(legacy_kwargs))
        raise TypeError(
            f"{func_name}() got unexpected keyword argument(s): {unexpected}"
        )

    if defaults is not None:
        for canonical_name, default_val in defaults.items():
            current = resolved.get(canonical_name, UNSET)
            if current is None or current is UNSET:
                resolved[canonical_name] = default_val

    return resolved, sources


def resolve_deprecated_kwargs(
    func_name: str,
    canonical_values: Mapping[str, Any],
    alias_map: Mapping[str, str],
    legacy_kwargs: dict[str, Any],
    *,
    defaults: Mapping[str, Any] | None = None,
    allow_extra: bool = False,
    removal_version: str = "1.0",
    stacklevel: int = 3,
) -> dict[str, Any]:
    """Resolve legacy keyword aliases to canonical parameter names.

    See :func:`resolve_deprecated_kwargs_with_sources` for parameter details.
    """
    resolved, _ = resolve_deprecated_kwargs_with_sources(
        func_name,
        canonical_values,
        alias_map,
        legacy_kwargs,
        defaults=defaults,
        allow_extra=allow_extra,
        removal_version=removal_version,
        stacklevel=stacklevel + 1,
    )
    return resolved
