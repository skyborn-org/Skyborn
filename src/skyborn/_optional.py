"""Shared lazy-import helper for optional Skyborn dependencies."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType


def import_optional_dependency(
    module_name: str,
    *,
    extra: str,
    feature: str,
    package_name: str | None = None,
) -> ModuleType:
    """Import an optional dependency or raise an actionable ``ImportError``.

    Parameters
    ----------
    module_name : str
        Fully qualified Python module name to import (e.g. ``"metpy.calc"``).
    extra : str
        Skyborn optional-dependencies extra name (e.g. ``"meteo"``).
    feature : str
        Human-readable function or feature name for the error message.
    package_name : str, optional
        Distribution/PyPI package name to show in ``pip install`` instructions.
        Defaults to the top-level module name of ``module_name``.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    ImportError
        If ``module_name`` cannot be imported, with exact ``pip install``
        instructions for both the package and the matching Skyborn extra.
    """
    pkg = package_name or module_name.split(".", 1)[0]
    try:
        return import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"{feature} requires the optional package '{pkg}'. "
            f"Install it with `pip install {pkg}` or "
            f'`pip install "skyborn[{extra}]"`.'
        ) from exc
