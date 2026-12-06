"""Compatibility namespace re-exporting :mod:`skybornplot` (``skyborn-plot``)."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

from .._package_alias import register_subpackage_alias

register_subpackage_alias("skyborn.plot", "skybornplot")

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GradientFillBetween": ("skybornplot.plotting", "GradientFillBetween"),
    "add_equal_axes": ("skybornplot.plotting", "add_equal_axes"),
    "add_centered_axes": ("skybornplot.plotting", "add_centered_axes"),
    "arrow_contour": ("skybornplot.contour", "arrow_contour"),
    "arrow_contour_clabel": ("skybornplot.contour", "arrow_contour_clabel"),
    "createFigure": ("skybornplot.plotting", "createFigure"),
    "curly_vector": ("skybornplot.vector", "curly_vector"),
    "curly_vector_key": ("skybornplot.vector", "curly_vector_key"),
    "gradient_fill_between": ("skybornplot.plotting", "gradient_fill_between"),
    "scatter": ("skybornplot.scatter", "scatter"),
    "shadow_contourf": ("skybornplot.contour", "shadow_contourf"),
}

__all__ = list(_LAZY_EXPORTS)


class _SkybornPlotCompatModule(types.ModuleType):
    """Keep exported callables from being shadowed by same-named submodule imports."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _LAZY_EXPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value

    skybornplot_mod = importlib.import_module("skybornplot")
    try:
        value = getattr(skybornplot_mod, name)
    except AttributeError:
        try:
            mod = importlib.import_module(f"skyborn.plot.{name}")
        except ImportError as exc:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from exc
        globals()[name] = mod
        return mod
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


sys.modules[__name__].__class__ = _SkybornPlotCompatModule
