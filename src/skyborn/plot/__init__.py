"""Compatibility namespace re-exporting :mod:`skybornplot` (``skyborn-plot``)."""

from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING, Any

from .._package_alias import import_companion_module, register_subpackage_alias

if TYPE_CHECKING:
    from skybornplot import (
        GradientFillBetween,
        LicPlotSet,
        ProjectedRasterPlotSet,
        RepelLabelSet,
        SplitVerticalAxes,
        StreamlinePlotSet,
        __version__,
        add_centered_axes,
        add_equal_axes,
        arrow_contour,
        arrow_contour_clabel,
        create_figure,
        createFigure,
        curly_vector,
        curly_vector_key,
        geo_raster,
        gradient_fill_between,
        healpix_plot,
        lic_plot,
        raster_pcolormesh,
        reduced_gg_plot,
        repel_labels,
        scatter,
        shadow_contourf,
        split_vertical_axes,
        streamline,
    )

register_subpackage_alias(
    "skyborn.plot",
    "skybornplot",
    distribution="skyborn-plot",
    install_hint="pip install skyborn-plot",
)

_skybornplot = import_companion_module(
    "skybornplot",
    alias_name="skyborn.plot",
    distribution="skyborn-plot",
    install_hint="pip install skyborn-plot",
)

__all__: list[str] = list(_skybornplot.__all__)

_GUARDED_EXPORTS: frozenset[str] = frozenset(
    getattr(_skybornplot, "_LAZY_EXPORTS", __all__)
)


class _SkybornPlotCompatModule(types.ModuleType):
    """Keep exported callables from being shadowed by same-named submodule imports."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _GUARDED_EXPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> Any:
    try:
        value = getattr(_skybornplot, name)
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
