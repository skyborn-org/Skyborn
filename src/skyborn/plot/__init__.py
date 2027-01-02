"""Compatibility namespace re-exporting :mod:`skybornplot` (``skyborn-plot``)."""

from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING, Any

from .._package_alias import import_companion_module, register_subpackage_alias

if TYPE_CHECKING:
    from skybornplot import GradientFillBetween as GradientFillBetween
    from skybornplot import LicPlotSet as LicPlotSet
    from skybornplot import ProjectedRasterPlotSet as ProjectedRasterPlotSet
    from skybornplot import RepelLabelSet as RepelLabelSet
    from skybornplot import SplitVerticalAxes as SplitVerticalAxes
    from skybornplot import StreamlinePlotSet as StreamlinePlotSet
    from skybornplot import __version__ as __version__
    from skybornplot import add_centered_axes as add_centered_axes
    from skybornplot import add_equal_axes as add_equal_axes
    from skybornplot import arrow_contour as arrow_contour
    from skybornplot import arrow_contour_clabel as arrow_contour_clabel
    from skybornplot import create_figure as create_figure
    from skybornplot import createFigure as createFigure
    from skybornplot import curly_vector as curly_vector
    from skybornplot import curly_vector_key as curly_vector_key
    from skybornplot import geo_raster as geo_raster
    from skybornplot import gradient_fill_between as gradient_fill_between
    from skybornplot import healpix_plot as healpix_plot
    from skybornplot import lic_plot as lic_plot
    from skybornplot import raster_pcolormesh as raster_pcolormesh
    from skybornplot import reduced_gg_plot as reduced_gg_plot
    from skybornplot import repel_labels as repel_labels
    from skybornplot import scatter as scatter
    from skybornplot import shadow_contourf as shadow_contourf
    from skybornplot import split_vertical_axes as split_vertical_axes
    from skybornplot import streamline as streamline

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
