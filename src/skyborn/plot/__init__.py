"""Compatibility namespace re-exporting :mod:`skybornplot` (``skyborn-plot``)."""

from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING, Any

from .._package_alias import register_subpackage_alias

if TYPE_CHECKING:
    from skybornplot import (
        GradientFillBetween as GradientFillBetween,
        LicPlotSet as LicPlotSet,
        ProjectedRasterPlotSet as ProjectedRasterPlotSet,
        RepelLabelSet as RepelLabelSet,
        SplitVerticalAxes as SplitVerticalAxes,
        StreamlinePlotSet as StreamlinePlotSet,
        __version__ as __version__,
        add_centered_axes as add_centered_axes,
        add_equal_axes as add_equal_axes,
        arrow_contour as arrow_contour,
        arrow_contour_clabel as arrow_contour_clabel,
        create_figure as create_figure,
        createFigure as createFigure,
        curly_vector as curly_vector,
        curly_vector_key as curly_vector_key,
        geo_raster as geo_raster,
        gradient_fill_between as gradient_fill_between,
        healpix_plot as healpix_plot,
        lic_plot as lic_plot,
        raster_pcolormesh as raster_pcolormesh,
        reduced_gg_plot as reduced_gg_plot,
        repel_labels as repel_labels,
        scatter as scatter,
        shadow_contourf as shadow_contourf,
        split_vertical_axes as split_vertical_axes,
        streamline as streamline,
    )

register_subpackage_alias("skyborn.plot", "skybornplot")

import skybornplot as _skybornplot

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
