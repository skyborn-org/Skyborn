"""Top-level package for Skyborn.

The package root intentionally stays lightweight. Public convenience exports are
resolved lazily so that ``import skyborn`` does not import optional plotting,
xarray, or compiled-extension stacks before they are needed.
"""

from __future__ import annotations

import logging
from importlib import import_module
from typing import TYPE_CHECKING, Any

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "0.5.4"

_SUBMODULE_EXPORTS = {
    "ROF",
    "calc",
    "causality",
    "cdo",
    "datasets",
    "gradients",
    "gridfill",
    "interp",
    "plot",
    "spharm",
    "windspharm",
}

_OBJECT_EXPORTS = {
    # Calculation convenience exports kept for backward compatibility.
    "calc_GAUSSIAN_PDF": (
        "skyborn.calc.emergent_constraints",
        "calc_GAUSSIAN_PDF",
    ),
    "calc_PDF_EC": ("skyborn.calc.emergent_constraints", "calc_PDF_EC"),
    "calc_PDF_EC_PRIOR": (
        "skyborn.calc.emergent_constraints",
        "calc_PDF_EC_PRIOR",
    ),
    "calculate_potential_temperature": (
        "skyborn.calc.calculations",
        "calculate_potential_temperature",
    ),
    "convert_longitude_range": (
        "skyborn.calc.calculations",
        "convert_longitude_range",
    ),
    "emergent_constraint_posterior": (
        "skyborn.calc.emergent_constraints",
        "emergent_constraint_posterior",
    ),
    "emergent_constraint_prior": (
        "skyborn.calc.emergent_constraints",
        "emergent_constraint_prior",
    ),
    "find_std_from_PDF": ("skyborn.calc.emergent_constraints", "find_std_from_PDF"),
    "gaussian_pdf": ("skyborn.calc.emergent_constraints", "gaussian_pdf"),
    "geostrophic": ("skyborn.calc", "geostrophic"),
    "kendall_correlation": ("skyborn.calc.calculations", "kendall_correlation"),
    "linear_regression": ("skyborn.calc.calculations", "linear_regression"),
    "mann_kendall_multidim": (
        "skyborn.calc.mann_kendall",
        "mann_kendall_multidim",
    ),
    "mann_kendall_test": ("skyborn.calc.mann_kendall", "mann_kendall_test"),
    "mann_kendall_xarray": ("skyborn.calc.mann_kendall", "mann_kendall_xarray"),
    "mk_multidim": ("skyborn.calc.mann_kendall", "mk_multidim"),
    "mk_test": ("skyborn.calc.mann_kendall", "mk_test"),
    "pearson_correlation": ("skyborn.calc.calculations", "pearson_correlation"),
    "potential_intensity": ("skyborn.calc.GPI.core", "potential_intensity"),
    "spatial_correlation": ("skyborn.calc.calculations", "spatial_correlation"),
    "spearman_correlation": ("skyborn.calc.calculations", "spearman_correlation"),
    "trend_analysis": ("skyborn.calc.mann_kendall", "trend_analysis"),
    "troposphere": ("skyborn.calc", "troposphere"),
    # Top-level science utilities.
    "granger_causality": ("skyborn.calc.causality", "granger_causality"),
    "liang_causality": ("skyborn.calc.causality", "liang_causality"),
    "Surrogate": ("skyborn.calc.causality", "Surrogate"),
    "calculate_gradient": ("skyborn.gradients", "calculate_gradient"),
    "calculate_meridional_gradient": (
        "skyborn.gradients",
        "calculate_meridional_gradient",
    ),
    "calculate_vertical_gradient": (
        "skyborn.gradients",
        "calculate_vertical_gradient",
    ),
    "calculate_zonal_gradient": ("skyborn.gradients", "calculate_zonal_gradient"),
    # Historical gridfill aliases.
    "fill": ("skyborn.gridfill.gridfill", "fill"),
    "gridfill_fill": ("skyborn.gridfill.gridfill", "fill"),
}

__all__ = sorted((*_SUBMODULE_EXPORTS, *_OBJECT_EXPORTS, "__version__"))

if TYPE_CHECKING:
    from skyborn import ROF as ROF
    from skyborn import calc as calc
    from skyborn import causality as causality
    from skyborn import cdo as cdo
    from skyborn import datasets as datasets
    from skyborn import gradients as gradients
    from skyborn import gridfill as gridfill
    from skyborn import interp as interp
    from skyborn import plot as plot
    from skyborn import spharm as spharm
    from skyborn import windspharm as windspharm
    from skyborn.calc import geostrophic as geostrophic
    from skyborn.calc import troposphere as troposphere
    from skyborn.calc.calculations import (
        calculate_potential_temperature as calculate_potential_temperature,
    )
    from skyborn.calc.calculations import (
        convert_longitude_range as convert_longitude_range,
    )
    from skyborn.calc.calculations import kendall_correlation as kendall_correlation
    from skyborn.calc.calculations import linear_regression as linear_regression
    from skyborn.calc.calculations import pearson_correlation as pearson_correlation
    from skyborn.calc.calculations import spatial_correlation as spatial_correlation
    from skyborn.calc.calculations import spearman_correlation as spearman_correlation
    from skyborn.calc.causality import Surrogate as Surrogate
    from skyborn.calc.causality import granger_causality as granger_causality
    from skyborn.calc.causality import liang_causality as liang_causality
    from skyborn.calc.emergent_constraints import calc_GAUSSIAN_PDF as calc_GAUSSIAN_PDF
    from skyborn.calc.emergent_constraints import calc_PDF_EC as calc_PDF_EC
    from skyborn.calc.emergent_constraints import calc_PDF_EC_PRIOR as calc_PDF_EC_PRIOR
    from skyborn.calc.emergent_constraints import (
        emergent_constraint_posterior as emergent_constraint_posterior,
    )
    from skyborn.calc.emergent_constraints import (
        emergent_constraint_prior as emergent_constraint_prior,
    )
    from skyborn.calc.emergent_constraints import find_std_from_PDF as find_std_from_PDF
    from skyborn.calc.emergent_constraints import gaussian_pdf as gaussian_pdf
    from skyborn.calc.GPI.core import potential_intensity as potential_intensity
    from skyborn.calc.mann_kendall import mann_kendall_multidim as mann_kendall_multidim
    from skyborn.calc.mann_kendall import mann_kendall_test as mann_kendall_test
    from skyborn.calc.mann_kendall import mann_kendall_xarray as mann_kendall_xarray
    from skyborn.calc.mann_kendall import mk_multidim as mk_multidim
    from skyborn.calc.mann_kendall import mk_test as mk_test
    from skyborn.calc.mann_kendall import trend_analysis as trend_analysis
    from skyborn.gradients import calculate_gradient as calculate_gradient
    from skyborn.gradients import (
        calculate_meridional_gradient as calculate_meridional_gradient,
    )
    from skyborn.gradients import (
        calculate_vertical_gradient as calculate_vertical_gradient,
    )
    from skyborn.gradients import calculate_zonal_gradient as calculate_zonal_gradient
    from skyborn.gridfill.gridfill import fill as fill
    from skyborn.gridfill.gridfill import (  # noqa: F401  # isort: skip
        fill as gridfill_fill,
    )


def __getattr__(name: str) -> Any:
    """Resolve legacy top-level exports on first access."""

    if name in _SUBMODULE_EXPORTS:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module

    if name in _OBJECT_EXPORTS:
        module_name, object_name = _OBJECT_EXPORTS[name]
        value = getattr(import_module(module_name), object_name)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy exports in interactive introspection."""

    return sorted(set(globals()) | set(__all__))
