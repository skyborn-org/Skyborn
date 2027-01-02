"""Calculation routines for Skyborn.

The calculation package exposes historical convenience imports lazily. This
keeps ``import skyborn.calc`` and imports of leaf modules such as
``skyborn.calc.calculations`` from pulling in compiled extension stacks that are
only needed by specific diagnostics.

This module contains various calculation functions including:
- Statistical calculations and linear regression
- Emergent constraint methods
- PDF calculations and analysis
- Mann-Kendall trend analysis
- WMO tropopause calculation (with Fortran extensions)
- Geostrophic wind calculation (with SIMD-optimized Fortran extensions)
- Tropical cyclone potential intensity calculation (with Fortran extensions)
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_SUBMODULE_EXPORTS = {
    "GPI",
    "cape",
    "causality",
    "dcape",
    "filter",
    "geostrophic",
    "growth_rate",
    "mann_kendall",
    "srh",
    "troposphere",
    "ventilation",
}
_OBJECT_EXPORTS = {
    # Statistical calculations.
    "calculate_potential_temperature": (
        "skyborn.calc.calculations",
        "calculate_potential_temperature",
    ),
    "convert_longitude_range": (
        "skyborn.calc.calculations",
        "convert_longitude_range",
    ),
    "kendall_correlation": ("skyborn.calc.calculations", "kendall_correlation"),
    "linear_regression": ("skyborn.calc.calculations", "linear_regression"),
    "pearson_correlation": ("skyborn.calc.calculations", "pearson_correlation"),
    "spatial_correlation": ("skyborn.calc.calculations", "spatial_correlation"),
    "spearman_correlation": ("skyborn.calc.calculations", "spearman_correlation"),
    "calculate_dcape": ("skyborn.calc.dcape", "calculate_dcape"),
    "ar1_fit_evenly": ("skyborn.calc.causality", "ar1_fit_evenly"),
    "sm_ar1_sim": ("skyborn.calc.causality", "sm_ar1_sim"),
    "Surrogate": ("skyborn.calc.causality", "Surrogate"),
    "granger_causality": ("skyborn.calc.causality", "granger_causality"),
    "phaseran": ("skyborn.calc.causality", "phaseran"),
    "liang": ("skyborn.calc.causality", "liang"),
    "liang_causality": ("skyborn.calc.causality", "liang_causality"),
    "signif_isopersist": (
        "skyborn.calc.causality",
        "signif_isopersist",
    ),
    "signif_isospec": ("skyborn.calc.causality", "signif_isospec"),
    # CAPE/CIN diagnostics (Fortran/C extension).
    "calculate_cape_cin": ("skyborn.calc.cape", "calculate_cape_cin"),
    "calculate_parcel_profile": ("skyborn.calc.cape", "calculate_parcel_profile"),
    "calculate_most_unstable_parcel": (
        "skyborn.calc.cape",
        "calculate_most_unstable_parcel",
    ),
    "calculate_most_unstable_cape_cin": (
        "skyborn.calc.cape",
        "calculate_most_unstable_cape_cin",
    ),
    "calculate_mixed_layer_cape_cin": (
        "skyborn.calc.cape",
        "calculate_mixed_layer_cape_cin",
    ),
    "calculate_bunkers_storm_motion": (
        "skyborn.calc.srh",
        "calculate_bunkers_storm_motion",
    ),
    "calculate_storm_relative_helicity": (
        "skyborn.calc.srh",
        "calculate_storm_relative_helicity",
    ),
    # Emergent constraints.
    "calc_GAUSSIAN_PDF": (
        "skyborn.calc.emergent_constraints",
        "calc_GAUSSIAN_PDF",
    ),
    "calc_PDF_EC": ("skyborn.calc.emergent_constraints", "calc_PDF_EC"),
    "calc_PDF_EC_PRIOR": (
        "skyborn.calc.emergent_constraints",
        "calc_PDF_EC_PRIOR",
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
    # Compiled or extension-backed diagnostics.
    "GeostrophicWind": ("skyborn.calc.geostrophic", "GeostrophicWind"),
    "geostrophic_speed": ("skyborn.calc.geostrophic", "geostrophic_speed"),
    "geostrophic_uv": ("skyborn.calc.geostrophic", "geostrophic_uv"),
    "geostrophic_wind": ("skyborn.calc.geostrophic", "geostrophic_wind"),
    "potential_intensity": ("skyborn.calc.GPI.core", "potential_intensity"),
    # Tropical cyclone ventilation index (Chavas et al. 2025).
    "absolute_vorticity_850": (
        "skyborn.calc.ventilation",
        "absolute_vorticity_850",
    ),
    "air_sea_disequilibrium": (
        "skyborn.calc.ventilation",
        "air_sea_disequilibrium",
    ),
    "entropy_deficit": ("skyborn.calc.ventilation", "entropy_deficit"),
    "genesis_potential_index": (
        "skyborn.calc.ventilation",
        "genesis_potential_index",
    ),
    "ventilation_components": (
        "skyborn.calc.ventilation",
        "ventilation_components",
    ),
    "ventilated_pi": ("skyborn.calc.ventilation", "ventilated_pi"),
    "ventilation_index": ("skyborn.calc.ventilation", "ventilation_index"),
    "vertical_wind_shear": ("skyborn.calc.ventilation", "vertical_wind_shear"),
    "baroc_growth_rate": ("skyborn.calc.growth_rate", "baroc_growth_rate"),
    "barot_growth_rate": ("skyborn.calc.growth_rate", "barot_growth_rate"),
    "trop_wmo": ("skyborn.calc.troposphere", "trop_wmo"),
    "trop_wmo_profile": ("skyborn.calc.troposphere", "trop_wmo_profile"),
    # Mann-Kendall trend analysis.
    "mann_kendall_multidim": (
        "skyborn.calc.mann_kendall",
        "mann_kendall_multidim",
    ),
    "mann_kendall_test": ("skyborn.calc.mann_kendall", "mann_kendall_test"),
    "mann_kendall_xarray": ("skyborn.calc.mann_kendall", "mann_kendall_xarray"),
    "mk_multidim": ("skyborn.calc.mann_kendall", "mk_multidim"),
    "mk_test": ("skyborn.calc.mann_kendall", "mk_test"),
    "partial_mann_kendall_multidim": (
        "skyborn.calc.mann_kendall",
        "partial_mann_kendall_multidim",
    ),
    "partial_mann_kendall_test": (
        "skyborn.calc.mann_kendall",
        "partial_mann_kendall_test",
    ),
    "partial_mann_kendall_xarray": (
        "skyborn.calc.mann_kendall",
        "partial_mann_kendall_xarray",
    ),
    "partial_multidim": ("skyborn.calc.mann_kendall", "partial_multidim"),
    "partial_test": ("skyborn.calc.mann_kendall", "partial_test"),
    "trend_analysis": ("skyborn.calc.mann_kendall", "trend_analysis"),
}

__all__ = sorted((*_SUBMODULE_EXPORTS, *_OBJECT_EXPORTS))

if TYPE_CHECKING:
    from skyborn.calc import GPI as GPI
    from skyborn.calc import cape as cape
    from skyborn.calc import causality as causality
    from skyborn.calc import dcape as dcape
    from skyborn.calc import filter as filter
    from skyborn.calc import geostrophic as geostrophic
    from skyborn.calc import growth_rate as growth_rate
    from skyborn.calc import mann_kendall as mann_kendall
    from skyborn.calc import srh as srh
    from skyborn.calc import troposphere as troposphere
    from skyborn.calc import ventilation as ventilation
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
    from skyborn.calc.cape import calculate_cape_cin as calculate_cape_cin
    from skyborn.calc.cape import (
        calculate_mixed_layer_cape_cin as calculate_mixed_layer_cape_cin,
    )
    from skyborn.calc.cape import (
        calculate_most_unstable_cape_cin as calculate_most_unstable_cape_cin,
    )
    from skyborn.calc.cape import (
        calculate_most_unstable_parcel as calculate_most_unstable_parcel,
    )
    from skyborn.calc.cape import calculate_parcel_profile as calculate_parcel_profile
    from skyborn.calc.causality import Surrogate as Surrogate
    from skyborn.calc.causality import ar1_fit_evenly as ar1_fit_evenly
    from skyborn.calc.causality import granger_causality as granger_causality
    from skyborn.calc.causality import liang as liang
    from skyborn.calc.causality import liang_causality as liang_causality
    from skyborn.calc.causality import phaseran as phaseran
    from skyborn.calc.causality import signif_isopersist as signif_isopersist
    from skyborn.calc.causality import signif_isospec as signif_isospec
    from skyborn.calc.causality import sm_ar1_sim as sm_ar1_sim
    from skyborn.calc.dcape import calculate_dcape as calculate_dcape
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
    from skyborn.calc.geostrophic import GeostrophicWind as GeostrophicWind
    from skyborn.calc.geostrophic import geostrophic_speed as geostrophic_speed
    from skyborn.calc.geostrophic import geostrophic_uv as geostrophic_uv
    from skyborn.calc.geostrophic import geostrophic_wind as geostrophic_wind
    from skyborn.calc.GPI.core import potential_intensity as potential_intensity
    from skyborn.calc.growth_rate import baroc_growth_rate as baroc_growth_rate
    from skyborn.calc.growth_rate import barot_growth_rate as barot_growth_rate
    from skyborn.calc.mann_kendall import mann_kendall_multidim as mann_kendall_multidim
    from skyborn.calc.mann_kendall import mann_kendall_test as mann_kendall_test
    from skyborn.calc.mann_kendall import mann_kendall_xarray as mann_kendall_xarray
    from skyborn.calc.mann_kendall import mk_multidim as mk_multidim
    from skyborn.calc.mann_kendall import mk_test as mk_test
    from skyborn.calc.mann_kendall import (
        partial_mann_kendall_multidim as partial_mann_kendall_multidim,
    )
    from skyborn.calc.mann_kendall import (
        partial_mann_kendall_test as partial_mann_kendall_test,
    )
    from skyborn.calc.mann_kendall import (
        partial_mann_kendall_xarray as partial_mann_kendall_xarray,
    )
    from skyborn.calc.mann_kendall import partial_multidim as partial_multidim
    from skyborn.calc.mann_kendall import partial_test as partial_test
    from skyborn.calc.mann_kendall import trend_analysis as trend_analysis
    from skyborn.calc.srh import (
        calculate_bunkers_storm_motion as calculate_bunkers_storm_motion,
    )
    from skyborn.calc.srh import (
        calculate_storm_relative_helicity as calculate_storm_relative_helicity,
    )
    from skyborn.calc.troposphere import trop_wmo as trop_wmo
    from skyborn.calc.troposphere import trop_wmo_profile as trop_wmo_profile
    from skyborn.calc.ventilation import (
        absolute_vorticity_850 as absolute_vorticity_850,
    )
    from skyborn.calc.ventilation import (
        air_sea_disequilibrium as air_sea_disequilibrium,
    )
    from skyborn.calc.ventilation import entropy_deficit as entropy_deficit
    from skyborn.calc.ventilation import (
        genesis_potential_index as genesis_potential_index,
    )
    from skyborn.calc.ventilation import ventilated_pi as ventilated_pi
    from skyborn.calc.ventilation import (
        ventilation_components as ventilation_components,
    )
    from skyborn.calc.ventilation import ventilation_index as ventilation_index
    from skyborn.calc.ventilation import vertical_wind_shear as vertical_wind_shear


def __getattr__(name: str) -> Any:
    """Resolve calculation package compatibility exports on first access."""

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
