"""Compatibility namespace re-exporting :mod:`skybornspharm` (``skyborn-spharm``)."""

from __future__ import annotations

import importlib
from typing import Any

import skybornspharm as _skybornspharm
from skybornspharm import (
    GridFillInfo,
    GridFillPlan,
    ReducedGaussianSpharmt,
    ReducedGaussianTransform,
    SpherepackError,
    Spharmt,
    SpharmTransform,
    ValidationError,
    gaussian_lats_wts,
    getgeodesicpts,
    getspecindx,
    gridfill,
    gridfill_vector,
    invlap,
    lap,
    legendre,
    regrid,
    specintrp,
)

from .._package_alias import register_subpackage_alias

register_subpackage_alias("skyborn.spharm", "skybornspharm")

__author__ = getattr(_skybornspharm, "__author__", "Qianye Su")
__license__ = getattr(_skybornspharm, "__license__", "BSD-3-Clause")
__all__ = [
    "Spharmt",
    "SpharmTransform",
    "SpherepackError",
    "ValidationError",
    "regrid",
    "lap",
    "invlap",
    "gaussian_lats_wts",
    "getspecindx",
    "getgeodesicpts",
    "legendre",
    "specintrp",
    "ReducedGaussianSpharmt",
    "ReducedGaussianTransform",
    "gridfill",
    "gridfill_vector",
    "GridFillPlan",
    "GridFillInfo",
]


def __getattr__(name: str) -> Any:
    try:
        return getattr(_skybornspharm, name)
    except AttributeError:
        try:
            mod = importlib.import_module(f"skyborn.spharm.{name}")
            globals()[name] = mod
            return mod
        except ImportError as exc:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from exc


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
