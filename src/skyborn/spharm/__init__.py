"""Compatibility namespace re-exporting :mod:`skybornspharm` (``skyborn-spharm``)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .._package_alias import import_companion_module, register_subpackage_alias

if TYPE_CHECKING:
    from skybornspharm import (
        GridFillInfo,
        GridFillPlan,
        ReducedGaussianSpharmt,
        ReducedGaussianTransform,
        Spharmt,
        SpharmTransform,
        SpherepackError,
        ValidationError,
        gaussian_lats_wts,
        get_workers,
        getgeodesicpts,
        getspecindx,
        gridfill,
        gridfill_vector,
        invlap,
        lap,
        legendre,
        regrid,
        set_workers,
        specintrp,
    )

register_subpackage_alias(
    "skyborn.spharm",
    "skybornspharm",
    distribution="skyborn-spharm",
    install_hint="pip install skyborn-spharm",
)

_skybornspharm = import_companion_module(
    "skybornspharm",
    alias_name="skyborn.spharm",
    distribution="skyborn-spharm",
    install_hint="pip install skyborn-spharm",
)

__author__ = getattr(_skybornspharm, "__author__", "Qianye Su")
__license__ = getattr(_skybornspharm, "__license__", "BSD-3-Clause")
__all__ = [
    "get_workers",
    "set_workers",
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

for _name in __all__:
    globals()[_name] = getattr(_skybornspharm, _name)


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
