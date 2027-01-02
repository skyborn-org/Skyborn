"""Spherical harmonic vector wind analysis for Skyborn.

This module is based on the ajdawson/windspharm project (https://github.com/ajdawson/windspharm),
originally authored by Andrew Dawson. The current version is maintained by Qianye Su and is licensed under the BSD-3-Clause.

Main Classes:
    VectorWind: Enhanced interface for wind analysis on regular grids
    ReducedVectorWind: Packed reduced-Gaussian wind analysis

Example:
    >>> from skyborn.windspharm import VectorWind
    >>> import numpy as np
    >>>
    >>> # Create sample wind data
    >>> nlat, nlon = 73, 144
    >>> u = np.random.randn(nlat, nlon)
    >>> v = np.random.randn(nlat, nlon)
    >>>
    >>> # Initialize VectorWind with type hints and modern interface
    >>> vw = VectorWind(u, v, gridtype='gaussian')
    >>>
    >>> # Calculate various fields with improved documentation
    >>> vorticity = vw.vorticity()
    >>> divergence = vw.divergence()
    >>> psi, chi = vw.sfvp()

Notes:
    The NumPy-facing ``VectorWind`` interface expects latitude to run
    north-to-south. If your array is south-to-north, reorder it first with
    ``skyborn.windspharm.tools.order_latdim`` or use the xarray interface,
    which handles latitude reordering automatically.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from . import reduced, standard, tools
from .reduced import ReducedVectorWind
from .standard import VectorWind

if TYPE_CHECKING:
    from . import xarray as xarray

__all__ = [
    "VectorWind",
    "ReducedVectorWind",
    "standard",
    "reduced",
    "tools",
    "xarray",
]


def __getattr__(name: str) -> Any:
    """Resolve optional submodules lazily on first access."""
    if name == "xarray":
        module = import_module(f"{__name__}.xarray")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy submodule exports in interactive introspection."""
    return sorted(set(globals()) | set(__all__))


__author__ = "Qianye Su"
__license__ = "BSD-3-Clause"
