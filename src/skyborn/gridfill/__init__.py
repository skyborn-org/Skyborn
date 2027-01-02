"""
GridFill Module for Skyborn
===========================

Unified gap-filling facade for planar, spherical, vector, xarray, and
plan-based missing-value interpolation in Skyborn.

This namespace exposes both the modern spherical/spectral gap-filling suite
(delegating to ``skybornspharm`` and the Rust ``skybornbackend`` kernels) and
the legacy planar 2D Poisson relaxation interface:

High-level spherical & vector API (from ``skybornspharm``):
    - :func:`gridfill`: Fill missing values in global scalar fields on
      regular, Gaussian, or reduced Gaussian grids (harmonic, biharmonic,
      blend, screened, spectral, or Poisson methods).
    - :func:`gridfill_vector`: Fill missing values in paired vector wind
      fields ``(u, v)`` on the sphere.
    - :class:`GridFillPlan`: High-level reusable fixed-mask plan accepting
      boolean masks, latitudes in degrees, ``gridtype``, ``layout``,
      ``lat_order``, ``precision``, and PDE or ``"spectral"`` methods for
      repeated multi-time/level fields via ``gridfill(..., plan=plan)``.
    - :class:`GridFillInfo`: Convergence and geometry metadata dataclass
      returned when ``return_info=True``.

Low-level Rust backend plan classes (from ``skybornbackend.gridfill._gridfill``):
    - :class:`SphericalPlan`: Low-level precomputed spherical regular/Gaussian
      grid-fill plan operating directly on colatitude in radians (N-to-S) and
      ``int32`` (0/1) masks with in-place ``.fill()`` / ``.fill_uv()`` methods.
    - :class:`ReducedPlan`: Low-level precomputed reduced Gaussian grid-fill
      plan operating on ``int64`` longitude counts ``pl``, colatitude in
      radians, and ``int32`` masks with in-place ``.fill()`` / ``.fill_uv()``.

Legacy planar 2D Poisson API:
    - :func:`fill`: Fill missing values in ``numpy.ma.MaskedArray`` grids using
      planar 2D Poisson relaxation (based on Andrew Dawson's ``gridfill``).

Xarray interface:
    - :mod:`skyborn.gridfill.xarray`: Coordinate-aware ``gridfill``,
      ``gridfill_vector``, and legacy ``fill`` helpers for
      ``xarray.DataArray`` objects.

Choosing a plan class:
    Use :class:`GridFillPlan` for most Python and xarray workflows; it handles
    boolean masks, latitude ordering, unit conversion, and spectral or PDE
    methods automatically. Use :class:`SphericalPlan` or :class:`ReducedPlan`
    only when you need direct, zero-overhead access to the low-level Rust
    solver with pre-converted radian colatitudes and ``int32`` masks.

Examples:
    Modern spherical scalar gap filling:

    >>> import numpy as np
    >>> from skyborn.gridfill import gridfill, GridFillPlan
    >>>
    >>> lats = np.linspace(90, -90, 19)
    >>> data = np.zeros((19, 36), dtype=np.float64)
    >>> data[8:11, 15:18] = np.nan
    >>> filled, info = gridfill(data, lat=lats, return_info=True)

    Xarray interface with automatic latitude/longitude detection:

    >>> from skyborn.gridfill.xarray import gridfill as xr_gridfill
    >>> filled_da = xr_gridfill(data_array)

    Legacy planar Poisson interface with masked arrays:

    >>> import numpy.ma as ma
    >>> from skyborn.gridfill import fill
    >>> filled_data, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-4)

Notes:
    Core computational kernels execute in the compiled Pure-Rust
    ``skybornbackend.gridfill._gridfill`` and ``skybornspharm`` backends.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from . import xarray
from .gridfill import fill

from skybornbackend.gridfill._gridfill import ReducedPlan, SphericalPlan
from skybornspharm import GridFillInfo, GridFillPlan, gridfill, gridfill_vector

__all__ = [
    "fill",
    "gridfill",
    "gridfill_vector",
    "GridFillPlan",
    "GridFillInfo",
    "SphericalPlan",
    "ReducedPlan",
    "xarray",
]

_GUARDED_EXPORTS: frozenset[str] = frozenset({"gridfill"})


class _SkybornGridfillModule(types.ModuleType):
    """Keep exported callables from being shadowed by same-named submodule imports."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _GUARDED_EXPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _SkybornGridfillModule
