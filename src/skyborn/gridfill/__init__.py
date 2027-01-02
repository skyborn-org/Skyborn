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
from importlib import import_module
from typing import TYPE_CHECKING, Any

from skybornbackend.gridfill._gridfill import ReducedPlan, SphericalPlan
from skybornspharm import (
    GridFillInfo,
    GridFillPlan,
)
from skybornspharm import gridfill as _spharm_gridfill
from skybornspharm import gridfill_vector as _spharm_gridfill_vector

from .._xarray_dispatch import (
    any_xarray_dataarray,
    is_xarray_dataarray,
    load_xarray_attr,
    reject_unsupported_kwargs,
    validate_all_xarray_dataarrays,
)
from .gridfill import fill

if TYPE_CHECKING:
    from . import xarray as xarray

_XARRAY_ONLY_KWARGS: frozenset[str] = frozenset({"x_dim", "y_dim", "keep_attrs"})
_NUMPY_ONLY_KWARGS: frozenset[str] = frozenset({"pl", "layout", "inplace"})


def gridfill(data: Any, **kwargs: Any) -> Any:
    """Fill missing values in a global scalar field on the sphere.

    Automatically dispatches ``xarray.DataArray`` inputs to
    :func:`skyborn.gridfill.xarray.gridfill` (preserving coordinates,
    dimension order, and attributes) and routes NumPy array inputs to
    :func:`skybornspharm.gridfill`.

    Parameters
    ----------
    data : numpy.ndarray or xarray.DataArray
        Global scalar field containing missing values (NaN, masked values, or
        locations specified by ``mask``). Supports regular, Gaussian, and
        (for NumPy inputs) packed reduced Gaussian grids.
    **kwargs : Any
        Solver and grid options forwarded to :func:`skybornspharm.gridfill`
        or :func:`skyborn.gridfill.xarray.gridfill`, including ``mask``,
        ``gridtype``, ``lat``, ``pl``, ``rsphere``, ``method``, ``init``,
        ``tol``, ``max_iter``, ``relax``, ``ntrunc``, ``spectral_reg``,
        ``layout``, ``lat_order``, ``precision``, ``return_info``, ``plan``,
        and (for xarray inputs) ``x_dim``, ``y_dim``, and ``keep_attrs``.

    Returns
    -------
    numpy.ndarray or xarray.DataArray or tuple
        Filled scalar field matching the input type, or ``(filled, info)`` with
        :class:`GridFillInfo` when ``return_info=True``.
    """
    if is_xarray_dataarray(data):
        reject_unsupported_kwargs(
            "gridfill",
            kwargs,
            _NUMPY_ONLY_KWARGS,
            context="xarray.DataArray inputs",
            hint=(
                "Use NumPy arrays for low-level layout, reduced-grid pl, "
                "or inplace options."
            ),
        )
        xr_gridfill = load_xarray_attr("skyborn.gridfill", "gridfill")
        return xr_gridfill(data, **kwargs)

    if any_xarray_dataarray(kwargs.get("mask")):
        raise TypeError(
            "Mixed xarray.DataArray and NumPy inputs are not supported in "
            "gridfill(): pass data as an xarray.DataArray or pass mask as a "
            "NumPy array."
        )
    reject_unsupported_kwargs(
        "gridfill",
        kwargs,
        _XARRAY_ONLY_KWARGS,
        context="NumPy array inputs",
        hint="Pass an xarray.DataArray to use x_dim, y_dim, or keep_attrs.",
    )
    return _spharm_gridfill(data, **kwargs)


def gridfill_vector(u: Any, v: Any, **kwargs: Any) -> Any:
    """Fill missing values in paired vector wind fields ``(u, v)`` on the sphere.

    Automatically dispatches ``xarray.DataArray`` inputs to
    :func:`skyborn.gridfill.xarray.gridfill_vector` (preserving coordinates,
    dimension order, and attributes) and routes NumPy array inputs to
    :func:`skybornspharm.gridfill_vector`.

    Parameters
    ----------
    u, v : numpy.ndarray or xarray.DataArray
        Paired zonal and meridional wind components containing missing values.
        Both inputs must have matching shapes and types.
    **kwargs : Any
        Solver and grid options forwarded to :func:`skybornspharm.gridfill_vector`
        or :func:`skyborn.gridfill.xarray.gridfill_vector`, including ``mask``,
        ``mask_u``, ``mask_v``, ``gridtype``, ``lat``, ``pl``, ``rsphere``,
        ``method``, ``init``, ``tol``, ``max_iter``, ``relax``, ``ntrunc``,
        ``spectral_reg``, ``vector_mode``, ``layout``, ``lat_order``,
        ``precision``, ``return_info``, ``plan``, and (for xarray inputs)
        ``x_dim``, ``y_dim``, and ``keep_attrs``.

    Returns
    -------
    tuple
        ``(u_filled, v_filled)`` matching the input type, or
        ``(u_filled, v_filled, info)`` with :class:`GridFillInfo` when
        ``return_info=True``.
    """
    if any_xarray_dataarray(u, v):
        validate_all_xarray_dataarrays("gridfill_vector", {"u": u, "v": v})
        reject_unsupported_kwargs(
            "gridfill_vector",
            kwargs,
            _NUMPY_ONLY_KWARGS,
            context="xarray.DataArray inputs",
            hint=(
                "Use NumPy arrays for low-level layout, reduced-grid pl, "
                "or inplace options."
            ),
        )
        xr_gridfill_vector = load_xarray_attr("skyborn.gridfill", "gridfill_vector")
        return xr_gridfill_vector(u, v, **kwargs)

    if any_xarray_dataarray(
        kwargs.get("mask"), kwargs.get("mask_u"), kwargs.get("mask_v")
    ):
        raise TypeError(
            "Mixed xarray.DataArray and NumPy inputs are not supported in "
            "gridfill_vector(): pass u and v as xarray.DataArray objects or pass "
            "masks as NumPy arrays."
        )
    reject_unsupported_kwargs(
        "gridfill_vector",
        kwargs,
        _XARRAY_ONLY_KWARGS,
        context="NumPy array inputs",
        hint="Pass xarray.DataArray inputs to use x_dim, y_dim, or keep_attrs.",
    )
    return _spharm_gridfill_vector(u, v, **kwargs)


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


class _SkybornGridfillModule(types.ModuleType):
    """Keep exported callables from being shadowed by same-named submodule imports."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _GUARDED_EXPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _SkybornGridfillModule
