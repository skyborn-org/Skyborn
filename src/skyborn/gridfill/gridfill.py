"""
Grid filling procedures for missing value interpolation.

This module provides functions to fill missing values in gridded data using
iterative relaxation methods to solve Poisson's equation. It is particularly
useful for meteorological and oceanographic data where spatial interpolation
of missing values is needed while preserving physical constraints.

This module is based on the gridfill package by Andrew Dawson:
https://github.com/ajdawson/gridfill

Key Features:
    - Poisson equation solver for gap filling
    - Support for cyclic and non-cyclic boundaries
    - Configurable initialization (zeros or zonal mean)
    - Multi-dimensional array support
    - Integration with xarray DataArrays

Mathematical Background:
    The algorithm solves the 2D Poisson equation:
    ∇²φ = 0
    where φ represents the field to be filled. The iterative relaxation
    scheme converges to a solution that smoothly interpolates missing values
    while preserving the boundary conditions from observed data.

Examples:
    >>> import numpy as np
    >>> import numpy.ma as ma
    >>> from skyborn.gridfill import fill
    >>>
    >>> # Create test data with missing values
    >>> data = np.random.rand(50, 100)
    >>> mask = np.zeros_like(data, dtype=bool)
    >>> mask[20:30, 40:60] = True  # Create a gap
    >>> masked_data = ma.array(data, mask=mask)
    >>>
    >>> # Fill the missing values
    >>> filled_data, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-4)
    >>> print(f"Convergence: {converged}")

Note:
    Core planar Poisson relaxation routines delegate to the compiled Pure-Rust
    ``skybornbackend.gridfill._gridfill`` backend for optimal performance.
    For spherical, vector, or reusable plan-based gap filling, use
    :func:`skyborn.gridfill.gridfill`, :func:`skyborn.gridfill.gridfill_vector`,
    or :class:`skyborn.gridfill.GridFillPlan`.
"""

from typing import Any, cast

import numpy as np
import numpy.ma as ma
from skybornbackend.gridfill._gridfill import (
    poisson_fill_corder as _poisson_fill_corder,
)
from skybornbackend.gridfill._gridfill import poisson_fill_grids as _poisson_fill_grids

from skyborn._xarray_dispatch import is_xarray_dataarray

_UNSET: Any = object()

_DEFAULT_POISSON_FILL_GRIDS = _poisson_fill_grids

__all__ = ["fill"]


def _normalize_spatial_dims(ndim: int, xdim: int, ydim: int) -> tuple[int, int]:
    """Normalize negative spatial dimension indices into ``[0, ndim)``."""
    norm_xdim = xdim + ndim if xdim < 0 else xdim
    norm_ydim = ydim + ndim if ydim < 0 else ydim
    if (
        norm_xdim < 0
        or norm_xdim >= ndim
        or norm_ydim < 0
        or norm_ydim >= ndim
        or norm_xdim == norm_ydim
    ):
        raise ValueError(
            "xdim and ydim must be the numbers of "
            "the array dimensions corresponding to the "
            "x-coordinate and y-coordinate respectively"
        )
    return norm_xdim, norm_ydim


def _order_dims(grid: np.ndarray, xpos: int, ypos: int) -> tuple[np.ndarray, list]:
    """
    Reorder array dimensions to put spatial dimensions first.

    This internal function reorganizes the input array so that the y-dimension
    comes first, followed by the x-dimension, then all other dimensions. This
    standardized ordering is required by the backend computational routines.

    Parameters
    ----------
    grid : np.ndarray
        Input array to reorder
    xpos : int
        Position of x-coordinate dimension in original array
    ypos : int
        Position of y-coordinate dimension in original array

    Returns
    -------
    grid : np.ndarray
        Reordered array with shape (ny, nx, ...)
    outorder : list
        List tracking the dimension reordering for later restoration

    Raises
    ------
    ValueError
        If xpos or ypos are invalid dimension indices

    Examples
    --------
    >>> data = np.random.rand(10, 20, 30)  # (time, lat, lon)
    >>> reordered, order = _order_dims(data, xpos=2, ypos=1)
    >>> print(reordered.shape)  # (20, 30, 10) -> (lat, lon, time)
    """
    xpos, ypos = _normalize_spatial_dims(grid.ndim, xpos, ypos)
    outorder = list(range(grid.ndim))
    outorder.remove(xpos)
    outorder.remove(ypos)
    outorder = [ypos, xpos] + outorder
    grid = np.moveaxis(grid, xpos, 0)
    if ypos < xpos:
        ypos += 1
    grid = np.moveaxis(grid, ypos, 0)
    return grid, outorder


def _prep_data(grid: np.ndarray, xdim: int, ydim: int) -> tuple[np.ndarray, dict]:
    """
    Prepare input data for the backend filling algorithm.

    This function performs several preprocessing steps:
    1. Reorders dimensions to put spatial coordinates first
    2. Reshapes to 3D format (ny, nx, nother) for efficient processing
    3. Converts to float64 for numerical precision
    4. Stores metadata needed for result reconstruction

    Parameters
    ----------
    grid : np.ndarray
        Input array to prepare
    xdim : int
        X-coordinate dimension index
    ydim : int
        Y-coordinate dimension index

    Returns
    -------
    grid : np.ndarray
        Preprocessed array with shape (ny, nx, nother) as float64
    info : dict
        Metadata dictionary containing:
        - 'intshape': intermediate shape after reordering
        - 'intorder': dimension reordering information
        - 'origndim': original number of dimensions

    Notes
    -----
    The reshaping flattens all non-spatial dimensions into a single dimension
    to enable efficient batch processing of multiple 2D grids.
    """
    origndim = grid.ndim
    grid, intorder = _order_dims(grid, xdim, ydim)
    intshape = grid.shape
    grid = grid.reshape(grid.shape[:2] + (int(np.prod(grid.shape[2:])),))
    info = dict(intshape=intshape, intorder=intorder, origndim=origndim)
    grid = grid.astype(np.float64)
    return grid, info


def _recover_data(grid: np.ndarray, info: dict) -> np.ndarray:
    """
    Restore original array structure after processing.

    This function reverses the preprocessing steps applied by `_prep_data`:
    1. Reshapes from 3D back to original dimensional structure
    2. Reorders dimensions back to original layout

    Parameters
    ----------
    grid : np.ndarray
        Processed array with shape (ny, nx, nother)
    info : dict
        Metadata dictionary from `_prep_data` containing restoration info

    Returns
    -------
    np.ndarray
        Array restored to original dimensional structure and ordering

    Notes
    -----
    This function must be called with the same info dictionary that was
    generated by the corresponding `_prep_data` call to ensure correct
    reconstruction.
    """
    grid = grid.reshape(info["intshape"])
    rolldims = np.array(
        [info["intorder"].index(dim) for dim in range(info["origndim"] - 1, -1, -1)]
    )
    for i in range(rolldims.size):
        grid = np.moveaxis(grid, rolldims[i], 0)
        rolldims = np.where(rolldims < rolldims[i], rolldims + 1, rolldims)
    return np.asarray(grid)


def _print_convergence_verbose(
    converged: np.ndarray, niter: np.ndarray, resmax: np.ndarray
) -> None:
    """Print per-slice convergence diagnostics."""
    for i, c in enumerate(converged):
        converged_string = "converged" if c else "did not converge"
        print(
            "[{:d}] relaxation {:s} ({:d} iterations "
            "with maximum residual {:.3e})".format(
                i, converged_string, int(niter[i]), resmax[i]
            )
        )


def _fill_with_mask_corder(
    raw_data: np.ndarray,
    mask: np.ndarray,
    xdim: int,
    ydim: int,
    eps: float,
    relax: float = 0.6,
    itermax: int = 100,
    initzonal: bool = False,
    initzonal_linear: bool = False,
    cyclic: bool = False,
    initial_value: float = 0.0,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy-layout C-order Poisson fill via ``poisson_fill_corder``."""
    data_arr = np.asarray(raw_data)
    ndim = data_arr.ndim
    xdim, ydim = _normalize_spatial_dims(ndim, xdim, ydim)

    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.shape != data_arr.shape:
        mask_bool = np.broadcast_to(mask_bool, data_arr.shape)

    init_mode = (
        "zonal_mean"
        if initzonal
        else ("zonal_linear" if initzonal_linear else "constant")
    )

    if xdim == ndim - 1 and ydim == ndim - 2:
        work = np.array(data_arr, dtype=np.float64, order="C", copy=True)
        work[mask_bool] = initial_value
        masks_c = np.ascontiguousarray(mask_bool, dtype=np.int32)
        niter, resmax = _poisson_fill_corder(
            work,
            masks=masks_c,
            relaxc=relax,
            tolerance=eps,
            itermax=itermax,
            cyclic=bool(cyclic),
            init_mode=init_mode,
            initial_value=initial_value,
        )
        filled = work
    else:
        other_axes = [i for i in range(ndim) if i not in (ydim, xdim)]
        perm = other_axes + [ydim, xdim]
        work = np.array(
            np.transpose(data_arr, perm), dtype=np.float64, order="C", copy=True
        )
        mask_t = np.transpose(mask_bool, perm)
        work[mask_t] = initial_value
        masks_c = np.ascontiguousarray(mask_t, dtype=np.int32)
        niter, resmax = _poisson_fill_corder(
            work,
            masks=masks_c,
            relaxc=relax,
            tolerance=eps,
            itermax=itermax,
            cyclic=bool(cyclic),
            init_mode=init_mode,
            initial_value=initial_value,
        )
        inv_perm = [0] * ndim
        for dst, src in enumerate(perm):
            inv_perm[src] = dst
        filled = np.transpose(work, inv_perm)

    converged = np.logical_not(resmax > eps)
    if verbose:
        _print_convergence_verbose(converged, niter, resmax)
    return filled, converged


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _resolve_xarray_fill_args(
    data: Any,
    xdim: Any,
    ydim: Any,
    eps: Any,
    x_dim: str | None,
    y_dim: str | None,
) -> tuple[float, str | None, str | None]:
    """Validate and resolve positional/keyword arguments for xarray ``fill`` calls."""
    resolved_x_dim = x_dim
    resolved_y_dim = y_dim

    if xdim is None and ydim is None:
        if eps is None:
            raise TypeError(
                "fill() missing required argument: 'eps' (pass fill(data, eps=...) "
                "or fill(data, eps))"
            )
        if not _is_real_number(eps):
            raise TypeError(
                f"eps must be a numeric tolerance, got {type(eps).__name__}"
            )
        return float(eps), resolved_x_dim, resolved_y_dim

    # NumPy-style integer axis call: fill(da, xdim=1, ydim=0, eps=1e-4)
    if _is_integer(xdim) and _is_integer(ydim) and eps is not None:
        if not _is_real_number(eps):
            raise TypeError(
                f"eps must be a numeric tolerance, got {type(eps).__name__}"
            )
        if resolved_x_dim is not None:
            raise TypeError("fill() got multiple values for argument 'x_dim'")
        if resolved_y_dim is not None:
            raise TypeError("fill() got multiple values for argument 'y_dim'")
        try:
            resolved_x_dim = str(data.dims[int(xdim)])
            resolved_y_dim = str(data.dims[int(ydim)])
        except IndexError as exc:
            raise ValueError(
                f"xdim={xdim} or ydim={ydim} is out of bounds for DataArray with "
                f"dims {data.dims}"
            ) from exc
        return float(eps), resolved_x_dim, resolved_y_dim

    # Xarray positional style: fill(da, eps[, x_dim[, y_dim]])
    if _is_real_number(xdim):
        if ydim is None and eps is not None:
            raise TypeError("fill() got multiple values for argument 'eps'")
        if ydim is not None and not isinstance(ydim, str):
            raise TypeError(
                "For xarray.DataArray inputs, positional x_dim must be a dimension "
                f"name (str), got {type(ydim).__name__}"
            )
        if eps is not None and not isinstance(eps, str):
            raise TypeError(
                "For xarray.DataArray inputs, positional y_dim must be a dimension "
                f"name (str), got {type(eps).__name__}"
            )
        if ydim is not None:
            if resolved_x_dim is not None:
                raise TypeError("fill() got multiple values for argument 'x_dim'")
            resolved_x_dim = ydim
        if eps is not None:
            if resolved_y_dim is not None:
                raise TypeError("fill() got multiple values for argument 'y_dim'")
            resolved_y_dim = eps
        return float(xdim), resolved_x_dim, resolved_y_dim

    raise TypeError(
        "Invalid arguments for xarray.DataArray fill(); expected "
        "fill(data, eps, x_dim=None, y_dim=None, ...) or fill(data, eps=...)."
    )


def fill(
    grids: ma.MaskedArray | Any,
    xdim: int | float | None = None,
    ydim: int | str | None = None,
    eps: float | str | None = None,
    relax: float = 0.6,
    itermax: int = 100,
    initzonal: bool = False,
    initzonal_linear: bool = False,
    cyclic: bool | None = None,
    initial_value: float = 0.0,
    verbose: bool = False,
    *,
    x_dim: str | None = None,
    y_dim: str | None = None,
    keep_attrs: Any = _UNSET,
) -> Any:
    """
    Fill missing values in grids using Poisson equation solver.

    This function fills missing values in masked arrays by solving Poisson's
    equation (∇²φ = 0) using an iterative relaxation scheme. The method provides
    smooth interpolation of gaps while preserving boundary conditions from
    observed data.

    Parameters
    ----------
    grids : numpy.ma.MaskedArray
        Masked array containing data with missing values to fill. Missing
        values are indicated by the mask.
    xdim : int
        Index of the dimension representing the x-coordinate (longitude).
        Negative indices are supported following NumPy axis conventions.
    ydim : int
        Index of the dimension representing the y-coordinate (latitude).
        Negative indices are supported following NumPy axis conventions.
    eps : float
        Convergence tolerance. Iteration stops when the maximum residual
        falls below this threshold.
    relax : float, optional
        Relaxation parameter for the iterative scheme. Must be in range
        (0, 1). Values between 0.45-0.6 typically work well. Default: 0.6
    itermax : int, optional
        Maximum number of iterations. Default: 100
    initzonal : bool, optional
        Initialization method for missing values:
        - False: Initialize with zeros
        - True: Initialize with zonal (x-direction) mean
        Default: False
    initzonal_linear : bool, optional
        Use linear interpolation for zonal initialization:
        - False: Use constant zonal mean (if initzonal=True)
        - True: Use linear interpolation between valid points in each latitude band
        This provides better initial conditions by connecting valid data points
        with linear interpolation rather than using a constant mean value.
        Can be used with both cyclic and non-cyclic data. Default: False
    cyclic : bool, optional
        Whether the x-coordinate is cyclic (e.g., longitude wrapping around).
        When True, the algorithm treats the rightmost and leftmost columns as
        adjacent for interpolation purposes. Default: False
    initial_value : float, optional
        Custom initial value for missing data points when using zero initialization
        (i.e., when both initzonal=False and initzonal_linear=False). This allows
        setting a more appropriate background value for specific applications.
        Default: 0.0
    verbose : bool, optional
        Print convergence information for each grid. Default: False
    x_dim : str, optional
        Longitude dimension name when ``grids`` is an ``xarray.DataArray``.
        Auto-detected from coordinate metadata if omitted.
    y_dim : str, optional
        Latitude dimension name when ``grids`` is an ``xarray.DataArray``.
        Auto-detected from coordinate metadata if omitted.
    keep_attrs : bool, optional
        Whether to preserve input ``xarray.DataArray`` attributes on the
        returned DataArray (defaults to ``True`` for xarray inputs).

    Returns
    -------
    filled_grids : numpy.ndarray
        Array with missing values filled, same shape as input
    converged : numpy.ndarray
        Boolean array indicating convergence status for each 2D grid slice

    Raises
    ------
    TypeError
        If input is not a masked array
    ValueError
        If xdim or ydim are invalid dimension indices

    Notes
    -----
    The algorithm solves:
    ∇²φ = (∂²φ/∂x²) + (∂²φ/∂y²) = 0

    using a finite difference relaxation scheme:
    φ[i,j]^(k+1) = φ[i,j]^k + relax * (residual[i,j] / 4)

    where the residual is computed using a 5-point stencil.


    Examples
    --------
    Fill a simple 2D grid:

    >>> import numpy as np
    >>> import numpy.ma as ma
    >>> from skyborn.gridfill import fill
    >>>
    >>> # Create test data with gaps
    >>> data = np.random.rand(50, 100)
    >>> mask = np.zeros_like(data, dtype=bool)
    >>> mask[20:30, 40:60] = True
    >>> masked_data = ma.array(data, mask=mask)
    >>>
    >>> # Fill missing values
    >>> filled, converged = fill(masked_data, xdim=1, ydim=0, eps=1e-4)
    >>> print(f"Converged: {converged[0]}")

    Fill multiple time steps:

    >>> # 3D data: (time, lat, lon)
    >>> data_3d = np.random.rand(12, 50, 100)
    >>> mask_3d = np.zeros_like(data_3d, dtype=bool)
    >>> mask_3d[:, 20:30, 40:60] = True
    >>> masked_3d = ma.array(data_3d, mask=mask_3d)
    >>>
    >>> filled_3d, converged_3d = fill(masked_3d, xdim=2, ydim=1, eps=1e-4)
    >>> print(f"Convergence rate: {converged_3d.mean():.1%}")

    See Also
    --------
    skyborn.gridfill.gridfill : Modern spherical scalar gap filling
    skyborn.gridfill.gridfill_vector : Spherical vector wind gap filling
    skyborn.gridfill.GridFillPlan : Reusable fixed-mask spherical gap-filling plan
    skyborn.gridfill.xarray.fill : Fill xarray DataArrays with automatic coordinate detection
    """
    if is_xarray_dataarray(grids):
        resolved_eps, resolved_x_dim, resolved_y_dim = _resolve_xarray_fill_args(
            grids, xdim, ydim, eps, x_dim, y_dim
        )
        resolved_keep_attrs = True if keep_attrs is _UNSET else bool(keep_attrs)
        from .xarray import fill as _fill_xarray

        return _fill_xarray(
            grids,
            eps=resolved_eps,
            x_dim=resolved_x_dim,
            y_dim=resolved_y_dim,
            relax=relax,
            itermax=itermax,
            initzonal=initzonal,
            initzonal_linear=initzonal_linear,
            cyclic=cyclic,
            initial_value=initial_value,
            verbose=verbose,
            keep_attrs=resolved_keep_attrs,
        )

    if x_dim is not None or y_dim is not None:
        raise TypeError(
            "x_dim and y_dim are only supported for xarray.DataArray inputs; "
            "pass integer xdim and ydim for NumPy masked arrays."
        )
    if keep_attrs is not _UNSET:
        raise TypeError("keep_attrs is only supported for xarray.DataArray inputs.")

    if not hasattr(grids, "mask") or not hasattr(grids, "filled"):
        raise TypeError("grids must be a masked array")

    if xdim is None or ydim is None or eps is None:
        raise TypeError(
            "fill() missing required arguments for NumPy masked array: "
            "'xdim', 'ydim', and 'eps'"
        )
    if not _is_integer(xdim) or not _is_integer(ydim) or not _is_real_number(eps):
        raise TypeError(
            "For NumPy masked arrays, xdim and ydim must be integers and eps must be numeric."
        )

    xdim_int = int(xdim)
    ydim_int = int(ydim)
    eps_float = float(eps)
    cyclic_bool = False if cyclic is None else bool(cyclic)

    if _poisson_fill_grids is _DEFAULT_POISSON_FILL_GRIDS:
        return _fill_with_mask_corder(
            grids.data,
            np.ma.getmaskarray(grids),
            xdim_int,
            ydim_int,
            eps_float,
            relax=relax,
            itermax=itermax,
            initzonal=initzonal,
            initzonal_linear=initzonal_linear,
            cyclic=cyclic_bool,
            initial_value=initial_value,
            verbose=verbose,
        )

    # Fallback path preserved for callers/tests monkeypatching `_poisson_fill_grids`.
    prepared, info = _prep_data(grids, xdim_int, ydim_int)

    fill_value = 1.0e20
    try:
        prepared_ma = cast(Any, prepared)
        masks = prepared_ma.mask.astype(np.int32)
        filled_grids = prepared_ma.filled(fill_value=fill_value)
    except AttributeError:
        raise TypeError("grids must be a masked array")

    niter, resmax = _poisson_fill_grids(
        filled_grids,
        masks,
        relax,
        eps_float,
        itermax,
        1 if cyclic_bool else 0,
        1 if initzonal else 0,
        1 if initzonal_linear else 0,
        initial_value,
    )
    recovered = _recover_data(filled_grids, info)
    converged = np.logical_not(resmax > eps_float)

    if verbose:
        _print_convergence_verbose(converged, niter, resmax)
    return recovered, converged
