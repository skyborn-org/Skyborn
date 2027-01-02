"""
Lanczos filter implementation for multi-dimensional data.

This module provides Lanczos filtering for 1D, 2D, and N-D arrays with
optional Fortran acceleration for high performance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import numpy as np

try:
    import xarray as xr

    HAS_XARRAY = True
except ImportError:
    HAS_XARRAY = False
    xr = None  # type: ignore[assignment]

# Import Fortran backend (required)
from skybornbackend.calc.filter import _lanczos_core

__all__ = [
    "lanczos_filter",
    "lanczos_lowpass",
    "lanczos_highpass",
    "lanczos_bandpass",
    "lanczos_weights",
]


def lanczos_weights(
    cutoff_freq: float,
    window: int,
    pass_type: Literal["low", "high"] = "low",  # nosec B107
) -> np.ndarray:
    """
    Compute Lanczos filter weights (coefficients).

    Parameters
    ----------
    cutoff_freq : float
        Cutoff frequency in normalized units (0 to 0.5).
        For example, for daily data with 30-day cutoff: cutoff_freq = 1/30
    window : int
        Number of filter weights (must be odd).
        Larger window gives sharper cutoff but more edge effects.
        Typical values: 61, 81, 121
    pass_type : {'low', 'high'}, default='low'
        Type of filter:
        - 'low': low-pass (smoothing, removes high frequencies)
        - 'high': high-pass (removes trends, keeps high frequencies)

    Returns
    -------
    weights : ndarray
        Filter coefficients of length `window`, normalized to sum to 1 (for low-pass)
        or sum to 0 (for high-pass)

    Examples
    --------
    >>> # 30-day low-pass filter with 61-point window
    >>> weights = lanczos_weights(cutoff_freq=1/30, window=61, pass_type='low')
    >>> len(weights)
    61
    >>> weights.sum()  # Low-pass sums to 1
    1.0

    Notes
    -----
    The Lanczos filter is a windowed sinc filter:
    - Ideal low-pass filter: sinc(2*pi*fc*t)
    - Windowed by Lanczos sigma factor: sinc(pi*t/T)
    where fc is cutoff frequency and T is half-window length

    References
    ----------
    Duchon, C. E. (1979). Lanczos Filtering in One and Two Dimensions.
        Journal of Applied Meteorology, 18(8), 1016-1022.
    """
    # Map pass_type to integer for Fortran
    pass_type_int = (
        1 if pass_type == "low" else 2 if pass_type == "high" else 0  # nosec B105
    )

    if pass_type_int == 0:
        raise ValueError(f"pass_type must be 'low' or 'high', got {pass_type}")

    # Call Fortran routine
    weights, ierr = _lanczos_core.compute_lanczos_weights(
        cutoff_freq, window, pass_type_int
    )

    if ierr != 0:
        # Error already raised by backend wrapper
        raise RuntimeError(
            f"skyborn-backend compute_lanczos_weights failed with error code {ierr}"
        )

    return cast(np.ndarray, weights)


def _validate_min_periods(min_periods: int | None, window: int) -> int:
    """Validate and resolve ``min_periods`` against the filter window size."""
    if min_periods is None:
        return 1
    if isinstance(min_periods, bool) or not isinstance(min_periods, (int, np.integer)):
        raise ValueError(
            f"min_periods must be an integer between 1 and {window}, got {min_periods!r}"
        )
    resolved = int(min_periods)
    if resolved < 1 or resolved > window:
        raise ValueError(
            f"min_periods must be between 1 and window ({window}), got {resolved}"
        )
    return resolved


def _apply_filter_1d_batch_skipna(
    data_2d: np.ndarray,
    weights_arr: np.ndarray,
    boundary: Literal["reflect", "periodic", "constant"],
    fill_value: float,
    min_periods: int,
) -> np.ndarray:
    """Apply NaN-aware 1D Lanczos convolution using Rust backend or NumPy fallback."""
    backend_fn = getattr(_lanczos_core, "apply_filter_1d_batch_skipna", None)
    if backend_fn is not None:
        return np.asarray(
            backend_fn(
                data_2d,
                weights_arr,
                boundary=boundary,
                fill_value=fill_value,
                min_periods=min_periods,
            ),
            dtype=np.float64,
        )

    nseries, n = data_2d.shape
    if n == 0:
        return np.empty((nseries, 0), dtype=np.float64)

    nwt = len(weights_arr)
    if nwt == 0:
        return np.full((nseries, n), np.nan, dtype=np.float64)

    mwt = (nwt - 1) // 2
    if boundary == "reflect":
        raw_idx = np.arange(-mwt, n + mwt, dtype=np.intp)
        idx = np.where(
            raw_idx < 0,
            np.minimum(-raw_idx, n - 1),
            np.where(raw_idx >= n, np.clip(2 * n - 2 - raw_idx, 0, n - 1), raw_idx),
        )
        padded = data_2d[:, idx]
    elif boundary == "periodic":
        idx = np.arange(-mwt, n + mwt, dtype=np.intp) % n
        padded = data_2d[:, idx]
    else:
        padded = np.pad(
            data_2d,
            ((0, 0), (mwt, mwt)),
            mode="constant",
            constant_values=fill_value,
        )

    valid = ~np.isnan(padded)
    clean = np.where(valid, padded, 0.0)
    acc = np.zeros((nseries, n), dtype=np.float64)
    wsum = np.zeros((nseries, n), dtype=np.float64)
    valid_count = np.zeros((nseries, n), dtype=np.intp)

    for wj, w in enumerate(weights_arr):
        sl_valid = valid[:, wj : wj + n]
        acc += clean[:, wj : wj + n] * w
        wsum += sl_valid * w
        valid_count += sl_valid

    keep = (valid_count >= min_periods) & (np.abs(wsum) > 1.0e-12)
    out = np.full((nseries, n), np.nan, dtype=np.float64)
    np.divide(acc, wsum, out=out, where=keep)
    return out


def _apply_1d_filter(
    data: np.ndarray,
    weights: np.ndarray,
    axis: int = -1,
    boundary: Literal["reflect", "periodic", "constant"] = "reflect",
    fill_value: float = np.nan,
    skipna: bool = False,
    min_periods: int | None = None,
) -> np.ndarray:
    """
    Apply 1D convolution with filter weights along specified axis.

    Parameters
    ----------
    data : ndarray
        Input data array
    weights : ndarray
        1D filter weights
    axis : int, default=-1
        Axis along which to apply filter
    boundary : {'reflect', 'periodic', 'constant'}, default='reflect'
        Boundary handling mode
    fill_value : float, default=np.nan
        Fill value for 'constant' boundary mode
    skipna : bool, default=False
        If True, exclude NaN samples in each window and renormalize valid weights.
    min_periods : int or None, default=None
        Minimum number of non-NaN observations required in a window when
        ``skipna=True`` (defaults to 1). Must satisfy ``1 <= min_periods <= len(weights)``.

    Returns
    -------
    filtered : ndarray
        Filtered data with same shape as input
    """
    valid_boundaries = ("reflect", "periodic", "constant")
    if boundary not in valid_boundaries:
        valid_str = ", ".join(repr(mode) for mode in valid_boundaries)
        raise ValueError(
            f"Unknown boundary mode {boundary!r}. Valid options are: {valid_str}."
        )

    data_arr = np.asarray(data, dtype=np.float64)
    weights_arr = np.ascontiguousarray(weights, dtype=np.float64)

    if skipna:
        resolved_min_periods = _validate_min_periods(min_periods, len(weights_arr))
        if data_arr.ndim == 1:
            data_2d = np.ascontiguousarray(data_arr, dtype=np.float64).reshape(1, -1)
            filtered_2d = _apply_filter_1d_batch_skipna(
                data_2d,
                weights_arr,
                boundary=boundary,
                fill_value=float(fill_value),
                min_periods=resolved_min_periods,
            )
            return filtered_2d.reshape(data_arr.shape)  # type: ignore[no-any-return, unused-ignore]

        norm_axis = axis if axis >= 0 else data_arr.ndim + axis
        moved = (
            data_arr
            if norm_axis == data_arr.ndim - 1
            else np.moveaxis(data_arr, norm_axis, -1)
        )
        original_shape = moved.shape
        data_2d = np.ascontiguousarray(
            moved.reshape(-1, original_shape[-1]), dtype=np.float64
        )
        filtered_2d = _apply_filter_1d_batch_skipna(
            data_2d,
            weights_arr,
            boundary=boundary,
            fill_value=float(fill_value),
            min_periods=resolved_min_periods,
        )
        filtered = filtered_2d.reshape(original_shape)
        if norm_axis != data_arr.ndim - 1:
            filtered = np.moveaxis(filtered, -1, norm_axis)
        return filtered  # type: ignore[no-any-return, unused-ignore]

    if min_periods is not None:
        _validate_min_periods(min_periods, len(weights_arr))

    if boundary == "constant":
        from scipy.ndimage import convolve1d

        norm_axis = axis if axis >= 0 else data_arr.ndim + axis
        return np.asarray(
            convolve1d(
                data_arr,
                weights_arr,
                axis=norm_axis,
                mode="constant",
                cval=float(fill_value),
            ),
            dtype=np.float64,
        )

    if data_arr.ndim == 1:
        data_1d = np.ascontiguousarray(data_arr, dtype=np.float64)
        if boundary == "reflect":
            return cast(
                np.ndarray, _lanczos_core.apply_filter_1d(data_1d, weights_arr)
            )
        return cast(
            np.ndarray, _lanczos_core.apply_filter_1d_periodic(data_1d, weights_arr)
        )

    norm_axis = axis if axis >= 0 else data_arr.ndim + axis
    moved = (
        data_arr
        if norm_axis == data_arr.ndim - 1
        else np.moveaxis(data_arr, norm_axis, -1)
    )
    original_shape = moved.shape
    data_2d = np.ascontiguousarray(
        moved.reshape(-1, original_shape[-1]), dtype=np.float64
    )

    filtered_2d = _lanczos_core.apply_filter_1d_batch(
        data_2d, weights_arr, boundary == "periodic"
    )
    filtered = filtered_2d.reshape(original_shape)
    if norm_axis != data_arr.ndim - 1:
        filtered = np.moveaxis(filtered, -1, norm_axis)

    return filtered  # type: ignore[no-any-return, unused-ignore]


def _apply_2d_filter(
    data: np.ndarray,
    weights_x: np.ndarray,
    weights_y: np.ndarray,
    axes: tuple[int, int] = (-2, -1),
    boundary: Literal["reflect", "periodic", "constant"] = "reflect",
    fill_value: float = np.nan,
    skipna: bool = False,
    min_periods: int | tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Apply 2D separable convolution.

    The 2D filter is applied as two successive 1D filters (separable filtering).

    Parameters
    ----------
    data : ndarray
        Input data array
    weights_x : ndarray
        1D filter weights for first dimension
    weights_y : ndarray
        1D filter weights for second dimension
    axes : tuple of two ints, default=(-2, -1)
        Axes along which to apply filter
    boundary : str
        Boundary handling mode
    fill_value : float
        Fill value for constant boundary
    skipna : bool, default=False
        If True, exclude NaN samples in each window and renormalize valid weights.
    min_periods : int, tuple of two ints, or None, default=None
        Minimum valid observations per window (or per axis when given as a 2-tuple).

    Returns
    -------
    filtered : ndarray
        Filtered data
    """
    mp_x: int | None
    mp_y: int | None
    if isinstance(min_periods, tuple):
        mp_x, mp_y = min_periods
    else:
        mp_x = min_periods
        mp_y = min_periods

    if not skipna and boundary == "reflect":
        if mp_x is not None:
            _validate_min_periods(mp_x, len(weights_x))
        if mp_y is not None:
            _validate_min_periods(mp_y, len(weights_y))
        data_arr = np.asarray(data, dtype=np.float64)
        if data_arr.ndim == 2:
            norm_axes = tuple(ax if ax >= 0 else 2 + ax for ax in axes)
            wx = np.ascontiguousarray(weights_x, dtype=np.float64)
            wy = np.ascontiguousarray(weights_y, dtype=np.float64)
            if norm_axes == (0, 1):
                return cast(np.ndarray, _lanczos_core.apply_filter_2d(data_arr, wx, wy))
            if norm_axes == (1, 0):
                return cast(np.ndarray, _lanczos_core.apply_filter_2d(data_arr, wy, wx))

    # Apply filter along first axis
    filtered = _apply_1d_filter(
        data,
        weights_x,
        axis=axes[0],
        boundary=boundary,
        fill_value=fill_value,
        skipna=skipna,
        min_periods=mp_x,
    )

    # Apply filter along second axis
    filtered = _apply_1d_filter(
        filtered,
        weights_y,
        axis=axes[1],
        boundary=boundary,
        fill_value=fill_value,
        skipna=skipna,
        min_periods=mp_y,
    )

    return filtered


def lanczos_filter(
    data,
    cutoff_freq: float | dict[str, float],
    window: int | dict[str, int] | None = None,
    dim: str | int | Sequence[str | int] = -1,
    pass_type: Literal["low", "high"] = "low",  # nosec B107
    boundary: Literal["reflect", "periodic", "constant"] = "reflect",
    fill_value: float = np.nan,
    skipna: bool = False,
    min_periods: int | dict[str, int] | None = None,
):
    """
    Apply Lanczos filter to data along specified dimension(s).

    Supports 1D, 2D, and multi-dimensional filtering with automatic handling
    of numpy arrays and xarray DataArrays.

    Parameters
    ----------
    data : array-like or xr.DataArray
        Input data to filter. Can be numpy array or xarray DataArray.
    cutoff_freq : float or dict
        Cutoff frequency in normalized units (0 to 0.5).
        - For 1D: single float (e.g., 1/30 for 30-timestep cutoff)
        - For 2D/nD: dict mapping dimension names to frequencies
          (e.g., {'time': 1/30, 'lat': 1/500})
    window : int, dict, or None
        Filter window length (number of weights, must be odd).
        - For 1D: single int
        - For 2D/nD: dict mapping dimension names to window sizes
        - If None: automatically set to 6/cutoff_freq + 1 (odd)
    dim : str, int, or sequence, default=-1
        Dimension(s) along which to filter.
        - For numpy: int or sequence of ints (axis indices)
        - For xarray: str or sequence of strs (dimension names)
    pass_type : {'low', 'high'}, default='low'
        Type of filter:
        - 'low': low-pass (smoothing)
        - 'high': high-pass (detrending)
    boundary : {'reflect', 'periodic', 'constant'}, default='reflect'
        Boundary handling:
        - 'reflect': mirror at edges (good for most cases)
        - 'periodic': wrap around (for global/cyclic data)
        - 'constant': pad with fill_value
    fill_value : float, default=np.nan
        Value for 'constant' boundary mode
    skipna : bool, default=False
        If True, ignore NaN values within each filter window and renormalize
        the remaining weights. For ``pass_type='high'``, computes
        ``data - lowpass_skipna(data)`` along each filtered axis, preserving
        NaN at positions where the input sample is NaN.
    min_periods : int, dict, or None, default=None
        Minimum number of non-NaN observations required in a window to produce
        a non-NaN output when ``skipna=True``. Defaults to 1 when ``skipna=True``.
        For xarray DataArrays, may be a dict mapping dimension names to
        per-dimension thresholds. Must satisfy ``1 <= min_periods <= window``.

    Returns
    -------
    filtered : same type as input
        Filtered data with same shape and type as input

    Examples
    --------
    >>> # 1D: Remove high-frequency noise from time series
    >>> import numpy as np
    >>> data = np.random.randn(1000)
    >>> smoothed = lanczos_filter(data, cutoff_freq=0.1, window=61)

    >>> # 2D: Spatial smoothing of a field
    >>> import xarray as xr
    >>> field = xr.DataArray(np.random.randn(180, 360), dims=["lat", "lon"])
    >>> smooth_field = lanczos_filter(
    ...     field,
    ...     cutoff_freq={'lat': 0.1, 'lon': 0.1},
    ...     dim=['lat', 'lon']
    ... )

    >>> # xarray: Filter along time dimension
    >>> import xarray as xr
    >>> ds = xr.tutorial.open_dataset('air_temperature')
    >>> filtered_temp = lanczos_filter(
    ...     ds['air'],
    ...     cutoff_freq=1/30,
    ...     dim='time'
    ... )

    Notes
    -----
    For 2D/multi-dimensional filtering, the filter is applied separably
    (successively along each dimension), which is computationally efficient
    and produces isotropic results for equal cutoff frequencies.

    The default window size is chosen as 6/cutoff_freq, which provides
    a good balance between sharp cutoff and minimal edge effects.

    References
    ----------
    Duchon, C. E. (1979). Lanczos Filtering in One and Two Dimensions.
        Journal of Applied Meteorology, 18(8), 1016-1022.
    """
    # Check if xarray
    is_xarray = HAS_XARRAY and isinstance(data, xr.DataArray)

    if is_xarray:
        return _lanczos_filter_xarray(
            data,
            cutoff_freq,
            window,
            cast(Any, dim),
            pass_type,
            boundary,
            fill_value,
            skipna=skipna,
            min_periods=min_periods,
        )
    else:
        return _lanczos_filter_numpy(
            data,
            cutoff_freq,
            window,
            cast(Any, dim),
            pass_type,
            boundary,
            fill_value,
            skipna=skipna,
            min_periods=min_periods,
        )


def _lanczos_filter_numpy(
    data: np.ndarray,
    cutoff_freq: float | dict,
    window: int | dict | None,
    dim: int | Sequence[int],
    pass_type: str,
    boundary: str,
    fill_value: float,
    skipna: bool = False,
    min_periods: int | dict | None = None,
) -> np.ndarray:
    """Lanczos filter for numpy arrays."""
    data = np.asarray(data, dtype=np.float64)

    # Handle single dimension case
    if isinstance(dim, int):
        dim_seq: Sequence[int] = [dim]
    elif not isinstance(dim, (list, tuple)):
        dim_seq = [cast(int, dim)]
    else:
        dim_seq = dim

    # Normalize negative axes
    ndim = data.ndim
    dim = [ax if ax >= 0 else ndim + ax for ax in dim_seq]

    # Handle cutoff_freq, window, and min_periods
    if isinstance(cutoff_freq, dict):
        raise ValueError(
            "For numpy arrays, cutoff_freq must be a single float when filtering "
            "multiple dimensions. Use xarray DataArray for dimension-specific frequencies."
        )

    if isinstance(window, dict):
        raise ValueError(
            "For numpy arrays, window must be a single int when filtering "
            "multiple dimensions. Use xarray DataArray for dimension-specific windows."
        )

    if isinstance(min_periods, dict):
        raise ValueError(
            "For numpy arrays, min_periods must be a single int when filtering "
            "multiple dimensions. Use xarray DataArray for dimension-specific min_periods."
        )

    # Auto-determine window if not provided
    if window is None:
        window = int(6.0 / cutoff_freq)
        if window % 2 == 0:
            window += 1

    resolved_min_periods: int | None = None
    if skipna or min_periods is not None:
        resolved_min_periods = _validate_min_periods(min_periods, window)

    # Compute weights (use low-pass weights when skipna=True and pass_type='high')
    is_highpass = pass_type == "high"  # nosec B105
    weight_kind = "low" if (skipna and is_highpass) else pass_type
    weights = lanczos_weights(cutoff_freq, window, weight_kind)  # type: ignore[arg-type]

    if len(dim) == 0:
        copied: np.ndarray = data.copy()
        return copied

    if not skipna and boundary == "reflect":
        if ndim == 2 and len(dim) == 2 and set(dim) == {0, 1}:
            w = np.ascontiguousarray(weights, dtype=np.float64)
            return cast(np.ndarray, _lanczos_core.apply_filter_2d(data, w, w))
        if ndim == 3 and len(dim) == 3 and set(dim) == {0, 1, 2}:
            w = np.ascontiguousarray(weights, dtype=np.float64)
            return cast(np.ndarray, _lanczos_core.apply_filter_3d(data, w, w, w))

    # Apply filter along each dimension
    filtered = data
    for axis in dim:
        if skipna and is_highpass:
            lowpassed = _apply_1d_filter(
                filtered,
                weights,
                axis,
                boundary,  # type: ignore[arg-type]
                fill_value,
                skipna=True,
                min_periods=resolved_min_periods,
            )
            filtered = filtered - lowpassed
        else:
            filtered = _apply_1d_filter(
                filtered,
                weights,
                axis,
                boundary,  # type: ignore[arg-type]
                fill_value,
                skipna=skipna,
                min_periods=resolved_min_periods,
            )

    return filtered


def _lanczos_filter_xarray(
    data: "xr.DataArray",
    cutoff_freq: float | dict,
    window: int | dict | None,
    dim: str | Sequence[str],
    pass_type: str,
    boundary: str,
    fill_value: float,
    skipna: bool = False,
    min_periods: int | dict | None = None,
) -> "xr.DataArray":
    """Lanczos filter for xarray DataArrays."""
    # Handle single dimension case
    if isinstance(dim, str):
        dim = [dim]

    # Convert cutoff_freq and window to dicts if needed
    if not isinstance(cutoff_freq, dict):
        cutoff_freq = {d: cutoff_freq for d in dim}

    if window is None:
        window = {}
        for d in dim:
            w = int(6.0 / cutoff_freq[d])
            if w % 2 == 0:
                w += 1
            window[d] = w
    elif not isinstance(window, dict):
        window = {d: window for d in dim}

    # Resolve min_periods per dimension
    min_periods_by_dim: dict[str, int | None] = {}
    if skipna or min_periods is not None:
        if isinstance(min_periods, dict):
            for d in dim:
                if d not in min_periods:
                    raise ValueError(f"Dimension '{d}' not found in min_periods")
                min_periods_by_dim[d] = _validate_min_periods(min_periods[d], window[d])
        else:
            for d in dim:
                min_periods_by_dim[d] = _validate_min_periods(min_periods, window[d])
    else:
        for d in dim:
            min_periods_by_dim[d] = None

    # Validate dimensions and compute weights once
    is_highpass = pass_type == "high"  # nosec B105
    weight_kind = "low" if (skipna and is_highpass) else pass_type
    weights_by_dim = {}
    for d in dim:
        if d not in cutoff_freq:
            raise ValueError(f"Dimension '{d}' not found in cutoff_freq")
        weights_by_dim[d] = np.ascontiguousarray(
            lanczos_weights(cutoff_freq[d], window[d], weight_kind),  # type: ignore[arg-type]
            dtype=np.float64,
        )

    from skyborn._dask import (
        ensure_contiguous_array,
        is_dask_backed,
        validate_single_chunk_core_dims,
    )

    if is_dask_backed(data):
        core_dims = list(dict.fromkeys(dim))
        for d in core_dims:
            if d not in data.dims:
                raise ValueError(
                    f"Dimension '{d}' not found in data dimensions: {list(data.dims)}"
                )
        validate_single_chunk_core_dims(data, core_dims, func_name="lanczos_filter")

        if not core_dims:
            filtered = data.copy(deep=False)
        else:
            def _lanczos_block(arr: np.ndarray) -> np.ndarray:
                values = ensure_contiguous_array(arr, dtype=np.float64)
                n_core = len(core_dims)
                if (
                    not skipna
                    and boundary == "reflect"
                    and len(dim) == n_core
                    and values.ndim == n_core
                ):
                    if n_core == 2:
                        return cast(
                            np.ndarray,
                            _lanczos_core.apply_filter_2d(
                                values,
                                weights_by_dim[core_dims[0]],
                                weights_by_dim[core_dims[1]],
                            ),
                        )
                    if n_core == 3:
                        return cast(
                            np.ndarray,
                            _lanczos_core.apply_filter_3d(
                                values,
                                weights_by_dim[core_dims[0]],
                                weights_by_dim[core_dims[1]],
                                weights_by_dim[core_dims[2]],
                            ),
                        )

                base_axis = values.ndim - n_core
                for d in dim:
                    axis = base_axis + core_dims.index(d)
                    if skipna and is_highpass:
                        lowpassed = _apply_1d_filter(
                            values,
                            weights_by_dim[d],
                            axis,
                            boundary,  # type: ignore[arg-type]
                            fill_value,
                            skipna=True,
                            min_periods=min_periods_by_dim[d],
                        )
                        values = values - lowpassed
                    else:
                        values = _apply_1d_filter(
                            values,
                            weights_by_dim[d],
                            axis,
                            boundary,  # type: ignore[arg-type]
                            fill_value,
                            skipna=skipna,
                            min_periods=min_periods_by_dim[d],
                        )
                return values

            filtered = xr.apply_ufunc(
                _lanczos_block,
                data,
                input_core_dims=[core_dims],
                output_core_dims=[core_dims],
                dask="parallelized",
                output_dtypes=[np.float64],
                keep_attrs=False,
            )
            if filtered.dims != data.dims:
                filtered = filtered.transpose(*data.dims)
            filtered.name = data.name

        filtered.attrs = data.attrs.copy()
        filtered.attrs["lanczos_filtered"] = True
        filtered.attrs["lanczos_cutoff_freq"] = cutoff_freq
        filtered.attrs["lanczos_window"] = window
        filtered.attrs["lanczos_pass_type"] = pass_type
        return filtered  # type: ignore[no-any-return, unused-ignore]

    # Apply filter along each dimension without eagerly deep-copying data.values
    filtered = data.copy(deep=False)
    if (
        not skipna
        and boundary == "reflect"
        and len(dim) == data.ndim
        and len(set(dim)) == data.ndim
    ):
        axis_weights: list[np.ndarray | None] = [None] * data.ndim
        for d in dim:
            axis_weights[data.dims.index(d)] = weights_by_dim[d]
        values_f64 = np.asarray(data.values, dtype=np.float64)
        if data.ndim == 2:
            w0, w1 = axis_weights[0], axis_weights[1]
            assert w0 is not None and w1 is not None
            filtered = filtered.copy(
                data=_lanczos_core.apply_filter_2d(values_f64, w0, w1)
            )
            dim = ()
        elif data.ndim == 3:
            w0, w1, w2 = axis_weights[0], axis_weights[1], axis_weights[2]
            assert w0 is not None and w1 is not None and w2 is not None
            filtered = filtered.copy(
                data=_lanczos_core.apply_filter_3d(values_f64, w0, w1, w2)
            )
            dim = ()

    if dim:
        values = np.asarray(data.values, dtype=np.float64) if skipna else data.values
        for d in dim:
            axis = data.dims.index(d)
            if skipna and is_highpass:
                lowpassed = _apply_1d_filter(
                    values,
                    weights_by_dim[d],
                    axis,
                    boundary,  # type: ignore[arg-type]
                    fill_value,
                    skipna=True,
                    min_periods=min_periods_by_dim[d],
                )
                values = values - lowpassed
            else:
                values = _apply_1d_filter(
                    values,
                    weights_by_dim[d],
                    axis,
                    boundary,  # type: ignore[arg-type]
                    fill_value,
                    skipna=skipna,
                    min_periods=min_periods_by_dim[d],
                )
        filtered = filtered.copy(data=values)

    # Preserve attributes
    filtered.attrs = data.attrs.copy()
    filtered.attrs["lanczos_filtered"] = True
    filtered.attrs["lanczos_cutoff_freq"] = cutoff_freq
    filtered.attrs["lanczos_window"] = window
    filtered.attrs["lanczos_pass_type"] = pass_type

    result: xr.DataArray = filtered
    return result


def lanczos_lowpass(
    data,
    cutoff_freq: float | dict,
    window: int | dict | None = None,
    dim: str | int | Sequence[str | int] = -1,
    **kwargs,
):
    """
    Apply Lanczos low-pass filter (smoothing, removes high frequencies).

    This is a convenience wrapper for lanczos_filter with pass_type='low'.

    Parameters
    ----------
    data : array-like or xr.DataArray
        Input data to filter
    cutoff_freq : float or dict
        Cutoff frequency (normalized, 0 to 0.5)
    window : int, dict, or None
        Filter window length (must be odd)
    dim : str, int, or sequence
        Dimension(s) along which to filter
    **kwargs
        Additional arguments passed to lanczos_filter

    Returns
    -------
    filtered : same type as input
        Low-pass filtered data

    Examples
    --------
    >>> # Smooth daily data with 30-day window
    >>> smoothed = lanczos_lowpass(daily_data, cutoff_freq=1/30)

    See Also
    --------
    lanczos_filter : General Lanczos filtering function
    lanczos_highpass : High-pass filtering
    """
    return lanczos_filter(
        data, cutoff_freq, window, dim, pass_type="low", **kwargs  # nosec B106
    )


def lanczos_highpass(
    data,
    cutoff_freq: float | dict,
    window: int | dict | None = None,
    dim: str | int | Sequence[str | int] = -1,
    **kwargs,
):
    """
    Apply Lanczos high-pass filter (removes trends, keeps high frequencies).

    This is a convenience wrapper for lanczos_filter with pass_type='high'.

    Parameters
    ----------
    data : array-like or xr.DataArray
        Input data to filter
    cutoff_freq : float or dict
        Cutoff frequency (normalized, 0 to 0.5)
    window : int, dict, or None
        Filter window length (must be odd)
    dim : str, int, or sequence
        Dimension(s) along which to filter
    **kwargs
        Additional arguments passed to lanczos_filter

    Returns
    -------
    filtered : same type as input
        High-pass filtered data

    Examples
    --------
    >>> # Remove seasonal cycle (periods > 365 days)
    >>> anomalies = lanczos_highpass(daily_data, cutoff_freq=1/365)

    See Also
    --------
    lanczos_filter : General Lanczos filtering function
    lanczos_lowpass : Low-pass filtering
    """
    return lanczos_filter(
        data, cutoff_freq, window, dim, pass_type="high", **kwargs  # nosec B106
    )


def lanczos_bandpass(
    data,
    freq_low: float,
    freq_high: float,
    window: int | None = None,
    dim: str | int | Sequence[str | int] = -1,
    **kwargs,
):
    """
    Apply Lanczos band-pass filter (keep only frequencies in range).

    Band-pass filtering is achieved by subtracting a low-pass filtered version
    from a high-pass filtered version.

    Parameters
    ----------
    data : array-like or xr.DataArray
        Input data to filter
    freq_low : float
        Lower cutoff frequency (normalized, 0 to 0.5)
    freq_high : float
        Upper cutoff frequency (normalized, 0 to 0.5)
        Must be > freq_low
    window : int or None
        Filter window length (must be odd)
        If None, determined from freq_low
    dim : str, int, or sequence
        Dimension(s) along which to filter
    **kwargs
        Additional arguments passed to lanczos_filter

    Returns
    -------
    filtered : same type as input
        Band-pass filtered data

    Examples
    --------
    >>> # Extract intraseasonal variability (30-90 days)
    >>> iso = lanczos_bandpass(daily_data, freq_low=1/90, freq_high=1/30)

    >>> # Extract ENSO signal (2-7 years from daily data)
    >>> enso = lanczos_bandpass(sst_daily, freq_low=1/(7*365), freq_high=1/(2*365))

    See Also
    --------
    lanczos_filter : General Lanczos filtering function
    lanczos_lowpass : Low-pass filtering
    lanczos_highpass : High-pass filtering
    """
    if freq_low >= freq_high:
        raise ValueError(f"freq_low ({freq_low}) must be < freq_high ({freq_high})")

    # Auto-determine window from lower frequency (needs longer window)
    if window is None:
        window = int(6.0 / freq_low)
        if window % 2 == 0:
            window += 1

    # Apply two filters: high-pass at freq_low, low-pass at freq_high
    # Band-pass = high-pass(freq_low) - high-pass(freq_high)
    # Or equivalently: low-pass(freq_high) - low-pass(freq_low)

    highpassed = lanczos_highpass(data, freq_low, window, dim, **kwargs)
    lowpassed_hp = lanczos_lowpass(highpassed, freq_high, window, dim, **kwargs)

    return lowpassed_hp
