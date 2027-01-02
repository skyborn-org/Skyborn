"""Shared lazy Dask detection, chunk validation, and dispatch helpers.

This internal module avoids importing ``dask`` at import time so that eager
NumPy and unchunked xarray code paths incur zero Dask overhead and Skyborn
remains usable when the optional ``dask`` extra is not installed.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import xarray as xr

from skyborn._optional import import_optional_dependency

__all__ = [
    "any_dask_backed",
    "apply_dask_ufunc",
    "ensure_single_chunk_axes",
    "ensure_single_chunk_core_dims",
    "is_dask_backed",
    "require_dask_array",
]


def is_dask_backed(obj: Any) -> bool:
    """Return ``True`` if *obj* is a Dask array or Dask-backed xarray object."""
    if isinstance(obj, xr.DataArray):
        return getattr(obj.data, "chunks", None) is not None
    if isinstance(obj, xr.Dataset):
        return any(
            getattr(var.data, "chunks", None) is not None
            for var in obj.data_vars.values()
        )
    return getattr(obj, "chunks", None) is not None


def any_dask_backed(*objs: Any) -> bool:
    """Return ``True`` if any non-``None`` object in *objs* is Dask-backed."""
    return any(obj is not None and is_dask_backed(obj) for obj in objs)


def require_dask_array(feature: str) -> Any:
    """Lazily import and return ``dask.array`` via Skyborn's optional helper."""
    return import_optional_dependency(
        "dask.array",
        extra="dask",
        feature=feature,
    )


def ensure_single_chunk_core_dims(
    array: xr.DataArray,
    core_dims: Sequence[str],
    *,
    function_name: str,
    stacklevel: int = 3,
) -> xr.DataArray:
    """Ensure every core dimension on a Dask-backed DataArray has a single chunk.

    If any dimension in *core_dims* is present on *array* and split across
    multiple chunks, emit a :class:`UserWarning` and lazily rechunk those
    dimensions to a single chunk (``-1``).
    """
    chunks = getattr(array.data, "chunks", None)
    if chunks is None:
        return array

    split_dims: list[str] = []
    for dim in core_dims:
        if dim in array.dims:
            axis = array.dims.index(dim)
            if axis < len(chunks) and len(chunks[axis]) > 1:
                split_dims.append(dim)

    if not split_dims:
        return array

    dims_label = ", ".join(repr(dim) for dim in split_dims)
    warnings.warn(
        f"{function_name}: input array is chunked along core dimension(s) "
        f"{dims_label}; rechunking along {dims_label} to a single chunk for "
        "lazy execution.",
        UserWarning,
        stacklevel=stacklevel,
    )
    rechunked: xr.DataArray = array.chunk({dim: -1 for dim in split_dims})
    return rechunked


def ensure_single_chunk_axes(
    dask_array: Any,
    axes: Sequence[int],
    *,
    dim_names: Sequence[str] | None = None,
    function_name: str,
    stacklevel: int = 3,
) -> Any:
    """Ensure every core axis on a Dask array has a single chunk.

    If any axis in *axes* is split across multiple chunks, emit a
    :class:`UserWarning` and lazily rechunk those axes to ``-1``.
    """
    chunks = getattr(dask_array, "chunks", None)
    if chunks is None:
        return dask_array

    ndim = len(chunks)
    split_axes: list[int] = []
    split_labels: list[str] = []
    for idx, axis in enumerate(axes):
        norm_axis = axis % ndim
        if len(chunks[norm_axis]) > 1:
            split_axes.append(norm_axis)
            if dim_names is not None and idx < len(dim_names):
                split_labels.append(repr(dim_names[idx]))
            else:
                split_labels.append(f"axis {norm_axis}")

    if not split_axes:
        return dask_array

    dims_label = ", ".join(split_labels)
    warnings.warn(
        f"{function_name}: input array is chunked along core dimension(s) "
        f"{dims_label}; rechunking along {dims_label} to a single chunk for "
        "lazy execution.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return dask_array.rechunk({axis: -1 for axis in split_axes})


def apply_dask_ufunc(
    func: Callable[..., Any],
    *args: Any,
    input_core_dims: Sequence[Sequence[str]],
    output_core_dims: Sequence[Sequence[str]],
    output_dtypes: Sequence[Any],
    function_name: str,
    exclude_dims: Iterable[str] = (),
    output_sizes: Mapping[str, int] | None = None,
    kwargs: Mapping[str, Any] | None = None,
    keep_attrs: bool | str = False,
    stacklevel: int = 4,
) -> Any:
    """Dispatch a NumPy block kernel lazily through ``xr.apply_ufunc``.

    Validates that ``dask.array`` is installed, warns and rechunks any
    Dask-backed ``xr.DataArray`` input that is split along its core
    dimensions, and executes *func* lazily with ``dask="parallelized"``.
    """
    require_dask_array(f"dask-chunked {function_name}")

    prepared_args: list[Any] = []
    for arg, core_dims in zip(args, input_core_dims):
        if isinstance(arg, xr.DataArray) and core_dims:
            arg = ensure_single_chunk_core_dims(
                arg,
                core_dims,
                function_name=function_name,
                stacklevel=stacklevel,
            )
        prepared_args.append(arg)

    dask_gufunc_kwargs: dict[str, Any] = {}
    if output_sizes:
        dask_gufunc_kwargs["output_sizes"] = dict(output_sizes)

    return xr.apply_ufunc(
        func,
        *prepared_args,
        input_core_dims=input_core_dims,
        output_core_dims=output_core_dims,
        exclude_dims=set(exclude_dims),
        dask="parallelized",
        output_dtypes=list(output_dtypes),
        dask_gufunc_kwargs=dask_gufunc_kwargs or None,
        kwargs=dict(kwargs) if kwargs else None,
        keep_attrs=keep_attrs,
    )
