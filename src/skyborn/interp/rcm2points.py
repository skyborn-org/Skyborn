from typing import Any, cast

import numpy as np
import xarray as xr
from skybornbackend.interp.fortran import rcm2points as _rcm2points_backend
from skybornbackend.interp.fortran.rcm2points import drcm2points

from skyborn._param_compat import resolve_deprecated_kwargs

from .errors import ChunkError, CoordinateError, DimensionError
from .missing_values import (  # noqa: F401 - kept for test monkeypatching compatibility
    complex_dtypes,
    float_dtypes,
    fort2py_msg,
    msg_dtype,
    py2fort_msg,
)

_DEFAULT_DRCM2POINTS = drcm2points
_drcm2points_corder = getattr(_rcm2points_backend, "drcm2points_corder", None)

supported_types = xr.DataArray | np.ndarray


def _default_missing_value_for_dtype(ndtype):
    if ndtype in float_dtypes:
        return np.nan
    if ndtype in complex_dtypes:
        return np.nan + np.nan * 1j
    return msg_dtype[ndtype]


# Fortran Wrapper _<funcname>()
# This wrapper is executed within dask processes (if any), and could/should
# do anything that can benefit from parallel execution.


def _rcm2points(lat2d, lon2d, fi, lat1d, lon1d, msg_py, opt):
    ndtype = fi.dtype.type
    msg_fort: Any = msg_dtype[ndtype]
    if msg_py is None:
        msg_py = _default_missing_value_for_dtype(ndtype)

    msg_is_nan = (ndtype in float_dtypes or ndtype in complex_dtypes) and bool(
        np.isnan(msg_py)
    )

    if _drcm2points_corder is not None and drcm2points is _DEFAULT_DRCM2POINTS:
        xmsg_call = np.nan if msg_is_nan else msg_py
        return np.asarray(
            _drcm2points_corder(lat2d, lon2d, fi, lat1d, lon1d, xmsg=xmsg_call, opt=opt)
        )

    orig_ndim = fi.ndim
    orig_lead_shape = fi.shape[:-2]
    if orig_ndim != 3:
        fi_3d = fi.reshape((-1, fi.shape[-2], fi.shape[-1]))
    else:
        fi_3d = fi

    # Sanitize NaNs on original C-order layout before transposing so that:
    # (1) np.isnan scans sequentially, (2) np.where preserves F-order after
    # transpose for zero-copy Rust borrow, and (3) caller's array is never mutated.
    if msg_is_nan:
        nan_mask = np.isnan(fi_3d)
        fi_work = np.where(nan_mask, msg_fort, fi_3d) if nan_mask.any() else fi_3d
        xmsg_call = msg_fort
    else:
        # Finite sentinels (and default integer sentinels) work natively in Rust
        # without mutating `fi` or post-scanning `fo`.
        fi_work = fi_3d
        xmsg_call = msg_py

    fi_t = np.transpose(fi_work, axes=(2, 1, 0))
    lat2d_t = np.transpose(lat2d, axes=(1, 0))
    lon2d_t = np.transpose(lon2d, axes=(1, 0))

    fo = drcm2points(lat2d_t, lon2d_t, fi_t, lat1d, lon1d, xmsg=xmsg_call, opt=opt)
    fo = np.asarray(fo).T

    if msg_is_nan:
        mask = fo == msg_fort
        if mask.any():
            if not fo.flags.writeable:
                fo = fo.copy()
            fo[mask] = msg_py

    if orig_ndim != 3:
        return fo.reshape(orig_lead_shape + (lat1d.shape[0],))
    return fo


# Helper function that checks the validity of the input


def _validity_check(lat2d, lon2d, fi, lat1d, lon1d):
    if (lon2d is None) | (lat2d is None):
        raise CoordinateError("rcm2points: lon2d and lat2d should always be provided")

    if lat2d.shape[0] != lon2d.shape[0] or lat2d.shape[1] != lon2d.shape[1]:
        raise DimensionError(
            "rcm2points: The input lat/lon grids must be the same size !"
        )

    if lat1d.shape[0] != lon1d.shape[0]:
        raise DimensionError("rcm2points: The output lat/lon grids must be same size !")

    if (
        lat2d.shape[0] < 2
        or lon2d.shape[0] < 2
        or lat2d.shape[1] < 2
        or lon2d.shape[1] < 2
    ):
        raise DimensionError(
            "rcm2points: The input/output lat/lon grids must have at least 2 elements !"
        )

    if fi.ndim < 2:
        raise DimensionError("rcm2points: fi must be at least two dimensions !\n")

    if (
        fi.shape[fi.ndim - 2] != lat2d.shape[0]
        or fi.shape[fi.ndim - 1] != lon2d.shape[1]
    ):
        raise DimensionError(
            "rcm2points: The rightmost dimensions of fi must be (nlat2d x nlon2d),"
            "where nlat2d and nlon2d are the size of the lat2d/lon2d arrays !"
        )


# Outer Wrapper <funcname>()
# This wrapper is excecuted in the __main__ python process, and should be
# used for any tasks which would not benefit from parallel execution.


# TODO: This function requires the input to have the coordinates in the rightmost two dimensions,
#  but xarray.DataArrray inputs with coordinates anywhere could/should actually be fine
def rcm2points(
    lat2d: supported_types,
    lon2d: supported_types,
    fi: supported_types,
    lat1d: supported_types,
    lon1d: supported_types,
    opt: int | np.number = 0,
    missing_value: np.number | float | None = None,
    meta: bool = False,
    **legacy_kwargs: Any,
) -> supported_types:
    """Interpolates data on a curvilinear grid (i.e. RCM, WRF, NARR) to an
    unstructured grid.

    Interpolates data on a curvilinear grid, such as those used by the RCM
    (Regional Climate Model), WRF (Weather Research and Forecasting) and NARR
    (North American Regional Reanalysis) models/datasets to an unstructured grid.
    All of these have latitudes that are oriented south-to-north. An inverse
    distance squared algorithm is used to perform the interpolation. Missing
    values are allowed and no extrapolation is performed.

    Parameters
    -----------

    lat2d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A two-dimensional array that specifies the latitudes locations of ``fi``. The latitude
        order must be south-to-north. Because this array is two-dimensional it is not an
        associated coordinate variable of ``fi``, so it should always be explicitly provided.

    lon2d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A two-dimensional array that specifies the longitude locations of ``fi``. The longitude
        order must be west-to-east. Because this array is two-dimensional it is not an
        associated coordinate variable of ``fi``, so it should always be explicitly provided.

    fi : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A multi-dimensional array to be interpolated. The rightmost two dimensions (latitude,
        longitude) are the dimensions to be interpolated.

    lat1d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A one-dimensional array that specifies the latitude coordinates of the output locations.

    lon1d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A one-dimensional array that specifies the longitude coordinates of the output locations.

    opt : :obj:`numpy.number`
        ``opt=0`` or ``1`` means use an inverse distance weight interpolation.
        ``opt=2`` means use a bilinear interpolation.

    missing_value : :obj:`numpy.number`
        A numpy scalar value that represent a missing value in ``fi``. This argument allows a user to
        use a missing value scheme other than NaN or masked arrays, similar to what NCL allows.

    meta : :obj:`bool`
        If set to True and the input array is an Xarray, the metadata from the input array will be
        copied to the output array; default is False.

    Notes
    -----
    Compatibility: the legacy ``msg`` keyword argument is deprecated and
    scheduled for removal in Skyborn 1.0; use ``missing_value`` instead.

    Returns
    -------

        fo : :class:`xarray.DataArray`, :class:`numpy.ndarray`
            The interpolated grid. A multi-dimensional array of the same size as ``fi`` except that the
            rightmost dimension sizes have been replaced by the number of coordinate pairs (``lat1d``,
            ``lon1d``).
    """
    resolved = resolve_deprecated_kwargs(
        "rcm2points",
        {"missing_value": missing_value},
        {"msg": "missing_value"},
        legacy_kwargs,
    )
    resolved_missing = resolved["missing_value"]

    # Basic validity checks
    _validity_check(lat2d, lon2d, fi, lat1d, lon1d)

    is_input_xr = isinstance(fi, xr.DataArray)
    fi_data = fi.data if is_input_xr else np.asarray(fi)
    lat2d_data = lat2d.data if isinstance(lat2d, xr.DataArray) else np.asarray(lat2d)
    lon2d_data = lon2d.data if isinstance(lon2d, xr.DataArray) else np.asarray(lon2d)
    lat1d_data = lat1d.data if isinstance(lat1d, xr.DataArray) else np.asarray(lat1d)
    lon1d_data = lon1d.data if isinstance(lon1d, xr.DataArray) else np.asarray(lon1d)

    # If input data is already chunked
    if isinstance(fi, xr.DataArray) and fi.chunks is not None:
        # Ensure last two dimensions of `fi` are not chunked
        if list(fi.chunks)[-2:] != [(lat2d.shape[0],), (lat2d.shape[1],)]:
            # [(lon2d.shape[0]), (lon2d.shape[1])] could also be used
            raise ChunkError(
                "rcm2points: fi must be unchunked along the rightmost two dimensions"
            )

    fo = _rcm2points(
        lat2d_data, lon2d_data, fi_data, lat1d_data, lon1d_data, resolved_missing, opt
    )

    # If input was xarray.DataArray, convert output to xarray.DataArray as well
    if isinstance(fi, xr.DataArray):
        return xr.DataArray(fo, attrs=fi.attrs if meta else {})

    return cast(np.ndarray, fo)
