from __future__ import annotations

from collections.abc import Hashable
from typing import Any, cast

import numpy as np
import xarray as xr
from skybornbackend.interp.fortran import rcm2rgrid as _rcm2rgrid_backend
from skybornbackend.interp.fortran.rcm2rgrid import drcm2rgrid, drgrid2rcm

from skyborn._param_compat import resolve_deprecated_kwargs

from .errors import ChunkError, CoordinateError
from .missing_values import complex_dtypes, float_dtypes, msg_dtype

_DEFAULT_DRCM2RGRID = drcm2rgrid
_DEFAULT_DRGRID2RCM = drgrid2rcm
_drcm2rgrid_corder = getattr(_rcm2rgrid_backend, "drcm2rgrid_corder", None)
_drgrid2rcm_corder = getattr(_rcm2rgrid_backend, "drgrid2rcm_corder", None)

supported_types = xr.DataArray | np.ndarray


def _default_missing_value_for_dtype(ndtype):
    if ndtype in float_dtypes:
        return np.nan
    if ndtype in complex_dtypes:
        return np.nan + np.nan * 1j
    return msg_dtype[ndtype]


def _prepare_rcm_missing(fi, msg_py):
    """Resolve missing-value contract without mutating caller buffers."""
    ndtype = fi.dtype.type
    msg_fort: Any = msg_dtype[ndtype]
    if msg_py is None:
        msg_py = _default_missing_value_for_dtype(ndtype)

    msg_is_nan = (ndtype in float_dtypes or ndtype in complex_dtypes) and bool(
        np.isnan(msg_py)
    )

    if msg_is_nan:
        nan_mask = np.isnan(fi)
        fi_work = np.where(nan_mask, msg_fort, fi) if nan_mask.any() else fi
        return fi_work, msg_py, msg_fort, True

    return fi, msg_py, msg_py, False


# Fortran Wrappers _<funcname>()
# These wrappers are executed within dask processes (if any), and could/should
# do anything that can benefit from parallel execution.


def _rcm2rgrid(lat2d, lon2d, fi, lat1d, lon1d, msg_py):
    if _drcm2rgrid_corder is not None and drcm2rgrid is _DEFAULT_DRCM2RGRID:
        return np.asarray(
            _drcm2rgrid_corder(lat2d, lon2d, fi, lat1d, lon1d, xmsg=msg_py)
        )

    orig_ndim = fi.ndim
    orig_lead_shape = fi.shape[:-2]
    fi_3d = fi.reshape((-1, fi.shape[-2], fi.shape[-1])) if orig_ndim != 3 else fi

    fi_work, msg_py_resolved, xmsg_call, needs_out_restore = _prepare_rcm_missing(
        fi_3d, msg_py
    )

    fi_t = np.transpose(fi_work, axes=(2, 1, 0))
    lat2d_t = np.transpose(lat2d, axes=(1, 0))
    lon2d_t = np.transpose(lon2d, axes=(1, 0))

    fo = drcm2rgrid(lat2d_t, lon2d_t, fi_t, lat1d, lon1d, xmsg=xmsg_call)
    fo = np.transpose(np.asarray(fo), axes=(2, 1, 0))

    if needs_out_restore:
        mask = fo == xmsg_call
        if mask.any():
            if not fo.flags.writeable:
                fo = fo.copy()
            fo[mask] = msg_py_resolved

    if orig_ndim != 3:
        return fo.reshape(orig_lead_shape + (lat1d.shape[0], lon1d.shape[0]))
    return fo


def _rgrid2rcm(lat1d, lon1d, fi, lat2d, lon2d, msg_py):
    if _drgrid2rcm_corder is not None and drgrid2rcm is _DEFAULT_DRGRID2RCM:
        return np.asarray(
            _drgrid2rcm_corder(lat1d, lon1d, fi, lat2d, lon2d, xmsg=msg_py)
        )

    orig_ndim = fi.ndim
    orig_lead_shape = fi.shape[:-2]
    fi_3d = fi.reshape((-1, fi.shape[-2], fi.shape[-1])) if orig_ndim != 3 else fi

    fi_work, msg_py_resolved, xmsg_call, needs_out_restore = _prepare_rcm_missing(
        fi_3d, msg_py
    )

    fi_t = np.transpose(fi_work, axes=(2, 1, 0))
    lat2d_t = np.transpose(lat2d, axes=(1, 0))
    lon2d_t = np.transpose(lon2d, axes=(1, 0))

    fo = drgrid2rcm(lat1d, lon1d, fi_t, lat2d_t, lon2d_t, xmsg=xmsg_call)
    fo = np.transpose(np.asarray(fo), axes=(2, 1, 0))

    if needs_out_restore:
        mask = fo == xmsg_call
        if mask.any():
            if not fo.flags.writeable:
                fo = fo.copy()
            fo[mask] = msg_py_resolved

    if orig_ndim != 3:
        return fo.reshape(orig_lead_shape + lat2d.shape)
    return fo


def _regridded_rectilinear_coords(
    fi: xr.DataArray, lat1d: np.ndarray, lon1d: np.ndarray
) -> dict[Hashable, xr.DataArray | np.ndarray]:
    """Preserve only coordinates that remain shape-compatible after regridding."""

    lat_dim = fi.dims[-2]
    lon_dim = fi.dims[-1]
    remapped_dims = {lat_dim, lon_dim}
    coords: dict[Hashable, xr.DataArray | np.ndarray] = {}

    for name, coord in fi.coords.items():
        if name in remapped_dims:
            continue
        if any(dim in remapped_dims for dim in coord.dims):
            continue
        coords[name] = coord

    coords[lat_dim] = lat1d
    coords[lon_dim] = lon1d
    return coords


# Outer Wrappers <funcname>()
# These wrappers are executed in the __main__ python process, and should be
# used for any tasks which would not benefit from parallel execution.


def rcm2rgrid(
    lat2d: supported_types,
    lon2d: supported_types,
    fi: supported_types,
    lat1d: supported_types,
    lon1d: supported_types,
    missing_value: np.number | float | None = None,
    meta: bool = False,
    **legacy_kwargs: Any,
) -> supported_types:
    """Interpolates data on a curvilinear grid (i.e. RCM, WRF, NARR) to a
    rectilinear grid.

    Interpolates RCM (Regional Climate Model), WRF (Weather Research and Forecasting) and
    NARR (North American Regional Reanalysis) grids to a rectilinear grid. Actually, this
    function will interpolate most grids that use curvilinear latitude/longitude grids.
    No extrapolation is performed beyond the range of the input coordinates. Missing values
    are allowed but ignored.

    The weighting method used is simple inverse distance squared. Missing values are allowed
    but ignored.

    The code searches the input curvilinear grid latitudes and longitudes for the four
    grid points that surround a specified output grid coordinate. Because one or more of
    these input points could contain missing values, fewer than four points
    could be used in the interpolation.

    Curvilinear grids which have two-dimensional latitude and longitude coordinate axes present
    some issues because the coordinates are not necessarily monotonically increasing. The simple
    search algorithm used by ``rcm2rgrid`` is not capable of handling all cases. The result is that,
    sometimes, there are small gaps in the interpolated grids. Any interior points not
    interpolated in the initial interpolation pass will be filled using linear interpolation.

    In some cases, edge points may not be filled.

    Parameters
    ----------

    lat2d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A two-dimensional array that specifies the latitudes locations of the input
        (``fi``). Because this array is two-dimensional, it is not an associated
        coordinate variable of ``fi``; therefore, it always needs to be explicitly
        provided. The latitude order must be south-to-north.

    lon2d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A two-dimensional array that specifies the longitudes locations of the input
        (``fi``). Because this array is two-dimensional, it is not an associated
        coordinate variable of ``fi``; therefore, it always needs to be explicitly
        provided. The latitude order must be west-to-east.

    fi : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A multi-dimensional array to be interpolated. The rightmost two
        dimensions (latitude, longitude) are the dimensions to be interpolated.

    lat1d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A one-dimensional array that specifies the latitude coordinates of
        the regular grid. Must be monotonically increasing.

    lon1d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A one-dimensional array that specifies the longitude coordinates of
        the regular grid. Must be monotonically increasing.

    missing_value : :obj:`numpy.number`
        A numpy scalar value that represent a missing value in ``fi``.
        This argument allows a user to use a missing value scheme
        other than NaN or masked arrays, similar to what NCL allows.

    meta : :obj:`bool`
        If set to True and the input array is an Xarray, the metadata
        from the input array will be copied to the output array;
        default is False.

    Notes
    -----
    Compatibility: the legacy ``msg`` keyword argument is deprecated and
    scheduled for removal in Skyborn 1.0; use ``missing_value`` instead.

    Returns
    -------

    fo : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        The interpolated grid. A multi-dimensional array
        of the same size as ``fi`` except that the rightmost dimension sizes have been
        replaced by the sizes of ``lat1d`` and ``lon1d``, respectively.

    Examples
    --------

    Example 1: Using rcm2rgrid with :class:`xarray.DataArray` input

    .. code-block:: python

    import numpy as np
    import xarray as xr
    from skyborn.interp import rcm2rgrid

        # Open a netCDF data file using xarray default engine and load the data stream
        ds = xr.open_dataset("./ruc.nc")

        # [INPUT] Grid & data info on the source curvilinear
        ht_curv=ds.DIST_236_CBL[:]
        lat2D_curv=ds.gridlat_236[:]
        lon2D_curv=ds.gridlon_236[:]

        # [OUTPUT] Grid on destination rectilinear grid (or read the 1D lat and lon from
        #          an other .nc file.
        newlat1D_rect=np.linspace(lat2D_curv.min(), lat2D_curv.max(), 100)
        newlon1D_rect=np.linspace(lon2D_curv.min(), lon2D_curv.max(), 100)

    ht_rect = rcm2rgrid(lat2D_curv, lon2D_curv, ht_curv, newlat1D_rect, newlon1D_rect)
    """
    resolved = resolve_deprecated_kwargs(
        "rcm2rgrid",
        {"missing_value": missing_value},
        {"msg": "missing_value"},
        legacy_kwargs,
    )
    resolved_missing = resolved["missing_value"]

    if (lon2d is None) | (lat2d is None):
        raise CoordinateError("rcm2rgrid: lon2d and lat2d should always be provided!")

    lat2d_data = lat2d.data if isinstance(lat2d, xr.DataArray) else np.asarray(lat2d)
    lon2d_data = lon2d.data if isinstance(lon2d, xr.DataArray) else np.asarray(lon2d)
    lat1d_data = lat1d.data if isinstance(lat1d, xr.DataArray) else np.asarray(lat1d)
    lon1d_data = lon1d.data if isinstance(lon1d, xr.DataArray) else np.asarray(lon1d)

    fi_data: Any
    if isinstance(fi, xr.DataArray):
        if fi.chunks is not None:
            if list(fi.chunks)[-2:] != [(lat2d_data.shape[0],), (lat2d_data.shape[1],)]:
                raise ChunkError(
                    "rcm2rgrid: `fi` must be unchunked along the rightmost two dimensions!"
                )
        fi_data = fi.data
    else:
        fi_data = np.asarray(fi)

    # Inner Fortran wrapper call
    fo = _rcm2rgrid(
        lat2d_data, lon2d_data, fi_data, lat1d_data, lon1d_data, resolved_missing
    )

    # If input was xarray.DataArray, convert output to xarray.DataArray as well
    if isinstance(fi, xr.DataArray):
        return xr.DataArray(
            fo,
            attrs=fi.attrs if meta else {},
            dims=fi.dims,
            coords=_regridded_rectilinear_coords(fi, lat1d_data, lon1d_data),
        )

    return cast(np.ndarray, fo)


# TODO: This function requires the input to have the coordinates in the rightmost two dimensions,
#  but xarray.DataArrray inputs with coordinates anywhere could/should actually be fine
def rgrid2rcm(
    lat1d: supported_types,
    lon1d: supported_types,
    fi: supported_types,
    lat2d: supported_types,
    lon2d: supported_types,
    missing_value: np.number | float | None = None,
    meta: bool = False,
    **legacy_kwargs: Any,
) -> supported_types:
    """Interpolates data on a rectilinear lat/lon grid to a curvilinear grid
    like those used by the RCM, WRF and NARR models/datasets.

    Interpolates data on a rectilinear lat/lon grid to a curvilinear grid, such as those
    used by the RCM (Regional Climate Model), WRF (Weather Research and Forecasting) and
    NARR (North American Regional Reanalysis) models/datasets. No extrapolation is
    performed beyond the range of the input coordinates. The method used is simple inverse
    distance weighting. Missing values are allowed but ignored.

    Parameters
    ----------

    lat1d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A one-dimensional array that specifies the latitude coordinates of
        the regular grid. Must be monotonically increasing.

        Note: It should only be explicitly provided when the input (``fi``) is
        ``numpy.ndarray``; otherwise, it should come from ``fi.coords``.

    lon1d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A one-dimensional array that specifies the longitude coordinates of
        the regular grid. Must be monotonically increasing.

        Note: It should only be explicitly provided when the input (``fi``) is
        ``numpy.ndarray``; otherwise, it should come from ``fi.coords``.

    fi : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A multi-dimensional array to be interpolated. The rightmost two
        dimensions (latitude, longitude) are the dimensions to be interpolated.

    lat2d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A two-dimensional array that specifies the latitude locations of the
        input (``fi``). Because this array is two-dimensional it is not an
        associated coordinate variable of ``fi``.

    lon2d : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        A two-dimensional array that specifies the longitude locations of the
        input (``fi``). Because this array is two-dimensional it is not an
        associated coordinate variable of ``fi``.

    missing_value : :obj:`numpy.number`
        A numpy scalar value that represents a missing value in ``fi``.
        This argument allows a user to use a missing value scheme
        other than NaN or masked arrays, similar to what NCL allows.

    meta : :obj:`bool`
        If set to True and the input array is an Xarray, the metadata
        from the input array will be copied to the output array;
        default is False.

    Notes
    -----
    Compatibility: the legacy ``msg`` keyword argument is deprecated and
    scheduled for removal in Skyborn 1.0; use ``missing_value`` instead.

    Returns
    -------

    fo : :class:`xarray.DataArray`, :class:`numpy.ndarray`
        The interpolated grid. A multi-dimensional array of the same size as
        ``fi`` except that the rightmost dimension sizes have been replaced
        by the sizes of ``lat2d`` (or ``lon2d``).

    Examples
    --------

    Example 1: Using rgrid2rcm with :class:`xarray.DataArray` input

    .. code-block:: python

    import numpy as np
    import xarray as xr
    from skyborn.interp import rgrid2rcm

        # Open a netCDF data file using xarray default engine and load the data stream
        # input grid and data
        ds_rect = xr.open_dataset("./DATAFILE_RECT.nc")

        # [INPUT] Grid & data info on the source rectilinear
        ht_rect   =ds_rect.SOME_FIELD[:]
        lat1D_rect=ds_rect.gridlat_[:]
        lon1D_rect=ds_rect.gridlon_[:]

        # Open a netCDF data file using xarray default engine and load the data stream
        # for output grid
        ds_curv = xr.open_dataset("./DATAFILE_CURV.nc")

        # [OUTPUT] Grid on destination curvilinear grid (or read the 2D lat and lon from
        #          an other .nc file
        newlat2D_rect=ds_curv.gridlat2D_[:]
        newlon2D_rect=ds_curv.gridlat2D_[:]

    ht_curv = rgrid2rcm(lat1D_rect, lon1D_rect, ht_rect, newlat2D_curv, newlon2D_curv)
    """

    resolved = resolve_deprecated_kwargs(
        "rgrid2rcm",
        {"missing_value": missing_value},
        {"msg": "missing_value"},
        legacy_kwargs,
    )
    resolved_missing = resolved["missing_value"]

    fi_data: Any
    if not isinstance(fi, xr.DataArray):
        if (lon1d is None) | (lat1d is None):
            raise CoordinateError(
                "rgrid2rcm: Arguments `lon1d` and `lat1d` must be provided "
                "explicitly unless `fi` is an xarray.DataArray."
            )
        fi_data = np.asarray(fi)
        lon1d_data = np.asarray(lon1d)
        lat1d_data = np.asarray(lat1d)
    else:
        lon1d_coord = fi.coords[fi.dims[-1]]
        lat1d_coord = fi.coords[fi.dims[-2]]
        if fi.chunks is not None:
            if list(fi.chunks)[-2:] != [lat1d_coord.shape, lon1d_coord.shape]:
                raise Exception(
                    "rgrid2rcm: `fi` must be unchunked along the last two dimensions"
                )
        fi_data = fi.data
        lon1d_data = lon1d_coord.data
        lat1d_data = lat1d_coord.data

    lat2d_data = lat2d.data if isinstance(lat2d, xr.DataArray) else np.asarray(lat2d)
    lon2d_data = lon2d.data if isinstance(lon2d, xr.DataArray) else np.asarray(lon2d)

    # Inner Fortran wrapper call
    fo = _rgrid2rcm(
        lat1d_data, lon1d_data, fi_data, lat2d_data, lon2d_data, resolved_missing
    )

    # If input was xarray.DataArray, convert output to xarray.DataArray as well
    if isinstance(fi, xr.DataArray):
        return xr.DataArray(fo, attrs=fi.attrs if meta else {}, dims=fi.dims)

    return cast(np.ndarray, fo)
