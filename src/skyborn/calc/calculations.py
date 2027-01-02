import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from skyborn._optional import import_optional_dependency
from skyborn._xarray_dispatch import is_xarray_dataarray

# Lazy imports to avoid loading heavy dependencies at startup


def _get_metpy_calc():
    """Lazy import of metpy.calc to avoid startup overhead"""
    return import_optional_dependency(
        "metpy.calc",
        extra="meteo",
        feature="calculate_theta_se",
    )


def _get_metpy_units():
    """Lazy import of metpy.units to avoid startup overhead"""
    return import_optional_dependency(
        "metpy.units",
        extra="meteo",
        feature="calculate_theta_se",
    ).units


def _get_pearsonr():
    """Lazy import of scipy.stats.pearsonr for p-value calculation"""
    from scipy.stats import pearsonr

    return pearsonr


__all__ = [
    "linear_regression",
    "spatial_correlation",
    "convert_longitude_range",
    "pearson_correlation",
    "spearman_correlation",
    "kendall_correlation",
    "calculate_potential_temperature",
]


def _ols_1d_batch(y_2d: np.ndarray, x_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized closed-form OLS slopes and two-sided t-test p-values."""
    n_samples, n_pts = y_2d.shape
    if n_pts == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if n_samples < 3:
        return (
            np.full(n_pts, np.nan, dtype=np.float64),
            np.full(n_pts, np.nan, dtype=np.float64),
        )

    dx = x_1d - np.mean(x_1d)
    ss_x = float(np.dot(dx, dx))
    if ss_x == 0.0:
        return (
            np.full(n_pts, np.nan, dtype=np.float64),
            np.full(n_pts, np.nan, dtype=np.float64),
        )

    dy = y_2d - np.mean(y_2d, axis=0)
    cov_xy = dx @ dy
    slopes = cov_xy / ss_x
    ss_y = np.einsum("ij,ij->j", dy, dy)

    r2 = np.zeros(n_pts, dtype=np.float64)
    nonzero_y = ss_y > 0.0
    r2[nonzero_y] = np.clip(
        (cov_xy[nonzero_y] ** 2) / (ss_x * ss_y[nonzero_y]), 0.0, 1.0
    )

    from scipy.special import betainc

    p_values = betainc(0.5 * (n_samples - 2), 0.5, 1.0 - r2)
    return slopes, p_values


def _wrap_reduced_xarray_pair(
    source: xr.DataArray,
    first: np.ndarray,
    second: np.ndarray,
    first_attrs: dict[str, str],
    second_attrs: dict[str, str],
) -> tuple[xr.DataArray, xr.DataArray]:
    """Wrap 2D NumPy outputs as DataArrays preserving non-reduced dims and coords."""
    reduced_dim = source.dims[0]
    output_dims = source.dims[1:]
    output_coords = {
        name: coord
        for name, coord in source.coords.items()
        if reduced_dim not in coord.dims
    }
    return (
        xr.DataArray(first, dims=output_dims, coords=output_coords, attrs=first_attrs),
        xr.DataArray(
            second, dims=output_dims, coords=output_coords, attrs=second_attrs
        ),
    )


def _linear_regression_numpy(
    data_arr: np.ndarray, predictor_arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if data_arr.ndim != 3:
        raise ValueError(f"data must be 3D, got {data_arr.ndim}D")
    if predictor_arr.ndim != 1:
        raise ValueError(f"predictor must be 1D, got {predictor_arr.ndim}D")
    if data_arr.shape[0] != predictor_arr.shape[0]:
        raise ValueError(
            f"Number of samples in data ({data_arr.shape[0]}) must match "
            f"length of predictor ({len(predictor_arr)})"
        )

    n_samples, dim1, dim2 = data_arr.shape
    nan_mask_predictor = np.isnan(predictor_arr)
    nan_mask_data = np.isnan(data_arr)
    has_predictor_nan = bool(np.any(nan_mask_predictor))
    has_data_nan = bool(np.any(nan_mask_data))

    # Fast path for clean inputs without NaNs
    if not has_predictor_nan and not has_data_nan:
        data_flat = data_arr.reshape((n_samples, dim1 * dim2))
        slopes_flat, p_flat = _ols_1d_batch(data_flat, predictor_arr)
        return slopes_flat.reshape((dim1, dim2)), p_flat.reshape((dim1, dim2))

    # Predictor-only NaNs: drop invalid time steps and run vectorized batch OLS
    if not has_data_nan:
        valid_steps = ~nan_mask_predictor
        n_valid_steps = int(np.sum(valid_steps))
        if n_valid_steps < 3:
            return (
                np.full((dim1, dim2), np.nan, dtype=np.float64),
                np.full((dim1, dim2), np.nan, dtype=np.float64),
            )
        pred_valid = predictor_arr[valid_steps]
        dx = pred_valid - np.mean(pred_valid)
        if float(np.dot(dx, dx)) == 0.0:
            return (
                np.full((dim1, dim2), np.nan, dtype=np.float64),
                np.full((dim1, dim2), np.nan, dtype=np.float64),
            )
        data_valid = data_arr[valid_steps].reshape((n_valid_steps, dim1 * dim2))
        slopes_flat, p_flat = _ols_1d_batch(data_valid, pred_valid)
        return slopes_flat.reshape((dim1, dim2)), p_flat.reshape((dim1, dim2))

    # Data contains NaNs (with or without predictor NaNs): pairwise masking per grid point
    n_pts = dim1 * dim2
    slopes = np.full(n_pts, np.nan, dtype=np.float64)
    p_values = np.full(n_pts, np.nan, dtype=np.float64)

    if has_predictor_nan:
        valid_steps = ~nan_mask_predictor
        n_t = int(np.sum(valid_steps))
        if n_t < 3:
            return slopes.reshape((dim1, dim2)), p_values.reshape((dim1, dim2))
        x = predictor_arr[valid_steps]
        y_raw = data_arr[valid_steps].reshape((n_t, n_pts))
        valid = ~nan_mask_data[valid_steps].reshape((n_t, n_pts))
    else:
        n_t = n_samples
        if n_t < 3:
            return slopes.reshape((dim1, dim2)), p_values.reshape((dim1, dim2))
        x = predictor_arr
        y_raw = data_arr.reshape((n_t, n_pts))
        valid = ~nan_mask_data.reshape((n_t, n_pts))

    valid_counts = np.sum(valid, axis=0)
    sufficient = valid_counts >= 3
    if not np.any(sufficient):
        return slopes.reshape((dim1, dim2)), p_values.reshape((dim1, dim2))

    valid_s = valid[:, sufficient]
    counts_s = valid_counts[sufficient].astype(np.float64)
    y_s = np.where(valid_s, y_raw[:, sufficient], 0.0)
    x_col = x[:, np.newaxis]

    x_mean = np.sum(np.where(valid_s, x_col, 0.0), axis=0) / counts_s
    y_mean = np.sum(y_s, axis=0) / counts_s

    dx = np.where(valid_s, x_col - x_mean[np.newaxis, :], 0.0)
    dy = np.where(valid_s, y_s - y_mean[np.newaxis, :], 0.0)

    ss_x = np.einsum("ij,ij->j", dx, dx)
    ss_y = np.einsum("ij,ij->j", dy, dy)
    cov_xy = np.einsum("ij,ij->j", dx, dy)

    nonzero_x = ss_x > 0.0
    if np.any(nonzero_x):
        slopes_s = np.full(counts_s.shape, np.nan, dtype=np.float64)
        p_s = np.full(counts_s.shape, np.nan, dtype=np.float64)

        ss_x_nz = ss_x[nonzero_x]
        ss_y_nz = ss_y[nonzero_x]
        cov_nz = cov_xy[nonzero_x]

        slopes_s[nonzero_x] = cov_nz / ss_x_nz

        r2 = np.zeros(ss_x_nz.shape, dtype=np.float64)
        nonzero_y = ss_y_nz > 0.0
        r2[nonzero_y] = np.clip(
            (cov_nz[nonzero_y] ** 2) / (ss_x_nz[nonzero_y] * ss_y_nz[nonzero_y]),
            0.0,
            1.0,
        )

        from scipy.special import betainc

        p_s[nonzero_x] = betainc(0.5 * (counts_s[nonzero_x] - 2.0), 0.5, 1.0 - r2)

        slopes[sufficient] = slopes_s
        p_values[sufficient] = p_s

    return slopes.reshape((dim1, dim2)), p_values.reshape((dim1, dim2))


def linear_regression(
    data: np.ndarray | xr.DataArray, predictor: np.ndarray | xr.DataArray
) -> tuple[np.ndarray, np.ndarray] | tuple[xr.DataArray, xr.DataArray]:
    """
    Perform linear regression between a 3D data array and a predictor sequence.
    Handles both numpy arrays and xarray DataArrays with pairwise NaN masking.

    Parameters
    ----------
    data : np.ndarray or xr.DataArray
        A 3D array of shape (n_samples, dim1, dim2) containing dependent variables.
        Missing values should be represented as NaN.
    predictor : np.ndarray or xr.DataArray
        A 1D array of shape (n_samples,) containing the independent variable.
        Missing values should be represented as NaN.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] or tuple[xr.DataArray, xr.DataArray]
        A tuple containing:
        - regression_coefficients: The slope of the regression line with shape (dim1, dim2)
        - p_values: The two-sided t-test p-values of the regression with shape (dim1, dim2)
        When ``data`` is an ``xr.DataArray``, both outputs are ``xr.DataArray``
        objects preserving non-reduced dimensions and coordinates.

    Raises
    ------
    ValueError
        If the number of samples in data doesn't match the length of the predictor,
        or if input dimensions are invalid.

    Notes
    -----
    When NaN values are present in ``data`` or ``predictor``, invalid
    ``(data, predictor)`` pairs are masked out per grid point without imputing
    zeros. Grid points with fewer than 3 valid pairs or zero predictor variance
    over their valid pairs return ``NaN`` for both slope and p-value.

    .. versionchanged::
        Previously, ``NaN`` entries in ``predictor`` were replaced with ``0.0``
        and grid points with any ``NaN`` time step returned ``NaN``. Grid points
        with partial ``NaN`` coverage and at least 3 valid pairs now return
        unbiased OLS estimates.
    """
    data_is_xarray = is_xarray_dataarray(data)
    data_arr = np.asarray(getattr(data, "values", data), dtype=np.float64)
    predictor_arr = np.asarray(
        getattr(predictor, "values", predictor), dtype=np.float64
    )

    slopes, p_values = _linear_regression_numpy(data_arr, predictor_arr)
    if data_is_xarray:
        return _wrap_reduced_xarray_pair(
            data,  # type: ignore[arg-type]
            slopes,
            p_values,
            {"long_name": "Linear regression slope"},
            {"long_name": "Linear regression p-value", "units": "1"},
        )
    return slopes, p_values


_SPATIAL_CORR_CHUNK_SIZE = 4096


def _iter_spatial_chunks(
    data: np.ndarray,
    valid_pred_mask: np.ndarray | None,
    chunk_size: int,
):
    """Yield (start, end, chunk_2d) slices over flattened spatial cells without full copies."""
    n_time, n_lat, n_lon = data.shape
    n_pts = n_lat * n_lon
    n_t = (
        int(np.count_nonzero(valid_pred_mask))
        if valid_pred_mask is not None
        else n_time
    )

    can_view_flat = (
        n_lat <= 1 or n_lon <= 1 or data.strides[1] == n_lon * data.strides[2]
    )
    if can_view_flat:
        data_flat = data.reshape((n_time, n_pts))
        for start in range(0, n_pts, chunk_size):
            end = min(start + chunk_size, n_pts)
            if valid_pred_mask is not None:
                yield start, end, data_flat[valid_pred_mask, start:end]
            else:
                yield start, end, data_flat[:, start:end]
    else:
        lat_step = max(1, chunk_size // max(n_lon, 1))
        for lat_start in range(0, n_lat, lat_step):
            lat_end = min(lat_start + lat_step, n_lat)
            start = lat_start * n_lon
            end = lat_end * n_lon
            if valid_pred_mask is not None:
                sub = data[valid_pred_mask, lat_start:lat_end, :]
            else:
                sub = data[:, lat_start:lat_end, :]
            yield start, end, sub.reshape((n_t, end - start))


def _spatial_correlation_numpy(
    data: np.ndarray, predictor: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(data) != len(predictor):
        raise ValueError(
            f"Time dimension of data ({data.shape[0]}) must match "
            f"length of predictor ({len(predictor)})"
        )

    n_time, n_lat, n_lon = data.shape
    n_pts = n_lat * n_lon
    correlation_coef = np.full(n_pts, np.nan, dtype=np.float64)
    p_values = np.full(n_pts, np.nan, dtype=np.float64)

    if n_pts == 0:
        return (
            correlation_coef.reshape((n_lat, n_lon)),
            p_values.reshape((n_lat, n_lon)),
        )

    # Filter invalid predictor timestamps once before scanning spatial cells
    pred_nan_mask = np.isnan(predictor)
    has_pred_nan = bool(np.any(pred_nan_mask))

    if has_pred_nan:
        valid_pred_mask: np.ndarray | None = ~pred_nan_mask
        if int(np.count_nonzero(valid_pred_mask)) < 3:
            return (
                correlation_coef.reshape((n_lat, n_lon)),
                p_values.reshape((n_lat, n_lon)),
            )
        pred_valid = np.asarray(predictor[valid_pred_mask], dtype=np.float64)
    else:
        valid_pred_mask = None
        if n_time < 3:
            return (
                correlation_coef.reshape((n_lat, n_lon)),
                p_values.reshape((n_lat, n_lon)),
            )
        pred_valid = np.asarray(predictor, dtype=np.float64)

    n_t = pred_valid.shape[0]
    if n_t == 0:
        return (
            correlation_coef.reshape((n_lat, n_lon)),
            p_values.reshape((n_lat, n_lon)),
        )

    pred_centered_full = pred_valid - np.mean(pred_valid)
    pred_ss_full = float(np.dot(pred_centered_full, pred_centered_full))
    if pred_ss_full == 0.0:
        return (
            correlation_coef.reshape((n_lat, n_lon)),
            p_values.reshape((n_lat, n_lon)),
        )

    counts = np.full(n_pts, n_t, dtype=np.intp)

    for start, end, chunk in _iter_spatial_chunks(
        data, valid_pred_mask, _SPATIAL_CORR_CHUNK_SIZE
    ):
        nan_mask = np.isnan(chunk)
        if np.any(nan_mask):
            valid_mask = ~nan_mask
            del nan_mask
            valid_counts = np.count_nonzero(valid_mask, axis=0)
            counts[start:end] = valid_counts

            if chunk.dtype == np.float64 and not np.shares_memory(chunk, data):
                chunk_work = chunk
            else:
                chunk_work = np.array(chunk, dtype=np.float64, copy=True)
            chunk_work[~valid_mask] = 0.0

            k = end - start
            pred_sum = np.einsum("i,ij->j", pred_valid, valid_mask)
            data_sum = np.sum(chunk_work, axis=0)

            pred_means = np.divide(
                pred_sum,
                valid_counts,
                out=np.zeros(k, dtype=np.float64),
                where=valid_counts > 0,
            )
            data_means = np.divide(
                data_sum,
                valid_counts,
                out=np.zeros(k, dtype=np.float64),
                where=valid_counts > 0,
            )

            chunk_work -= data_means
            chunk_work *= valid_mask

            pred_centered = pred_valid[:, np.newaxis] - pred_means
            pred_centered *= valid_mask

            numerator = np.einsum("ij,ij->j", pred_centered, chunk_work)
            pred_ss = np.einsum("ij,ij->j", pred_centered, pred_centered)
            data_ss = np.einsum("ij,ij->j", chunk_work, chunk_work)

            valid_var = (valid_counts >= 3) & (pred_ss > 0.0) & (data_ss > 0.0)
            if np.any(valid_var):
                r_chunk = np.full(k, np.nan, dtype=np.float64)
                r_chunk[valid_var] = numerator[valid_var] / np.sqrt(
                    pred_ss[valid_var] * data_ss[valid_var]
                )
                correlation_coef[start:end] = r_chunk
        else:
            del nan_mask
            chunk_f64 = np.asarray(chunk, dtype=np.float64)
            chunk_centered = chunk_f64 - np.mean(chunk_f64, axis=0)
            numerator = pred_centered_full @ chunk_centered
            data_ss = np.einsum("ij,ij->j", chunk_centered, chunk_centered)

            valid_var = data_ss > 0.0
            if np.any(valid_var):
                r_chunk = np.full(end - start, np.nan, dtype=np.float64)
                r_chunk[valid_var] = numerator[valid_var] / np.sqrt(
                    pred_ss_full * data_ss[valid_var]
                )
                correlation_coef[start:end] = r_chunk

    valid_r = ~np.isnan(correlation_coef)
    calc_p = valid_r & (np.abs(correlation_coef) < 1.0)
    if np.any(calc_p):
        from scipy.stats import t

        r_calc = correlation_coef[calc_p]
        df_calc = counts[calc_p] - 2
        t_stat = r_calc * np.sqrt(df_calc / (1.0 - r_calc**2))
        p_values[calc_p] = 2.0 * (1.0 - t.cdf(np.abs(t_stat), df_calc))

    perfect_r = valid_r & (np.abs(correlation_coef) >= 1.0)
    p_values[perfect_r] = 0.0

    return (
        correlation_coef.reshape((n_lat, n_lon)),
        p_values.reshape((n_lat, n_lon)),
    )


def spatial_correlation(
    data: np.ndarray | xr.DataArray, predictor: np.ndarray | xr.DataArray
) -> tuple[np.ndarray, np.ndarray] | tuple[xr.DataArray, xr.DataArray]:
    """
    Perform fast spatial correlation between a 3D data array and a predictor time series.
    Optimized for vectorized operations to avoid slow loops over lat/lon grid points.

    Parameters
    ----------
    data : np.ndarray or xr.DataArray
        A 3D array of shape (time, lat, lon) containing spatial data.
        Missing values should be represented as NaN.
    predictor : np.ndarray or xr.DataArray
        A 1D array of shape (time,) containing the predictor time series.
        Missing values should be represented as NaN.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] or tuple[xr.DataArray, xr.DataArray]
        A tuple containing:
        - correlation_coefficients: Pearson correlation coefficients with shape (lat, lon)
        - p_values: The p-values of the correlations with shape (lat, lon)
        When ``data`` is an ``xr.DataArray``, both outputs are ``xr.DataArray``
        objects preserving non-reduced dimensions and coordinates.

    Raises
    ------
    ValueError
        If the time dimension of data doesn't match the length of the predictor.
    """
    data_is_xarray = is_xarray_dataarray(data)
    data_arr = getattr(data, "values", data)
    predictor_arr = getattr(predictor, "values", predictor)

    corr_coef, p_values = _spatial_correlation_numpy(data_arr, predictor_arr)
    if data_is_xarray:
        return _wrap_reduced_xarray_pair(
            data,  # type: ignore[arg-type]
            corr_coef,
            p_values,
            {"long_name": "Pearson correlation coefficient", "units": "1"},
            {"long_name": "Correlation p-value", "units": "1"},
        )
    return corr_coef, p_values


def convert_longitude_range(
    data: xr.DataArray | xr.Dataset, lon: str = "lon", center_on_180: bool = True
) -> xr.DataArray | xr.Dataset:
    """
    Wrap longitude coordinates of DataArray or Dataset to either -180..179 or 0..359.

    Parameters
    ----------
    data : xr.DataArray or xr.Dataset
        An xarray DataArray or Dataset object containing longitude coordinates.
    lon : str, optional
        The name of the longitude coordinate, default is 'lon'.
    center_on_180 : bool, optional
        If True, wrap longitude from 0..359 to -180..179;
        If False, wrap longitude from -180..179 to 0..359.

    Returns
    -------
    xr.DataArray or xr.Dataset
        The DataArray or Dataset with wrapped longitude coordinates.
    """
    return data.assign_coords(
        **{
            lon: (
                lambda x: (
                    ((x[lon] + 180) % 360 - 180) if center_on_180 else (x[lon] % 360)
                )
            )
        }
    ).sortby(lon, ascending=True)


def _prepare_correlation_inputs(
    x: ArrayLike | xr.DataArray, y: ArrayLike | xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten real array-like correlation inputs to 1D float arrays and drop NaN pairs."""
    x_raw = np.asarray(getattr(x, "values", x))
    y_raw = np.asarray(getattr(y, "values", y))
    if np.iscomplexobj(x_raw) or np.iscomplexobj(y_raw):
        raise TypeError("Correlation inputs must be real-valued, not complex")

    x_arr = x_raw.astype(float, copy=False).ravel()
    y_arr = y_raw.astype(float, copy=False).ravel()

    if x_arr.size != y_arr.size:
        raise ValueError(
            f"Input arrays must have the same number of elements, "
            f"got {x_arr.size} and {y_arr.size}"
        )

    valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
    return x_arr[valid], y_arr[valid]


def _has_insufficient_correlation_data(x: np.ndarray, y: np.ndarray) -> bool:
    """Return True when fewer than two valid pairs remain or either input is constant."""
    return bool(x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]))


def pearson_correlation(
    x: ArrayLike | xr.DataArray, y: ArrayLike | xr.DataArray
) -> float:
    """
    Calculate Pearson correlation coefficient.

    Parameters
    ----------
    x, y : array-like
        Input data arrays.

    Returns
    -------
    float
        Pearson correlation coefficient.
    """
    x_valid, y_valid = _prepare_correlation_inputs(x, y)
    if _has_insufficient_correlation_data(x_valid, y_valid):
        return float(np.nan)
    return float(np.corrcoef(x_valid, y_valid)[0, 1])


def spearman_correlation(
    x: ArrayLike | xr.DataArray, y: ArrayLike | xr.DataArray
) -> float:
    """
    Calculate Spearman rank correlation coefficient.

    Parameters
    ----------
    x, y : array-like
        Input data arrays.

    Returns
    -------
    float
        Spearman correlation coefficient.
    """
    from scipy.stats import spearmanr

    x_valid, y_valid = _prepare_correlation_inputs(x, y)
    if _has_insufficient_correlation_data(x_valid, y_valid):
        return float(np.nan)
    correlation, _ = spearmanr(x_valid, y_valid)
    return float(correlation)


def kendall_correlation(
    x: ArrayLike | xr.DataArray, y: ArrayLike | xr.DataArray
) -> float:
    """
    Calculate Kendall's tau correlation coefficient.

    Parameters
    ----------
    x, y : array-like
        Input data arrays.

    Returns
    -------
    float
        Kendall's tau correlation coefficient.
    """
    from scipy.stats import kendalltau

    x_valid, y_valid = _prepare_correlation_inputs(x, y)
    if _has_insufficient_correlation_data(x_valid, y_valid):
        return float(np.nan)
    correlation, _ = kendalltau(x_valid, y_valid)
    return float(correlation)


def calculate_potential_temperature(
    temperature: np.ndarray | xr.DataArray,
    pressure: np.ndarray | xr.DataArray,
    reference_pressure: float = 1000.0,
) -> np.ndarray | xr.DataArray:
    """
    Calculate potential temperature using fast numpy operations.

    This implementation uses lazy imports and avoids heavy metpy dependencies
    for simple potential temperature calculations.

    Parameters
    ----------
    temperature : array-like
        Temperature values in Kelvin.
    pressure : array-like
        Pressure values in hPa.
    reference_pressure : float, optional
        Reference pressure in hPa, default is 1000.0.

    Returns
    -------
    array-like
        Potential temperature values in Kelvin.

    Notes
    -----
    Uses the standard formula: theta = T * (P0/P)^(R/cp)
    where R/cp = 0.286 for dry air
    """
    R_over_cp = 0.286  # R/cp for dry air
    potential_temp = temperature * (reference_pressure / pressure) ** R_over_cp

    if hasattr(temperature, "attrs"):
        if isinstance(potential_temp, np.ndarray):
            return xr.DataArray(
                potential_temp,
                attrs={"units": "K", "long_name": "Potential Temperature"},
            )
        else:
            potential_temp.attrs = {"units": "K", "long_name": "Potential Temperature"}

    return potential_temp


def calculate_theta_se(
    temperature: np.ndarray | xr.DataArray,
    pressure: np.ndarray | xr.DataArray,
    mixing_ratio: np.ndarray | xr.DataArray,
    dewpoint: np.ndarray | xr.DataArray,
) -> np.ndarray | xr.DataArray:
    """
    Calculate Pseudo-equivalent potential temperature (theta-se)

    the fomula is θ_se = T * (1000 / (p - e)) ** (Ra / cpd) * exp(L * r / (cpd * Tc))
    from http://stream1.cmatc.cn/cmatcvod/12/tqx/second_content.html
    Parameters
    ----------
    temperature : array-like
        Temperature in Kelvin.
    pressure : array-like
        Pressure in hPa.
    mixing_ratio : array-like
        Water vapor mixing ratio in kg/kg.
    dewpoint : array-like
        Dewpoint temperature in Celsius.

    Returns
    -------
    array-like
        Pseudo-Equivalent potential temperature in Kelvin.

    Notes
    -----
    This function uses MetPy's `vapor_pressure` and `lcl` functions internally.
    """
    # Lazy imports
    mpcalc = _get_metpy_calc()
    units = _get_metpy_units()

    # Extract values if xarray
    is_xarray = hasattr(temperature, "attrs")
    if is_xarray:
        temp_values = temperature.values
        pres_values = pressure.values
        mixr_values = mixing_ratio.values
        dewp_values = dewpoint.values
    else:
        temp_values = temperature
        pres_values = pressure
        mixr_values = mixing_ratio
        dewp_values = dewpoint

    # Convert units
    p = pres_values * units.hPa
    T = temp_values * units.kelvin
    r = mixr_values * units("kg/kg")
    td = dewp_values * units.degC

    # Convert mixing ratio to g/kg for vapor_pressure
    r_gkg = r.to("g/kg")

    # Calculate vapor pressure
    e = mpcalc.vapor_pressure(p, r_gkg)

    # Calculate LCL temperature
    _, T_lcl = mpcalc.lcl(p, T, td)

    # Convert LCL temperature to Kelvin
    T_lcl_K = T_lcl.to("kelvin").magnitude

    # Constants
    Rd = 287.0  # J/kg/K
    cp_d = 1004.0  # J/kg/K
    L = 2.5e6  # J/kg

    # Dry air pressure
    p_dry = p - e

    # Theta_e calculation
    theta_e_part = temp_values * (1000.0 / p_dry) ** (Rd / cp_d)
    latent_part = np.exp((L * mixr_values) / (cp_d * T_lcl_K))
    theta_se = theta_e_part * latent_part

    # Extract magnitude if result is Quantity
    if hasattr(theta_se, "magnitude"):
        theta_se = theta_se.magnitude

    # Preserve xarray structure if input is xarray
    if is_xarray:
        return xr.DataArray(
            theta_se,
            dims=temperature.dims,
            coords=temperature.coords,
            attrs={
                "units": "K",
                "long_name": "Pseudo-Equivalent Potential Temperature",
            },
        )
    return theta_se
