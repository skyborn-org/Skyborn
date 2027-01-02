import numpy as np
import xarray as xr

# Lazy imports to avoid loading heavy dependencies at startup


def _get_metpy_calc():
    """Lazy import of metpy.calc to avoid startup overhead"""
    import metpy.calc as mpcalc

    return mpcalc


def _get_metpy_units():
    """Lazy import of metpy.units to avoid startup overhead"""
    from metpy.units import units

    return units


def _get_f_regression():
    """Lazy import of sklearn.feature_selection.f_regression"""
    from sklearn.feature_selection import f_regression

    return f_regression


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

    if n_samples <= 2:
        if n_samples == 2:
            dx = x_1d - np.mean(x_1d)
            ss_x = float(np.dot(dx, dx))
            if ss_x > 0.0:
                dy = y_2d - np.mean(y_2d, axis=0)
                slopes = (dx @ dy) / ss_x
            else:
                slopes = np.zeros(n_pts, dtype=np.float64)
        else:
            slopes = np.zeros(n_pts, dtype=np.float64)
        return slopes, np.full(n_pts, np.nan, dtype=np.float64)

    dx = x_1d - np.mean(x_1d)
    ss_x = float(np.dot(dx, dx))
    if ss_x == 0.0:
        return np.zeros(n_pts, dtype=np.float64), np.ones(n_pts, dtype=np.float64)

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


def linear_regression(
    data: np.ndarray | xr.DataArray, predictor: np.ndarray | xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform linear regression between a 3D data array and a predictor sequence.
    Handles both numpy arrays and xarray DataArrays with NaN handling.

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
    Tuple[np.ndarray, np.ndarray]
        A tuple containing:
        - regression_coefficients: The slope of the regression line with shape (dim1, dim2)
        - p_values: The p-values of the regression with shape (dim1, dim2)

    Raises
    ------
    ValueError
        If the number of samples in data doesn't match the length of the predictor.
    """
    # Extract numpy arrays regardless of input type without mutating caller buffers
    data_arr = np.asarray(getattr(data, "values", data), dtype=np.float64)
    predictor_arr = np.asarray(
        getattr(predictor, "values", predictor), dtype=np.float64
    )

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
    pred_work = (
        np.where(nan_mask_predictor, 0.0, predictor_arr)
        if np.any(nan_mask_predictor)
        else predictor_arr
    )

    nan_mask_data = np.isnan(data_arr)
    if np.any(nan_mask_data):
        valid_gridpoints = ~np.any(nan_mask_data, axis=0)
        regression_coef = np.full((dim1, dim2), np.nan, dtype=np.float64)
        p_values = np.full((dim1, dim2), np.nan, dtype=np.float64)
        if np.any(valid_gridpoints):
            data_valid = data_arr.reshape((n_samples, dim1 * dim2))[
                :, valid_gridpoints.ravel()
            ]
            slopes_valid, p_valid = _ols_1d_batch(data_valid, pred_work)
            regression_coef[valid_gridpoints] = slopes_valid
            p_values[valid_gridpoints] = p_valid
        return regression_coef, p_values

    data_flat = data_arr.reshape((n_samples, dim1 * dim2))
    slopes_flat, p_flat = _ols_1d_batch(data_flat, pred_work)
    return slopes_flat.reshape((dim1, dim2)), p_flat.reshape((dim1, dim2))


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


def spatial_correlation(
    data: np.ndarray | xr.DataArray, predictor: np.ndarray | xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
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
    Tuple[np.ndarray, np.ndarray]
        A tuple containing:
        - correlation_coefficients: Pearson correlation coefficients with shape (lat, lon)
        - p_values: The p-values of the correlations with shape (lat, lon)

    Raises
    ------
    ValueError
        If the time dimension of data doesn't match the length of the predictor.
    """
    # Extract numpy arrays regardless of input type
    data = getattr(data, "values", data)
    predictor = getattr(predictor, "values", predictor)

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
        if n_time < 3 and np.any(np.isnan(data)):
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
                    ((x[lon] + 180) % 360 - 180)
                    if not center_on_180
                    else (x[lon] % 360)
                )
            )
        }
    ).sortby(lon, ascending=True)


def pearson_correlation(
    x: np.ndarray | xr.DataArray, y: np.ndarray | xr.DataArray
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
    x = getattr(x, "values", x)
    y = getattr(y, "values", y)
    return np.corrcoef(x.flatten(), y.flatten())[0, 1]


def spearman_correlation(
    x: np.ndarray | xr.DataArray, y: np.ndarray | xr.DataArray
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

    x = getattr(x, "values", x)
    y = getattr(y, "values", y)
    correlation, _ = spearmanr(x.flatten(), y.flatten())
    return correlation


def kendall_correlation(
    x: np.ndarray | xr.DataArray, y: np.ndarray | xr.DataArray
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

    x = getattr(x, "values", x)
    y = getattr(y, "values", y)
    correlation, _ = kendalltau(x.flatten(), y.flatten())
    return correlation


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
