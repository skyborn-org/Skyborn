import numpy as np

__all__ = [
    "calculate_gradient",
    "calculate_meridional_gradient",
    "calculate_zonal_gradient",
    "calculate_vertical_gradient",
    "EARTH_RADIUS",
]

EARTH_RADIUS = 6371e3  # Earth's mean radius (m)


def calculate_gradient(
    field: np.ndarray,
    coordinates: np.ndarray,
    axis: int = -1,
    radius: float | None = None,
) -> np.ndarray:
    """Calculate gradient of an arbitrary dimensional array along specified coordinates

    Args:
        field: Data field for gradient calculation, can be any dimensional array, e.g., (time, level, lat, lon)
        coordinates: Coordinate array along which to calculate the gradient, such as latitude or longitude values
        axis: Specifies the dimensional axis for gradient calculation, defaults to the last dimension (-1)
        radius: Earth radius, default is None. If provided, coordinates are treated as latitude in degrees
                and converted to distance in meters. If None, coordinates are used directly.

    Returns:
        Gradient field with the same shape as the input field
    """
    field = np.asarray(field)
    coordinates = np.asarray(coordinates, dtype=float)

    # Check if input data dimensions match (also validates axis bounds via IndexError)
    if coordinates.size != field.shape[axis]:
        raise ValueError(
            f"Coordinate array size ({coordinates.size}) does not match field size ({field.shape[axis]}) on the specified axis"
        )

    axis = axis % field.ndim

    # If radius is provided, treat coordinates as degrees and convert to meters
    if radius is not None:
        distances = coordinates * (np.pi / 180.0 * radius)
    else:
        distances = coordinates

    # Create output array with the same shape as input
    gradient = np.zeros_like(field, dtype=float)

    # Handle edge case: single point (no gradient can be computed)
    n = field.shape[axis]
    if n < 2:
        return gradient

    ndim = field.ndim

    # Forward difference for left boundary
    sl_0: list[slice | int] = [slice(None)] * ndim
    sl_0[axis] = 0
    sl_1: list[slice | int] = [slice(None)] * ndim
    sl_1[axis] = 1
    gradient[tuple(sl_0)] = (field[tuple(sl_1)] - field[tuple(sl_0)]) / (
        distances[1] - distances[0]
    )

    # Backward difference for right boundary
    sl_m1: list[slice | int] = [slice(None)] * ndim
    sl_m1[axis] = -1
    sl_m2: list[slice | int] = [slice(None)] * ndim
    sl_m2[axis] = -2
    gradient[tuple(sl_m1)] = (field[tuple(sl_m1)] - field[tuple(sl_m2)]) / (
        distances[-1] - distances[-2]
    )

    if n > 2:
        sl_prev = [slice(None)] * ndim
        sl_prev[axis] = slice(0, n - 2)
        sl_curr = [slice(None)] * ndim
        sl_curr[axis] = slice(1, n - 1)
        sl_next = [slice(None)] * ndim
        sl_next[axis] = slice(2, n)

        dx = np.diff(distances)
        if np.allclose(dx, dx[0]):
            inv_2h = 1.0 / (2.0 * dx[0])
            gradient[tuple(sl_curr)] = (
                field[tuple(sl_next)] - field[tuple(sl_prev)]
            ) * inv_2h
        else:
            bshape = [1] * ndim
            bshape[axis] = n - 2
            h1 = dx[:-1].reshape(bshape)
            h2 = dx[1:].reshape(bshape)
            h_sum = h1 + h2
            gradient[tuple(sl_curr)] = (
                (-h2 / (h1 * h_sum)) * field[tuple(sl_prev)]
                + ((h2 - h1) / (h1 * h2)) * field[tuple(sl_curr)]
                + (h1 / (h2 * h_sum)) * field[tuple(sl_next)]
            )

    return gradient


def calculate_meridional_gradient(
    field: np.ndarray,
    latitudes: np.ndarray,
    lat_axis: int = -2,
    radius: float = 6371000.0,
) -> np.ndarray:
    """Calculate meridional gradient (gradient along latitude direction).

    Args:
        field: Data field for gradient calculation, typically with shape ``(..., lat, lon)``
        latitudes: Latitude array (degrees)
        lat_axis: Specifies the axis for latitude, defaults to the second-to-last dimension (-2)
            to match ``calculate_zonal_gradient`` and ``calculate_vertical_gradient``.
            For 1D latitude profiles or ``(..., lon, lat)`` layouts, pass ``lat_axis`` explicitly
            (e.g., ``lat_axis=0`` for 1D arrays).
        radius: Earth radius, default is 6371000.0 meters

    Returns:
        Meridional gradient field

    Raises:
        ValueError: If ``lat_axis`` is out of bounds for ``field.ndim`` (including passing a 1D
            array without specifying ``lat_axis=0``), or if ``latitudes.size`` does not match
            ``field.shape[lat_axis]``.

    Notes:
        Breaking change: the default ``lat_axis`` changed from ``-1`` to ``-2`` so that
        standard ``(..., lat, lon)`` grids differentiate along latitude by default. Callers
        passing 1D or ``(..., lon, lat)`` arrays must specify ``lat_axis`` explicitly.
    """
    field_arr = np.asarray(field)
    if field_arr.ndim == 1 and lat_axis == -2:
        raise ValueError(
            "lat_axis=-2 is out of bounds for a 1D field; pass lat_axis=0 explicitly "
            "for 1D latitude profiles."
        )
    if lat_axis < -field_arr.ndim or lat_axis >= field_arr.ndim:
        raise ValueError(
            f"lat_axis={lat_axis} is out of bounds for field with {field_arr.ndim} dimensions."
        )
    return calculate_gradient(field_arr, latitudes, axis=lat_axis, radius=radius)


def calculate_vertical_gradient(
    field: np.ndarray, pressure: np.ndarray, pressure_axis: int = -3
) -> np.ndarray:
    """Calculate vertical gradient (gradient along pressure direction)

    Args:
        field: Data field for gradient calculation
        pressure: Pressure array (Pa), must be monotonically decreasing
        pressure_axis: Specifies the axis for pressure, defaults to the third-to-last dimension (-3)

    Returns:
        Vertical gradient field
    """
    return calculate_gradient(field, pressure, axis=pressure_axis, radius=None)


def calculate_zonal_gradient(
    field: np.ndarray,
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    lon_axis: int = -1,
    lat_axis: int = -2,
    radius: float = 6371000.0,
) -> np.ndarray:
    """Calculate zonal gradient (gradient along longitude direction)

    Args:
        field: Data field for gradient calculation, can be any dimensional array
        longitudes: Longitude array (degrees)
        latitudes: Latitude array (degrees), used to calculate actual distance between longitudes at different latitudes
        lon_axis: Specifies the axis for longitude, defaults to the last dimension (-1)
        lat_axis: Specifies the axis for latitude, defaults to the second-to-last dimension (-2)
        radius: Earth radius, default is 6371000.0 meters

    Returns:
        Zonal gradient field
    """
    field = np.asarray(field)
    longitudes = np.asarray(longitudes, dtype=float)
    latitudes = np.asarray(latitudes, dtype=float)

    if latitudes.size != field.shape[lat_axis]:
        raise ValueError(
            f"Latitude array size ({latitudes.size}) does not match field size ({field.shape[lat_axis]}) on the specified axis"
        )

    grad_lon = calculate_gradient(field, longitudes, axis=lon_axis, radius=radius)

    cos_lat = np.cos(np.radians(latitudes))
    # Guard geographic poles (|cos(lat)| ~ 0) so finite noisy grids stay finite.
    inv_cos = np.where(np.abs(cos_lat) > 1e-12, 1.0 / cos_lat, 0.0)
    bshape = [1] * field.ndim
    bshape[lat_axis] = latitudes.size
    return np.asarray(grad_lon * inv_cos.reshape(bshape))
