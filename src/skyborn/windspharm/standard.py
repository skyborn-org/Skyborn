"""
Spherical harmonic vector wind computations.

This module provides the main VectorWind class for analyzing atmospheric wind fields
using spherical harmonic transforms. It enables calculation of vorticity, divergence,
streamfunction, velocity potential, and other dynamical quantities.
"""

from __future__ import annotations

import inspect
import math
from abc import ABCMeta
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from skyborn._xarray_dispatch import (
    any_xarray_dataarray,
    is_real_scalar,
    load_xarray_attr,
    validate_all_xarray_dataarrays,
)
from skyborn.spharm import Spharmt, gaussian_lats_wts

__all__ = ["VectorWind"]

# Type aliases for better readability
ArrayLike = np.ndarray | np.ma.MaskedArray
GridType = Literal["regular", "gaussian"]
LegFunc = Literal["stored", "computed"]
LatOrderMode = Literal["north_to_south", "south_to_north", "N2S", "S2N", "auto"]
MissingPolicy = Literal["ignore", "error", "fill"]

_VECTORWIND_TAIL_PARAMS: tuple[str, ...] = (
    "precision",
    "missing_policy",
    "gridfill_kwargs",
    "lat_order",
    "max_ntrunc",
)


def _bind_positional_params(
    func_name: str,
    names: tuple[str, ...],
    values: tuple[Any, ...],
    resolved: dict[str, Any],
) -> None:
    """Bind positional values into ``resolved``, rejecting duplicate kwargs."""
    for name, value in zip(names, values):
        if name in resolved:
            raise TypeError(
                f"{func_name}() got multiple values for argument {name!r}"
            )
        resolved[name] = value


def _resolve_xarray_vectorwind_args(
    extra_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Reconcile standard vs xarray positional argument order for ``VectorWind``.

    ``standard.VectorWind`` orders the first three optional parameters as
    ``(gridtype, rsphere, legfunc)``, whereas ``xarray.VectorWind`` orders them
    as ``(rsphere, legfunc, gridtype)``. Disambiguate positional calls by type
    so callers using either convention do not silently misbind arguments.
    """
    if len(extra_args) > 3 + len(_VECTORWIND_TAIL_PARAMS):
        raise TypeError(
            f"VectorWind() takes at most 10 positional arguments "
            f"({len(extra_args) + 2} given)"
        )

    resolved: dict[str, Any] = dict(kwargs)
    head = extra_args[:3]
    tail = extra_args[3:]

    if head:
        first = head[0]
        if is_real_scalar(first):
            _bind_positional_params(
                "VectorWind", ("rsphere", "legfunc", "gridtype"), head, resolved
            )
        elif first is None or (
            isinstance(first, str) and first.lower() in ("regular", "gaussian")
        ):
            if len(head) >= 2 and not is_real_scalar(head[1]):
                raise TypeError(
                    f"VectorWind() expected numeric 'rsphere' after gridtype "
                    f"{first!r}, got {head[1]!r}; pass keyword arguments to "
                    "disambiguate."
                )
            _bind_positional_params(
                "VectorWind", ("gridtype", "rsphere", "legfunc"), head, resolved
            )
        else:
            raise TypeError(
                f"Ambiguous or invalid positional argument {first!r} for "
                "xarray.DataArray VectorWind(): pass 'gridtype' ('regular' or "
                "'gaussian'), 'rsphere' (float), and 'legfunc' ('stored' or "
                "'computed') as keyword arguments."
            )

    if tail:
        _bind_positional_params(
            "VectorWind", _VECTORWIND_TAIL_PARAMS, tail, resolved
        )

    return resolved


class _VectorWindMeta(ABCMeta):
    """Dispatch ``VectorWind(u_da, v_da, ...)`` to ``xarray.VectorWind``."""

    if not TYPE_CHECKING:

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            if cls is VectorWind:
                has_u_pos = len(args) >= 1
                has_v_pos = len(args) >= 2
                u_val = args[0] if has_u_pos else kwargs.get("u")
                v_val = args[1] if has_v_pos else kwargs.get("v")
                if any_xarray_dataarray(u_val, v_val):
                    remaining_kwargs = dict(kwargs)
                    if has_u_pos:
                        if "u" in remaining_kwargs:
                            raise TypeError(
                                "VectorWind() got multiple values for argument 'u'"
                            )
                    elif "u" in remaining_kwargs:
                        remaining_kwargs.pop("u")
                    else:
                        raise TypeError(
                            "VectorWind() missing 1 required positional argument: 'u'"
                        )
                    if has_v_pos:
                        if "v" in remaining_kwargs:
                            raise TypeError(
                                "VectorWind() got multiple values for argument 'v'"
                            )
                    elif "v" in remaining_kwargs:
                        remaining_kwargs.pop("v")
                    else:
                        raise TypeError(
                            "VectorWind() missing 1 required positional argument: 'v'"
                        )

                    validate_all_xarray_dataarrays(
                        "VectorWind", {"u": u_val, "v": v_val}
                    )
                    resolved_kwargs = _resolve_xarray_vectorwind_args(
                        args[2:], remaining_kwargs
                    )
                    xr_cls = load_xarray_attr("skyborn.windspharm", "VectorWind")
                    return xr_cls(u_val, v_val, **resolved_kwargs)
            return super().__call__(*args, **kwargs)


class VectorWind(metaclass=_VectorWindMeta):
    """
    Vector wind analysis using spherical harmonic transforms.

    This class provides methods for analyzing atmospheric wind fields through
    spherical harmonic decomposition. It can compute vorticity, divergence,
    streamfunction, velocity potential, and perform Helmholtz decomposition.

    Parameters
    ----------
    u : array_like
        Zonal wind component. Shape should be (nlat, nlon) or
        (nlat, nlon, *extra_dims), where nlat is latitude points and nlon is
        longitude points. Latitude dimension should be north-to-south.
        This follows the underlying SPHEREPACK convention that the first
        latitude row is the northernmost point and latitude indices increase
        southward.
    v : array_like
        Meridional wind component. Must have same shape as u.
    gridtype : {'regular', 'gaussian'}, default 'regular'
        Type of input grid:
        - 'regular': evenly-spaced lat/lon grid
        - 'gaussian': Gaussian latitude grid
    rsphere : float, default 6.3712e6
        Earth radius in meters for spherical harmonic computations.
    legfunc : {'stored', 'computed'}, default 'stored'
        Legendre function computation method:
        - 'stored': precompute and store (faster, more memory)
        - 'computed': compute on-the-fly (slower, less memory)
    precision : {'auto', 'single', 'double'}, default 'auto'
        Public output precision mode. 'auto' preserves the promoted input
        floating precision, 'single' returns float32/complex64 outputs, and
        'double' returns float64/complex128 outputs.
    missing_policy : {'ignore', 'error', 'fill'}, optional
        Policy for handling missing or non-finite values in input winds.
        When omitted (``None``), finiteness is validated at initialization.
    gridfill_kwargs : Mapping[str, Any], optional
        Additional keyword arguments forwarded to :func:`skyborn.gridfill.gridfill`
        when ``missing_policy='fill'``.
    lat_order : {'auto', 'north_to_south', 'south_to_north', 'N2S', 'S2N'}, default 'auto'
        Latitude ordering of the input grid (``'N2S'``/``'north_to_south'``,
        ``'S2N'``/``'south_to_north'``, or ``'auto'``).
    max_ntrunc : int, optional
        Optional maximum spectral truncation wavenumber supported by the
        underlying transform (``0 <= max_ntrunc <= nlat - 1``).

    Attributes
    ----------
    u : ndarray
        Zonal wind component
    v : ndarray
        Meridional wind component
    gridtype : str
        Grid type used
    rsphere : float
        Sphere radius in meters used by the underlying transform
    legfunc : str
        Legendre function handling mode used by the underlying transform
    precision : str
        Public output precision mode
    s : Spharmt
        Spherical harmonic transform object

    Examples
    --------
    >>> import numpy as np
    >>> from skyborn.windspharm import VectorWind
    >>>
    >>> # Create sample wind field
    >>> nlat, nlon = 73, 144
    >>> u = np.random.randn(nlat, nlon)
    >>> v = np.random.randn(nlat, nlon)
    >>>
    >>> # Initialize VectorWind
    >>> vw = VectorWind(u, v, gridtype='gaussian')
    >>>
    >>> # Calculate dynamical quantities
    >>> vorticity = vw.vorticity()
    >>> divergence = vw.divergence()
    >>> streamfunction = vw.streamfunction()
    >>> velocity_potential = vw.velocitypotential()

    Notes
    -----
    The NumPy ``standard.VectorWind`` interface does not automatically reorder
    latitude. If your data is south-to-north, reverse it first or use
    :func:`skyborn.windspharm.tools.order_latdim`. The xarray interface handles
    this reordering automatically.
    """

    def __init__(
        self,
        u: ArrayLike,
        v: ArrayLike,
        gridtype: GridType = "regular",
        rsphere: float = 6.3712e6,
        legfunc: LegFunc = "stored",
        precision: Literal["auto", "single", "double"] = "auto",
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        lat_order: LatOrderMode = "auto",
        max_ntrunc: int | None = None,
    ) -> None:
        """
        Initialize VectorWind instance with comprehensive data validation.

        This method performs thorough validation of input wind components including
        checks for missing values, infinite values, shape compatibility, and
        dimensional requirements.

        Args:
            u: Zonal wind component with latitude on axis 0 and longitude on
                axis 1.
            v: Meridional wind component with the same shape as ``u``.
            gridtype: Grid type - ``"regular"`` or ``"gaussian"``.
            rsphere: Sphere radius in meters.
            legfunc: Legendre function handling mode - ``"stored"`` or
                ``"computed"``.
            precision: Public output precision mode. ``"auto"`` preserves the
                promoted input floating precision, ``"single"`` returns
                float32 outputs, and ``"double"`` returns float64 outputs.
            missing_policy: Optional missing/non-finite handling policy passed
                to ``Spharmt`` (``"error"``, ``"fill"``, or ``"ignore"``).
                When omitted (``None``), ``VectorWind`` validates finiteness
                once at construction time and configures ``Spharmt`` with
                ``missing_policy="ignore"``.
            gridfill_kwargs: Optional keyword arguments forwarded to
                ``Spharmt`` when ``missing_policy="fill"``.
            lat_order: Latitude ordering mode forwarded to ``Spharmt``.
            max_ntrunc: Optional maximum spectral truncation degree forwarded
                to ``Spharmt`` (``0 <= max_ntrunc <= nlat - 1``).

        Raises:
            ValueError: If the input arrays fail shape, dimensional, or finite
                value validation.
        """
        # Step 1: Handle masked arrays and create copies
        self._output_dtype = self._infer_output_dtype(u, v)
        self._precision = Spharmt._validate_precision(precision)
        self.u = self._process_input_array(u, "u")
        self.v = self._process_input_array(v, "v")

        # Step 2: Comprehensive data validation
        if missing_policy in (None, "error"):
            self._validate_input_data()

        # Step 3: Validate dimensions and shapes
        self._validate_dimensions()

        # Step 4: Initialize spherical harmonic transform
        nlat, nlon = self.u.shape[0], self.u.shape[1]
        self._initialize_spharmt(
            nlon,
            nlat,
            gridtype,
            rsphere,
            legfunc,
            precision,
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
            lat_order=lat_order,
            max_ntrunc=max_ntrunc,
        )
        self._setup_cached_arrays()

        # Step 5: Create method aliases for backward compatibility
        self._setup_method_aliases()

    @classmethod
    def _from_c_order_input(
        cls,
        u_c: ArrayLike,
        v_c: ArrayLike,
        gridtype: GridType = "regular",
        rsphere: float = 6.3712e6,
        legfunc: LegFunc = "stored",
        precision: Literal["auto", "single", "double"] = "auto",
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        lat_order: LatOrderMode = "auto",
        max_ntrunc: int | None = None,
    ) -> "VectorWind":
        """Create an instance from C-order ``(*extra_dims, nlat, nlon)`` arrays."""
        self = cls.__new__(cls)
        self._output_dtype = self._infer_output_dtype(u_c, v_c)
        self._precision = Spharmt._validate_precision(precision)
        u_arr = self._process_input_array(u_c, "u", copy=False)
        v_arr = self._process_input_array(v_c, "v", copy=False)
        if u_arr.shape != v_arr.shape:
            raise ValueError(
                f"Wind components must have identical shapes. "
                f"Got u: {u_arr.shape}, v: {v_arr.shape}"
            )
        if u_arr.ndim < 2:
            raise ValueError(
                f"Wind components must be at least 2D arrays. "
                f"Got {u_arr.ndim}D arrays with shape {u_arr.shape}."
            )
        nlat, nlon = u_arr.shape[-2], u_arr.shape[-1]
        if nlat < 3 or nlon < 4:
            raise ValueError(
                f"Grid too small for spherical harmonic analysis. "
                f"Got (nlat={nlat}, nlon={nlon}). "
                f"Minimum requirements: nlat ≥ 3, nlon ≥ 4"
            )
        if missing_policy in (None, "error"):
            self._validate_finite_arrays(u_arr, v_arr)

        if u_arr.ndim == 2:
            self.u = u_arr
            self.v = v_arr
            extra_shape: tuple[int, ...] = ()
            u_3d = np.ascontiguousarray(u_arr)
            v_3d = np.ascontiguousarray(v_arr)
        else:
            # Expose legacy (nlat, nlon, *extra_dims) views with zero copy.
            self.u = np.moveaxis(u_arr, (-2, -1), (0, 1))
            self.v = np.moveaxis(v_arr, (-2, -1), (0, 1))
            extra_shape = tuple(u_arr.shape[:-2])
            nt = math.prod(extra_shape)
            u_3d = (
                u_arr.reshape(nt, nlat, nlon)
                if u_arr.flags.c_contiguous
                else np.ascontiguousarray(u_arr).reshape(nt, nlat, nlon)
            )
            v_3d = (
                v_arr.reshape(nt, nlat, nlon)
                if v_arr.flags.c_contiguous
                else np.ascontiguousarray(v_arr).reshape(nt, nlat, nlon)
            )

        self._initialize_spharmt(
            nlon,
            nlat,
            gridtype,
            rsphere,
            legfunc,
            precision,
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
            lat_order=lat_order,
            max_ntrunc=max_ntrunc,
        )
        self._setup_cached_arrays()
        self._c_uv_cache = (u_3d, v_3d, extra_shape)
        self._setup_method_aliases()
        return self

    # ------------------------------------------------------------------
    # Input processing, dtype handling, and validation
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_output_dtype(*arrays: ArrayLike) -> np.dtype:
        """Return the public output dtype for floating inputs."""
        output_dtype = None
        for arr in arrays:
            dtype = np.dtype(np.asarray(arr).dtype)
            if np.issubdtype(dtype, np.floating):
                public_dtype = dtype
            else:
                public_dtype = np.dtype(np.float64)
            output_dtype = (
                public_dtype
                if output_dtype is None
                else np.result_type(output_dtype, public_dtype)
            )
        return np.dtype(np.float64 if output_dtype is None else output_dtype)

    def _restore_output_dtype(
        self, data: np.ndarray, output_dtype: np.dtype | None = None
    ) -> np.ndarray:
        """Cast grid-space public outputs back to the input precision."""
        array = np.asarray(data)
        precision = getattr(self, "_precision", "auto")
        target_dtype: np.dtype[Any]
        if precision == "double":
            target_dtype = np.dtype(np.float64)
        elif precision == "single":
            target_dtype = np.dtype(np.float32)
        else:
            target_dtype = (
                self._output_dtype if output_dtype is None else np.dtype(output_dtype)
            )
        if array.dtype == target_dtype:
            return array
        return array.astype(target_dtype, copy=False)

    def _process_input_array(
        self, arr: ArrayLike, name: str, copy: bool = True
    ) -> np.ndarray:
        """
        Process input array handling masked arrays and creating copies.

        Parameters
        ----------
        arr : array_like
            Input array (u or v wind component)
        name : str
            Name of the array ('u' or 'v') for error messages

        Returns
        -------
        ndarray
            Processed numpy array
        """
        try:
            # Handle masked arrays
            if hasattr(arr, "filled"):
                masked = np.ma.asarray(arr)
                dtype = masked.dtype
                if not np.issubdtype(dtype, np.floating):
                    dtype = np.dtype(np.float64)
                processed = np.ma.asarray(masked, dtype=dtype).filled(fill_value=np.nan)
                if copy:
                    processed = processed.copy()
            else:
                raw = np.asarray(arr)
                dtype = np.dtype(raw.dtype)
                if not np.issubdtype(dtype, np.floating):
                    dtype = np.dtype(np.float64)
                processed = np.asarray(raw, dtype=dtype)
                if copy:
                    processed = processed.copy()
        except (ValueError, TypeError) as e:
            raise ValueError(f"Cannot convert {name} to numpy array: {e}")

        return processed

    def _validate_input_data(self) -> None:
        """
        Comprehensive validation of input wind data.

        Checks for:
        - Missing values (NaN)
        - Infinite values (±inf)
        - Shape compatibility
        - Data type compatibility
        """
        self._validate_finite_arrays(self.u, self.v)

    def _validate_finite_arrays(self, u_arr: np.ndarray, v_arr: np.ndarray) -> None:
        """Validate that both wind component arrays contain only finite values."""
        if not np.isfinite(u_arr).all() or not np.isfinite(v_arr).all():
            nan_locations, inf_locations = self._invalid_value_locations(u_arr, v_arr)

            if nan_locations:
                raise ValueError(
                    f"Input wind components contain missing values (NaN). "
                    f"Found in {', '.join(nan_locations)}. "
                    f"Please ensure all wind data is finite and valid."
                )

            raise ValueError(
                f"Input wind components contain infinite values. "
                f"Found in {', '.join(inf_locations)}. "
                f"Please ensure all wind data is finite."
            )

    def _invalid_value_locations(
        self,
        u_arr: np.ndarray | None = None,
        v_arr: np.ndarray | None = None,
    ) -> tuple[list[str], list[str]]:
        """Count NaN and infinite values after the fast finite check fails."""
        nan_locations: list[str] = []
        inf_locations: list[str] = []
        u_vals = self.u if u_arr is None else u_arr
        v_vals = self.v if v_arr is None else v_arr

        for name, values in (("u", u_vals), ("v", v_vals)):
            invalid = ~np.isfinite(values)
            invalid_count = int(invalid.sum())
            if not invalid_count:
                continue

            invalid_values = values[invalid]
            nan_count = int(np.isnan(invalid_values).sum())
            inf_count = invalid_count - nan_count
            if nan_count:
                nan_locations.append(f"{name}: {nan_count} NaN values")
            if inf_count:
                inf_locations.append(f"{name}: {inf_count} infinite values")

        return nan_locations, inf_locations

    def _validate_dimensions(self) -> None:
        """
        Validate array dimensions and shapes.
        """
        # Check shape compatibility
        if self.u.shape != self.v.shape:
            raise ValueError(
                f"Wind components must have identical shapes. "
                f"Got u: {self.u.shape}, v: {self.v.shape}"
            )

        # Check dimensionality
        if self.u.ndim < 2:
            raise ValueError(
                f"Wind components must be at least 2D arrays. "
                f"Got {self.u.ndim}D arrays with shape {self.u.shape}. "
                f"Expected shape: (nlat, nlon) or (nlat, nlon, *extra_dims)"
            )

        # Check minimum grid size
        nlat, nlon = self.u.shape[:2]
        if nlat < 3 or nlon < 4:
            raise ValueError(
                f"Grid too small for spherical harmonic analysis. "
                f"Got (nlat={nlat}, nlon={nlon}). "
                f"Minimum requirements: nlat ≥ 3, nlon ≥ 4"
            )

        # Check for reasonable grid sizes
        # if nlat > 10000 or nlon > 10000:
        #     import warnings

        #     warnings.warn(
        #         f"Very large grid detected (nlat={nlat}, nlon={nlon}). "
        #         f"This may require significant memory and computation time.",
        #         UserWarning,
        #     )

    # ------------------------------------------------------------------
    # Transform setup and small per-instance caches
    # ------------------------------------------------------------------

    def _initialize_spharmt(
        self,
        nlon: int,
        nlat: int,
        gridtype: str,
        rsphere: float,
        legfunc: str,
        precision: Literal["auto", "single", "double"] = "auto",
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        lat_order: LatOrderMode = "auto",
        max_ntrunc: int | None = None,
    ) -> None:
        """
        Initialize spherical harmonic transform object with validation.

        Parameters
        ----------
        nlon, nlat : int
            Grid dimensions
        gridtype : str
            Grid type
        rsphere : float
            Sphere radius
        legfunc : str
            Legendre function computation method
        """
        # Validate gridtype
        gridtype_lower = gridtype.lower()
        if gridtype_lower not in ("regular", "gaussian"):
            raise ValueError(
                f"Invalid grid type: '{gridtype}'. " f"Must be 'regular' or 'gaussian'"
            )

        # Validate rsphere
        if (
            isinstance(rsphere, (bool, np.bool_))
            or not isinstance(rsphere, (int, float, np.number))
            or not math.isfinite(float(rsphere))
            or float(rsphere) <= 0.0
        ):
            raise ValueError(
                f"Invalid sphere radius: {rsphere}. "
                f"Must be a finite positive number (in meters)"
            )

        # Validate legfunc
        if legfunc not in ("stored", "computed"):
            raise ValueError(
                f"Invalid legfunc option: '{legfunc}'. "
                f"Must be 'stored' or 'computed'"
            )

        # Store configuration
        self.gridtype = gridtype_lower
        self.rsphere = rsphere
        self.legfunc = legfunc
        spharm_missing_policy: MissingPolicy = (
            "ignore" if missing_policy is None else missing_policy
        )

        try:
            # When missing_policy is omitted, input finiteness is validated once at
            # VectorWind construction time so Spharmt can use the fast "ignore" path.
            self.s = Spharmt(
                nlon=nlon,
                nlat=nlat,
                gridtype=cast(GridType, self.gridtype),
                rsphere=rsphere,
                legfunc=cast(LegFunc, legfunc),
                precision=precision,
                lat_order=lat_order,
                missing_policy=spharm_missing_policy,
                gridfill_kwargs=gridfill_kwargs,
                max_ntrunc=max_ntrunc,
            )
        except Exception as e:
            # Provide more informative error messages
            if "invalid input dimensions" in str(e).lower():
                raise ValueError(
                    f"Invalid grid dimensions for {gridtype_lower} grid: "
                    f"(nlat={nlat}, nlon={nlon}). "
                    f"Please check grid size requirements for spherical harmonics."
                ) from e
            elif "spharm" in str(e).lower():
                raise ValueError(
                    f"Spherical harmonic initialization failed: {e}"
                ) from e
            else:
                raise ValueError(
                    f"Failed to initialize spherical harmonic transform: {e}"
                ) from e

    def _setup_method_aliases(self) -> None:
        """Set up method aliases for backward compatibility."""
        self.rotationalcomponent = self.nondivergentcomponent
        self.divergentcomponent = self.irrotationalcomponent

    def _setup_cached_arrays(self) -> None:
        """Initialize small per-instance caches for repeated wrapper work."""
        self._latitude_cache: dict[tuple[str, int, bool], np.ndarray] = {}
        self._coriolis_cache: dict[tuple[str, int, bool, float, str], np.ndarray] = {}
        self._planetary_vorticity_spec_cache: dict[
            tuple[str, int, int, bool, float, int], np.ndarray
        ] = {}
        self._spectral_cache: dict[
            tuple[str, int], np.ndarray | tuple[np.ndarray, np.ndarray]
        ] = {}
        self._c_uv_cache: tuple[np.ndarray, np.ndarray, tuple[int, ...]] | None = None

    def _is_south_to_north(self) -> bool:
        """Return whether the underlying transform uses south-to-north latitude order."""
        flag = getattr(self.s, "south_to_north", None)
        if flag is not None:
            return bool(flag)
        order = getattr(self.s, "lat_order", None)
        return isinstance(order, str) and order.lower() in {"south_to_north", "s2n"}

    def _latitude_values(self) -> np.ndarray:
        """Return latitude coordinates matching the underlying grid order."""
        south_to_north = self._is_south_to_north()
        key = (self.gridtype, self.s.nlat, south_to_north)
        cache: dict[tuple[str, int, bool], np.ndarray] | None = getattr(
            self, "_latitude_cache", None
        )
        if cache is None:
            cache = {}
            self._latitude_cache = cache

        lat = cache.get(key)
        if lat is not None:
            return lat

        nlat = self.s.nlat
        if self.gridtype == "gaussian":
            lat, _ = gaussian_lats_wts(nlat)
        elif nlat % 2:
            lat = np.linspace(90, -90, nlat)
        else:
            dlat = 180.0 / nlat
            lat = np.arange(90 - dlat / 2.0, -90, -dlat)

        result = np.asarray(lat)
        if south_to_north:
            result = np.ascontiguousarray(result[::-1])
        cache[key] = result
        return result

    def _coriolis_values(
        self, omega: float | None, dtype: np.dtype | None = None
    ) -> np.ndarray:
        """Return cached latitude-only Coriolis values."""
        if omega is None:
            omega = 7.292e-05

        try:
            omega_value = float(omega)
        except (TypeError, ValueError):
            raise ValueError(f"invalid value for omega: {omega!r}")

        south_to_north = self._is_south_to_north()
        output_dtype = self._output_dtype if dtype is None else np.dtype(dtype)
        key = (
            self.gridtype,
            self.s.nlat,
            south_to_north,
            omega_value,
            output_dtype.str,
        )
        cache: dict[tuple[str, int, bool, float, str], np.ndarray] | None = getattr(
            self, "_coriolis_cache", None
        )
        if cache is None:
            cache = {}
            self._coriolis_cache = cache

        coriolis = cache.get(key)
        if coriolis is not None:
            return coriolis

        coriolis_arr: np.ndarray = (
            2.0 * omega_value * np.sin(np.deg2rad(self._latitude_values()))
        ).astype(output_dtype, copy=False)
        cache[key] = coriolis_arr
        return coriolis_arr

    # ------------------------------------------------------------------
    # Internal numerical helpers. These avoid public dtype restoration
    # between intermediate steps in chained diagnostics.
    # ------------------------------------------------------------------

    def _planetary_vorticity(
        self,
        omega: float | None = None,
        materialize: bool = True,
        dtype: np.dtype | None = None,
    ) -> np.ndarray:
        """Return planetary vorticity before public dtype restore."""
        coriolis = self._coriolis_values(omega, dtype=dtype)
        return self._broadcast_planetaryvorticity(coriolis, materialize=materialize)

    def _broadcast_planetaryvorticity(
        self, coriolis: np.ndarray, materialize: bool
    ) -> np.ndarray:
        """Broadcast latitude-only Coriolis values to the wind field shape."""
        indices = [slice(None)] + [np.newaxis] * (len(self.u.shape) - 1)
        broadcast = np.broadcast_to(coriolis[tuple(indices)], self.u.shape)
        if materialize:
            return np.array(broadcast, copy=True)
        return broadcast

    def _planetary_vorticity_spec(
        self,
        truncation: int | None = None,
        omega: float | None = None,
        spectral_ndim: int = 0,
    ) -> np.ndarray:
        """Return cached planetary-vorticity spectrum, broadcast for reuse."""
        try:
            omega_value = 7.292e-05 if omega is None else float(omega)
        except (TypeError, ValueError):
            raise ValueError(f"invalid value for omega: {omega!r}")
        ntrunc = self.s._validate_ntrunc(
            truncation, getattr(self.s, "max_ntrunc", self.s.nlat - 1)
        )
        south_to_north = self._is_south_to_north()
        key = (
            self.gridtype,
            self.s.nlat,
            self.s.nlon,
            south_to_north,
            omega_value,
            ntrunc,
        )
        cache: dict[tuple[str, int, int, bool, float, int], np.ndarray] | None = (
            getattr(self, "_planetary_vorticity_spec_cache", None)
        )
        if cache is None:
            cache = {}
            self._planetary_vorticity_spec_cache = cache

        fspec: np.ndarray | None = cache.get(key)
        if fspec is None:
            coriolis = self._coriolis_values(omega_value, dtype=self._output_dtype)
            grid = np.broadcast_to(coriolis[:, np.newaxis], (self.s.nlat, self.s.nlon))
            computed: np.ndarray = self.s.grdtospec(grid, ntrunc=ntrunc)
            fspec = computed
            cache[key] = fspec

        if spectral_ndim <= 0:
            return fspec

        return fspec[(slice(None),) + (np.newaxis,) * spectral_ndim]

    def _gradient_components(
        self, chi: ArrayLike, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return vector gradient before public dtype restore."""
        try:
            chi = chi.filled(fill_value=np.nan) if hasattr(chi, "filled") else chi
        except AttributeError:
            pass

        chi_arr = np.asarray(chi)
        if not np.isfinite(chi_arr).all():
            if np.isnan(chi_arr).any():
                raise ValueError("chi cannot contain missing values")
            raise ValueError("chi cannot contain infinite values")

        try:
            chi_spec = self.s.grdtospec(chi_arr, ntrunc=truncation)
        except ValueError:
            raise ValueError("input field is not compatible")

        result: tuple[np.ndarray, np.ndarray] = self.s.getgrad(chi_spec)
        return result

    def _get_spectral_cache(
        self,
    ) -> dict[tuple[str, int], np.ndarray | tuple[np.ndarray, np.ndarray]]:
        """Return per-instance spectral cache, initializing lazily if needed."""
        cache = getattr(self, "_spectral_cache", None)
        if cache is None:
            cache = {}
            self._spectral_cache = cache
        return cache

    def _spectral_cache_key_trunc(self, truncation: int | None) -> int:
        """Normalize truncation for spectral cache lookup."""
        return (
            getattr(self.s, "max_ntrunc", self.s.nlat - 1)
            if truncation is None
            else int(truncation)
        )

    def _c_uv_inputs(self) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        """Return cached C-order ``(nt, nlat, nlon)`` (or 2D) wind arrays."""
        cache: tuple[np.ndarray, np.ndarray, tuple[int, ...]] | None = getattr(
            self, "_c_uv_cache", None
        )
        if cache is not None:
            return cache

        if self.u.ndim == 2:
            extra_shape: tuple[int, ...] = ()
            u_c = np.ascontiguousarray(self.u)
            v_c = np.ascontiguousarray(self.v)
        else:
            extra_shape = tuple(self.u.shape[2:])
            nt = math.prod(extra_shape)
            nlat, nlon = self.u.shape[0], self.u.shape[1]
            u_c = np.ascontiguousarray(
                np.moveaxis(self.u.reshape(nlat, nlon, nt), -1, 0)
            )
            v_c = np.ascontiguousarray(
                np.moveaxis(self.v.reshape(nlat, nlon, nt), -1, 0)
            )

        cache = (u_c, v_c, extra_shape)
        self._c_uv_cache = cache
        return cache

    @staticmethod
    def _c_to_legacy_grid(
        grid_c: np.ndarray, extra_shape: tuple[int, ...], nlat: int, nlon: int
    ) -> np.ndarray:
        """Convert C-order ``(nt, nlat, nlon)`` output back to ``(nlat, nlon, *extra)``."""
        if not extra_shape:
            return grid_c
        return np.moveaxis(grid_c, 0, -1).reshape((nlat, nlon) + extra_shape)

    @overload
    def _vector_analysis_spectral_c(
        self, truncation: int | None = None, component: None = None
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]: ...

    @overload
    def _vector_analysis_spectral_c(
        self, truncation: int | None = None, component: Literal["vrt", "div"] = ...
    ) -> tuple[np.ndarray, tuple[int, ...]]: ...

    def _vector_analysis_spectral_c(
        self, truncation: int | None = None, component: str | None = None
    ) -> (
        tuple[np.ndarray, tuple[int, ...]]
        | tuple[np.ndarray, np.ndarray, tuple[int, ...]]
    ):
        """Return C-order spectral coefficients with per-instance caching."""
        cache = self._get_spectral_cache()
        key_trunc = self._spectral_cache_key_trunc(truncation)

        if component is None:
            cached = cache.get(("vrtdiv", key_trunc))
            if cached is not None:
                _, _, extra_shape = self._c_uv_inputs()
                vrtspec, divspec = cast(tuple[np.ndarray, np.ndarray], cached)
                return vrtspec, divspec, extra_shape

            vrt_cached = cache.get(("vrt", key_trunc))
            div_cached = cache.get(("div", key_trunc))
            if vrt_cached is not None and div_cached is not None:
                _, _, extra_shape = self._c_uv_inputs()
                vrt_arr = cast(np.ndarray, vrt_cached)
                div_arr = cast(np.ndarray, div_cached)
                cache[("vrtdiv", key_trunc)] = (vrt_arr, div_arr)
                return vrt_arr, div_arr, extra_shape

            u_c, v_c, extra_shape = self._c_uv_inputs()
            vrtspec, divspec = self.s.getvrtdivspec(u_c, v_c, ntrunc=truncation)
            cache[("vrtdiv", key_trunc)] = (vrtspec, divspec)
            cache[("vrt", key_trunc)] = vrtspec
            cache[("div", key_trunc)] = divspec
            return vrtspec, divspec, extra_shape

        if component in ("vrt", "div"):
            cached_comp = cache.get((component, key_trunc))
            if cached_comp is not None:
                _, _, extra_shape = self._c_uv_inputs()
                return cast(np.ndarray, cached_comp), extra_shape

            full = cache.get(("vrtdiv", key_trunc))
            if full is not None:
                _, _, extra_shape = self._c_uv_inputs()
                full_pair = cast(tuple[np.ndarray, np.ndarray], full)
                spec = full_pair[0] if component == "vrt" else full_pair[1]
                cache[(component, key_trunc)] = spec
                return spec, extra_shape

            u_c, v_c, extra_shape = self._c_uv_inputs()
            if component == "vrt":
                spec = self.s.getvrtspec(u_c, v_c, ntrunc=truncation)
            else:
                spec = self.s.getdivspec(u_c, v_c, ntrunc=truncation)
            cache[(component, key_trunc)] = spec
            return spec, extra_shape

        raise ValueError(f"unsupported component: {component!r}")

    @overload
    def _vector_analysis_spectral(
        self, truncation: int | None = None, component: None = None
    ) -> tuple[np.ndarray, np.ndarray]: ...

    @overload
    def _vector_analysis_spectral(
        self, truncation: int | None = None, component: Literal["vrt", "div"] = ...
    ) -> np.ndarray: ...

    def _vector_analysis_spectral(
        self, truncation: int | None = None, component: str | None = None
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return vector-analysis spectra for wind-derived diagnostics."""
        if component is None:
            vrtdiv: tuple[np.ndarray, np.ndarray] = self.s.getvrtdivspec(
                self.u, self.v, ntrunc=truncation
            )
            return vrtdiv
        if component == "vrt":
            vrt: np.ndarray = self.s.getvrtspec(self.u, self.v, ntrunc=truncation)
            return vrt
        if component == "div":
            div: np.ndarray = self.s.getdivspec(self.u, self.v, ntrunc=truncation)
            return div
        raise ValueError(f"unsupported component: {component!r}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def grid_info(self) -> dict:
        """
        Get information about the grid configuration.

        Returns
        -------
        dict
            Dictionary containing grid information
        """
        nlat, nlon = self.u.shape[:2]
        return {
            "gridtype": self.gridtype,
            "nlat": nlat,
            "nlon": nlon,
            "shape": self.u.shape,
            "rsphere": self.rsphere,
            "legfunc": self.legfunc,
            "total_points": nlat * nlon,
        }

    def magnitude(self) -> np.ndarray:
        """
        Calculate wind speed (magnitude of vector wind).

        Returns
        -------
        ndarray
            Wind speed field computed as sqrt(u² + v²)

        Examples
        --------
        >>> wind_speed = vw.magnitude()
        """
        return self._restore_output_dtype(np.hypot(self.u, self.v))

    def _vrtdiv_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        vrtspec, divspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation
        )
        vrt, div = self.s._spectogrd_pair(vrtspec, divspec)
        return (
            self._restore_output_dtype(vrt),
            self._restore_output_dtype(div),
            extra_shape,
        )

    def vrtdiv(self, truncation: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate relative vorticity and horizontal divergence.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.
            If None, uses the default truncation based on grid resolution.

        Returns
        -------
        vorticity : ndarray
            Relative vorticity field
        divergence : ndarray
            Horizontal divergence field

        See Also
        --------
        vorticity : Calculate only vorticity
        divergence : Calculate only divergence

        Examples
        --------
        >>> vrt, div = vw.vrtdiv()
        >>> vrt_t13, div_t13 = vw.vrtdiv(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            vrtspec, divspec = self._vector_analysis_spectral(truncation=truncation)
            vrt, div = self.s._spectogrd_pair(vrtspec, divspec)
            return (
                self._restore_output_dtype(vrt),
                self._restore_output_dtype(div),
            )
        vrt_c, div_c, extra_shape = self._vrtdiv_c(truncation=truncation)
        nlat, nlon = self.s.nlat, self.s.nlon
        return (
            self._c_to_legacy_grid(vrt_c, extra_shape, nlat, nlon),
            self._c_to_legacy_grid(div_c, extra_shape, nlat, nlon),
        )

    def _vorticity_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        vrtspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation, component="vrt"
        )
        return self._restore_output_dtype(self.s.spectogrd(vrtspec)), extra_shape

    def vorticity(self, truncation: int | None = None) -> np.ndarray:
        """
        Calculate relative vorticity.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        ndarray
            Relative vorticity field (∇ × v)

        See Also
        --------
        vrtdiv : Calculate both vorticity and divergence
        absolutevorticity : Calculate absolute vorticity

        Examples
        --------
        >>> vrt = vw.vorticity()
        >>> vrt_t13 = vw.vorticity(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            return self._restore_output_dtype(
                self.s.spectogrd(
                    self._vector_analysis_spectral(
                        truncation=truncation, component="vrt"
                    )
                )
            )
        vrt_c, extra_shape = self._vorticity_c(truncation=truncation)
        return self._c_to_legacy_grid(vrt_c, extra_shape, self.s.nlat, self.s.nlon)

    def _divergence_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        divspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation, component="div"
        )
        return self._restore_output_dtype(self.s.spectogrd(divspec)), extra_shape

    def divergence(self, truncation: int | None = None) -> np.ndarray:
        """
        Calculate horizontal divergence.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        ndarray
            Horizontal divergence field (∇ · v)

        See Also
        --------
        vrtdiv : Calculate both vorticity and divergence

        Examples
        --------
        >>> div = vw.divergence()
        >>> div_t13 = vw.divergence(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            return self._restore_output_dtype(
                self.s.spectogrd(
                    self._vector_analysis_spectral(
                        truncation=truncation, component="div"
                    )
                )
            )
        div_c, extra_shape = self._divergence_c(truncation=truncation)
        return self._c_to_legacy_grid(div_c, extra_shape, self.s.nlat, self.s.nlon)

    def _planetaryvorticity_c(
        self, omega: float | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        coriolis = self._coriolis_values(omega, dtype=self._output_dtype)
        if self.u.ndim == 2:
            extra_shape: tuple[int, ...] = ()
            bc = np.broadcast_to(coriolis[:, np.newaxis], (self.s.nlat, self.s.nlon))
        else:
            extra_shape = tuple(self.u.shape[2:])
            nt = math.prod(extra_shape)
            bc = np.broadcast_to(
                coriolis[np.newaxis, :, np.newaxis], (nt, self.s.nlat, self.s.nlon)
            )
        return np.array(bc, copy=True), extra_shape

    def planetaryvorticity(self, omega: float | None = None) -> np.ndarray:
        """
        Calculate planetary vorticity (Coriolis parameter).

        Parameters
        ----------
        omega : float, optional
            Earth's angular velocity in rad/s. Default is 7.292e-5 s⁻¹.

        Returns
        -------
        ndarray
            Planetary vorticity field (2Ω sin φ)

        See Also
        --------
        absolutevorticity : Calculate absolute vorticity

        Examples
        --------
        >>> f = vw.planetaryvorticity()
        >>> f_custom = vw.planetaryvorticity(omega=7.2921150e-5)
        """
        return self._planetary_vorticity(
            omega=omega, materialize=True, dtype=self._output_dtype
        )

    def _absolutevorticity_c(
        self, omega: float | None = None, truncation: int | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        vrtspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation, component="vrt"
        )
        vrt = self.s.spectogrd(vrtspec)
        coriolis = self._coriolis_values(omega, dtype=self._output_dtype)
        f = (
            coriolis[:, np.newaxis]
            if not extra_shape
            else coriolis[np.newaxis, :, np.newaxis]
        )
        return self._restore_output_dtype(vrt + f), extra_shape

    def absolutevorticity(
        self, omega: float | None = None, truncation: int | None = None
    ) -> np.ndarray:
        """
        Calculate absolute vorticity (relative + planetary vorticity).

        Parameters
        ----------
        omega : float, optional
            Earth's angular velocity in rad/s. Default is 7.292e-5 s⁻¹.
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        ndarray
            Absolute vorticity field (ζ + f)

        See Also
        --------
        vorticity : Calculate relative vorticity
        planetaryvorticity : Calculate planetary vorticity

        Examples
        --------
        >>> abs_vrt = vw.absolutevorticity()
        >>> abs_vrt_t13 = vw.absolutevorticity(omega=7.2921150e-5, truncation=13)
        """
        if not hasattr(self.s, "_core"):
            vrt = self.s.spectogrd(
                self._vector_analysis_spectral(truncation=truncation, component="vrt")
            )
            return self._restore_output_dtype(
                vrt + self._planetary_vorticity(omega=omega, materialize=False)
            )
        avrt_c, extra_shape = self._absolutevorticity_c(
            omega=omega, truncation=truncation
        )
        return self._c_to_legacy_grid(avrt_c, extra_shape, self.s.nlat, self.s.nlon)

    def _sfvp_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        cache = self._get_spectral_cache()
        key_trunc = self._spectral_cache_key_trunc(truncation)
        cached = cache.get(("vrtdiv", key_trunc))
        if cached is not None:
            vrtspec, divspec = cast(tuple[np.ndarray, np.ndarray], cached)
            _, _, extra_shape = self._c_uv_inputs()
            psi, chi = self.s._spectogrd_pair(
                self.s._invlapspec(vrtspec, "sfvp"),
                self.s._invlapspec(divspec, "sfvp"),
            )
        else:
            getpsichi_fn = getattr(self.s, "getpsichi", None)
            if getpsichi_fn is not None:
                u_c, v_c, extra_shape = self._c_uv_inputs()
                psi, chi = getpsichi_fn(u_c, v_c, ntrunc=truncation)
            else:
                vrtspec, divspec, extra_shape = self._vector_analysis_spectral_c(
                    truncation=truncation
                )
                psi, chi = self.s._spectogrd_pair(
                    self.s._invlapspec(vrtspec, "sfvp"),
                    self.s._invlapspec(divspec, "sfvp"),
                )
        return (
            self._restore_output_dtype(psi),
            self._restore_output_dtype(chi),
            extra_shape,
        )

    def sfvp(self, truncation: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate streamfunction and velocity potential.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        streamfunction : ndarray
            Streamfunction field (ψ)
        velocity_potential : ndarray
            Velocity potential field (χ)

        See Also
        --------
        streamfunction : Calculate only streamfunction
        velocitypotential : Calculate only velocity potential

        Examples
        --------
        >>> psi, chi = vw.sfvp()
        >>> psi_t13, chi_t13 = vw.sfvp(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            vrtspec, divspec = self._vector_analysis_spectral(truncation=truncation)
            psi, chi = self.s._spectogrd_pair(
                self.s._invlapspec(vrtspec, "sfvp"),
                self.s._invlapspec(divspec, "sfvp"),
            )
            return self._restore_output_dtype(psi), self._restore_output_dtype(chi)
        psi_c, chi_c, extra_shape = self._sfvp_c(truncation=truncation)
        nlat, nlon = self.s.nlat, self.s.nlon
        return (
            self._c_to_legacy_grid(psi_c, extra_shape, nlat, nlon),
            self._c_to_legacy_grid(chi_c, extra_shape, nlat, nlon),
        )

    def _streamfunction_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        cache = self._get_spectral_cache()
        key_trunc = self._spectral_cache_key_trunc(truncation)
        cached = cache.get(("vrt", key_trunc))
        if cached is None and ("vrtdiv", key_trunc) in cache:
            cached = cast(tuple[np.ndarray, np.ndarray], cache[("vrtdiv", key_trunc)])[0]
        if cached is not None:
            _, _, extra_shape = self._c_uv_inputs()
            psi = self.s.spectogrd(
                self.s._invlapspec(cast(np.ndarray, cached), "streamfunction")
            )
        else:
            getpsi_fn = getattr(self.s, "getpsi", None)
            if getpsi_fn is not None:
                u_c, v_c, extra_shape = self._c_uv_inputs()
                psi = getpsi_fn(u_c, v_c, ntrunc=truncation)
            else:
                vrtspec, extra_shape = self._vector_analysis_spectral_c(
                    truncation=truncation, component="vrt"
                )
                psi = self.s.spectogrd(self.s._invlapspec(vrtspec, "streamfunction"))
        return self._restore_output_dtype(psi), extra_shape

    def streamfunction(self, truncation: int | None = None) -> np.ndarray:
        """
        Calculate streamfunction.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        ndarray
            Streamfunction field (ψ)

        See Also
        --------
        sfvp : Calculate both streamfunction and velocity potential

        Examples
        --------
        >>> psi = vw.streamfunction()
        >>> psi_t13 = vw.streamfunction(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            psi = self.s.spectogrd(
                self.s._invlapspec(
                    self._vector_analysis_spectral(
                        truncation=truncation, component="vrt"
                    ),
                    "streamfunction",
                )
            )
            return self._restore_output_dtype(psi)
        psi_c, extra_shape = self._streamfunction_c(truncation=truncation)
        return self._c_to_legacy_grid(psi_c, extra_shape, self.s.nlat, self.s.nlon)

    def _velocitypotential_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        cache = self._get_spectral_cache()
        key_trunc = self._spectral_cache_key_trunc(truncation)
        cached = cache.get(("div", key_trunc))
        if cached is None and ("vrtdiv", key_trunc) in cache:
            cached = cast(tuple[np.ndarray, np.ndarray], cache[("vrtdiv", key_trunc)])[1]
        if cached is not None:
            _, _, extra_shape = self._c_uv_inputs()
            chi = self.s.spectogrd(
                self.s._invlapspec(cast(np.ndarray, cached), "velocitypotential")
            )
        else:
            getchi_fn = getattr(self.s, "getchi", None)
            if getchi_fn is not None:
                u_c, v_c, extra_shape = self._c_uv_inputs()
                chi = getchi_fn(u_c, v_c, ntrunc=truncation)
            else:
                divspec, extra_shape = self._vector_analysis_spectral_c(
                    truncation=truncation, component="div"
                )
                chi = self.s.spectogrd(self.s._invlapspec(divspec, "velocitypotential"))
        return self._restore_output_dtype(chi), extra_shape

    def velocitypotential(self, truncation: int | None = None) -> np.ndarray:
        """
        Calculate velocity potential.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        ndarray
            Velocity potential field (χ)

        See Also
        --------
        sfvp : Calculate both streamfunction and velocity potential

        Examples
        --------
        >>> chi = vw.velocitypotential()
        >>> chi_t13 = vw.velocitypotential(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            chi = self.s.spectogrd(
                self.s._invlapspec(
                    self._vector_analysis_spectral(
                        truncation=truncation, component="div"
                    ),
                    "velocitypotential",
                )
            )
            return self._restore_output_dtype(chi)
        chi_c, extra_shape = self._velocitypotential_c(truncation=truncation)
        return self._c_to_legacy_grid(chi_c, extra_shape, self.s.nlat, self.s.nlon)

    def _helmholtz_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
        vrtspec, divspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation
        )
        psispec = self.s._invlapspec(vrtspec, "helmholtz")
        chispec = self.s._invlapspec(divspec, "helmholtz")
        getgrad_pair = getattr(self.s, "getgrad_pair", None)
        if getgrad_pair is not None:
            v_psi, u_psi, u_chi, v_chi = getgrad_pair(psispec, chispec)
        else:
            v_psi, u_psi = self.s.getgrad(psispec)
            u_chi, v_chi = self.s.getgrad(chispec)
        return (
            self._restore_output_dtype(u_chi),
            self._restore_output_dtype(v_chi),
            self._restore_output_dtype(-u_psi),
            self._restore_output_dtype(v_psi),
            extra_shape,
        )

    def helmholtz(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform Helmholtz decomposition of vector wind.

        Decomposes the wind field into irrotational (divergent) and
        non-divergent (rotational) components.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        u_chi : ndarray
            Zonal component of irrotational wind
        v_chi : ndarray
            Meridional component of irrotational wind
        u_psi : ndarray
            Zonal component of non-divergent wind
        v_psi : ndarray
            Meridional component of non-divergent wind

        See Also
        --------
        irrotationalcomponent : Get only irrotational component
        nondivergentcomponent : Get only non-divergent component

        Examples
        --------
        >>> u_chi, v_chi, u_psi, v_psi = vw.helmholtz()
        >>> u_chi_t13, v_chi_t13, u_psi_t13, v_psi_t13 = vw.helmholtz(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            vrtspec, divspec = self._vector_analysis_spectral(truncation=truncation)
            psispec = self.s._invlapspec(vrtspec, "helmholtz")
            chispec = self.s._invlapspec(divspec, "helmholtz")
            v_psi, u_psi = self.s.getgrad(psispec)
            u_chi, v_chi = self.s.getgrad(chispec)
            return (
                self._restore_output_dtype(u_chi),
                self._restore_output_dtype(v_chi),
                self._restore_output_dtype(-u_psi),
                self._restore_output_dtype(v_psi),
            )
        u_chi, v_chi, u_psi, v_psi, extra_shape = self._helmholtz_c(
            truncation=truncation
        )
        nlat, nlon = self.s.nlat, self.s.nlon
        return (
            self._c_to_legacy_grid(u_chi, extra_shape, nlat, nlon),
            self._c_to_legacy_grid(v_chi, extra_shape, nlat, nlon),
            self._c_to_legacy_grid(u_psi, extra_shape, nlat, nlon),
            self._c_to_legacy_grid(v_psi, extra_shape, nlat, nlon),
        )

    def _irrotationalcomponent_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        divspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation, component="div"
        )
        u_chi, v_chi = self.s.getgrad(
            self.s._invlapspec(divspec, "irrotationalcomponent")
        )
        return (
            self._restore_output_dtype(u_chi),
            self._restore_output_dtype(v_chi),
            extra_shape,
        )

    def irrotationalcomponent(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate irrotational (divergent) component of vector wind.

        Note
        ----
        If both irrotational and non-divergent components are needed,
        use `helmholtz()` method for efficiency.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        u_chi : ndarray
            Zonal component of irrotational wind
        v_chi : ndarray
            Meridional component of irrotational wind

        See Also
        --------
        helmholtz : Complete Helmholtz decomposition
        nondivergentcomponent : Non-divergent component

        Examples
        --------
        >>> u_chi, v_chi = vw.irrotationalcomponent()
        >>> u_chi_t13, v_chi_t13 = vw.irrotationalcomponent(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            u_chi, v_chi = self.s.getgrad(
                self.s._invlapspec(
                    self._vector_analysis_spectral(
                        truncation=truncation, component="div"
                    ),
                    "irrotationalcomponent",
                )
            )
            return self._restore_output_dtype(u_chi), self._restore_output_dtype(v_chi)
        u_chi, v_chi, extra_shape = self._irrotationalcomponent_c(truncation=truncation)
        nlat, nlon = self.s.nlat, self.s.nlon
        return (
            self._c_to_legacy_grid(u_chi, extra_shape, nlat, nlon),
            self._c_to_legacy_grid(v_chi, extra_shape, nlat, nlon),
        )

    def _nondivergentcomponent_c(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        vrtspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation, component="vrt"
        )
        v_psi, u_psi = self.s.getgrad(
            self.s._invlapspec(vrtspec, "nondivergentcomponent")
        )
        return (
            self._restore_output_dtype(-u_psi),
            self._restore_output_dtype(v_psi),
            extra_shape,
        )

    def nondivergentcomponent(
        self, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate non-divergent (rotational) component of vector wind.

        Note
        ----
        If both non-divergent and irrotational components are needed,
        use `helmholtz()` method for efficiency.

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        u_psi : ndarray
            Zonal component of non-divergent wind
        v_psi : ndarray
            Meridional component of non-divergent wind

        See Also
        --------
        helmholtz : Complete Helmholtz decomposition
        irrotationalcomponent : Irrotational component

        Examples
        --------
        >>> u_psi, v_psi = vw.nondivergentcomponent()
        >>> u_psi_t13, v_psi_t13 = vw.nondivergentcomponent(truncation=13)
        """
        if not hasattr(self.s, "_core"):
            psispec = self.s._invlapspec(
                self._vector_analysis_spectral(truncation=truncation, component="vrt"),
                "nondivergentcomponent",
            )
            v_psi, u_psi = self.s.getgrad(psispec)
            return self._restore_output_dtype(-u_psi), self._restore_output_dtype(v_psi)
        u_psi, v_psi, extra_shape = self._nondivergentcomponent_c(truncation=truncation)
        nlat, nlon = self.s.nlat, self.s.nlon
        return (
            self._c_to_legacy_grid(u_psi, extra_shape, nlat, nlon),
            self._c_to_legacy_grid(v_psi, extra_shape, nlat, nlon),
        )

    def gradient(
        self, chi: ArrayLike, truncation: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate vector gradient of a scalar field on the sphere.

        Parameters
        ----------
        chi : array_like
            Scalar field with shape (nlat, nlon) or (nlat, nlon, nfields)
            matching the dimensions of the VectorWind instance.
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.

        Returns
        -------
        u_chi : ndarray
            Zonal component of vector gradient (∂χ/∂λ)
        v_chi : ndarray
            Meridional component of vector gradient (∂χ/∂φ)

        Examples
        --------
        >>> abs_vrt = vw.absolutevorticity()
        >>> avrt_u, avrt_v = vw.gradient(abs_vrt)
        >>> avrt_u_t13, avrt_v_t13 = vw.gradient(abs_vrt, truncation=13)
        """
        output_dtype = self._infer_output_dtype(chi)
        u_chi, v_chi = self._gradient_components(chi, truncation=truncation)
        return (
            self._restore_output_dtype(u_chi, output_dtype),
            self._restore_output_dtype(v_chi, output_dtype),
        )

    def truncate(self, field: ArrayLike, truncation: int | None = None) -> np.ndarray:
        """
        Apply spectral truncation to a scalar field.

        This is useful to represent fields consistently with the output
        of other VectorWind methods.

        Parameters
        ----------
        field : array_like
            Scalar field with shape (nlat, nlon) or (nlat, nlon, nfields)
            matching the dimensions of the VectorWind instance.
        truncation : int, optional
            Triangular truncation limit. If None, defaults to nlat-1.

        Returns
        -------
        ndarray
            Field with spectral truncation applied

        Examples
        --------
        >>> field_trunc = vw.truncate(scalar_field)
        >>> field_t21 = vw.truncate(scalar_field, truncation=21)
        """
        try:
            field = (
                field.filled(fill_value=np.nan) if hasattr(field, "filled") else field
            )
        except AttributeError:
            pass

        field_arr = np.asarray(field)
        if not np.isfinite(field_arr).all():
            if np.isnan(field_arr).any():
                raise ValueError("field cannot contain missing values")
            raise ValueError("field cannot contain infinite values")

        output_dtype = self._infer_output_dtype(field_arr)

        try:
            field_spec = self.s.grdtospec(field_arr, ntrunc=truncation)
        except ValueError:
            raise ValueError("field is not compatible")

        return self._restore_output_dtype(self.s.spectogrd(field_spec), output_dtype)

    def _rossbywavesource_c(
        self, truncation: int | None = None, omega: float | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        vrtspec, divspec, extra_shape = self._vector_analysis_spectral_c(
            truncation=truncation
        )
        vrt, div = self.s._spectogrd_pair(vrtspec, divspec)
        coriolis = self._coriolis_values(omega, dtype=self._output_dtype)
        f = (
            coriolis[:, np.newaxis]
            if not extra_shape
            else coriolis[np.newaxis, :, np.newaxis]
        )
        eta = vrt + f

        chispec = self.s._invlapspec(divspec, "rossbywavesource")
        fspec = self._planetary_vorticity_spec(
            truncation=truncation, omega=omega, spectral_ndim=0
        )
        etaspec = vrtspec + (fspec[np.newaxis, :] if extra_shape else fspec)

        getgrad_pair = getattr(self.s, "getgrad_pair", None)
        if getgrad_pair is not None:
            uchi, vchi, etax, etay = getgrad_pair(chispec, etaspec)
        else:
            uchi, vchi = self.s.getgrad(chispec)
            etax, etay = self.s.getgrad(etaspec)

        rws = -eta * div - (uchi * etax + vchi * etay)
        return self._restore_output_dtype(rws), extra_shape

    def rossbywavesource(
        self, truncation: int | None = None, omega: float | None = None
    ) -> np.ndarray:
        """
        Calculate Rossby wave source.

        The Rossby wave source is defined as:
        S = -ζₐ∇·v - v_χ·∇ζₐ

        where:
        - ζₐ is absolute vorticity (relative + planetary)
        - ∇·v is horizontal divergence
        - v_χ is the irrotational (divergent) wind component
        - ∇ζₐ is the gradient of absolute vorticity

        Parameters
        ----------
        truncation : int, optional
            Triangular truncation limit for spherical harmonic computation.
            If None, uses the default truncation based on grid resolution.
        omega : float, optional
            Earth's angular velocity in rad/s. Default is 7.292e-5 s⁻¹.

        Returns
        -------
        ndarray
            Rossby wave source field (s⁻²)

        See Also
        --------
        absolutevorticity : Calculate absolute vorticity
        divergence : Calculate horizontal divergence
        irrotationalcomponent : Calculate irrotational wind component
        gradient : Calculate vector gradient

        Notes
        -----
        The Rossby wave source quantifies the generation of Rossby wave activity
        in the atmosphere. Positive values indicate wave generation, while
        negative values indicate wave absorption or dissipation.

        The calculation involves several steps:
        1. Compute absolute vorticity (relative + planetary)
        2. Compute horizontal divergence
        3. Compute irrotational wind components
        4. Compute gradients of absolute vorticity
        5. Combine terms according to the RWS formula

        Examples
        --------
        >>> rws = vw.rossbywavesource()
        >>> rws_t21 = vw.rossbywavesource(truncation=21)
        >>> rws_custom_omega = vw.rossbywavesource(omega=7.2921150e-5)

        References
        ----------
        Sardeshmukh, P. D., & Hoskins, B. J. (1988). The generation of global
        rotational flow by steady idealized tropical heating. Journal of the
        Atmospheric Sciences, 45(7), 1228-1251.
        """
        if not hasattr(self.s, "_core"):
            vrtspec, divspec = self._vector_analysis_spectral(truncation=truncation)
            vrt, div = self.s._spectogrd_pair(vrtspec, divspec)
            eta = vrt + self._planetary_vorticity(omega=omega, materialize=False)
            uchi, vchi = self.s.getgrad(self.s._invlapspec(divspec, "rossbywavesource"))
            etaspec = vrtspec + self._planetary_vorticity_spec(
                truncation=truncation,
                omega=omega,
                spectral_ndim=max(vrtspec.ndim - 1, 0),
            )
            etax, etay = self.s.getgrad(etaspec)
            rws = -eta * div - (uchi * etax + vchi * etay)
            return self._restore_output_dtype(rws)

        rws_c, extra_shape = self._rossbywavesource_c(
            truncation=truncation, omega=omega
        )
        return self._c_to_legacy_grid(rws_c, extra_shape, self.s.nlat, self.s.nlon)


_vw_init_sig = inspect.signature(VectorWind.__init__)
VectorWind.__signature__ = _vw_init_sig.replace(  # type: ignore[attr-defined]
    parameters=tuple(_vw_init_sig.parameters.values())[1:],
    return_annotation=inspect.Signature.empty,
)
