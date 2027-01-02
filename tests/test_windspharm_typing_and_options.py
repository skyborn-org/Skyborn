"""Tests for Skyborn typing metadata, static spharm exports, and windspharm options."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import xarray as xr

import skyborn
import skyborn.spharm as spharm_pkg
from skyborn.windspharm import standard
from skyborn.windspharm.reduced import ReducedVectorWind
from skyborn.windspharm.standard import VectorWind
from skyborn.windspharm.xarray import ReducedVectorWind as XrReducedVectorWind
from skyborn.windspharm.xarray import VectorWind as XrVectorWind


def _sample_uv_regular(nlat: int = 13, nlon: int = 24) -> tuple[np.ndarray, np.ndarray]:
    lat = np.linspace(90.0, -90.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    lat_rad = np.deg2rad(lat)[:, None]
    lon_rad = np.deg2rad(lon)[None, :]
    u = 10.0 * np.cos(lat_rad) * np.cos(lon_rad)
    v = 5.0 * np.cos(lat_rad) * np.sin(lon_rad)
    return u, v


def _sample_xr_uv_regular(
    nlat: int = 13, nlon: int = 24
) -> tuple[xr.DataArray, xr.DataArray]:
    u, v = _sample_uv_regular(nlat, nlon)
    lat = np.linspace(90.0, -90.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    u_da = xr.DataArray(u, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    v_da = xr.DataArray(v, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    return u_da, v_da


def test_py_typed_and_static_spharm_exports() -> None:
    from skyborn.spharm import get_workers, set_workers

    pkg_dir = pathlib.Path(skyborn.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    assert callable(get_workers)
    assert callable(set_workers)
    assert "get_workers" in spharm_pkg.__all__
    assert "set_workers" in spharm_pkg.__all__
    assert "Spharmt" in spharm_pkg.__all__
    assert "ReducedGaussianSpharmt" in spharm_pkg.__all__
    assert "SpherepackError" in spharm_pkg.__all__
    assert "SpheremackError" not in spharm_pkg.__all__


def test_lazy_facades_expose_all_exports_under_type_checking() -> None:
    import ast

    import skyborn.calc as calc_pkg
    import skyborn.calc.filter as filter_pkg

    pkg_dir = pathlib.Path(skyborn.__file__).resolve().parent
    facades = [
        (
            pkg_dir / "__init__.py",
            set(skyborn._SUBMODULE_EXPORTS) | set(skyborn._OBJECT_EXPORTS),
        ),
        (
            pkg_dir / "calc" / "__init__.py",
            set(calc_pkg._SUBMODULE_EXPORTS) | set(calc_pkg._OBJECT_EXPORTS),
        ),
        (
            pkg_dir / "calc" / "filter" / "__init__.py",
            set(filter_pkg._LAZY_EXPORTS),
        ),
        (
            pkg_dir / "spharm" / "__init__.py",
            set(spharm_pkg.__all__),
        ),
    ]
    for init_path, expected_exports in facades:
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
        tc_exports: set[str] = set()
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Name)
                and stmt.test.id == "TYPE_CHECKING"
            ):
                for inner in stmt.body:
                    if isinstance(inner, (ast.Import, ast.ImportFrom)):
                        for alias in inner.names:
                            tc_exports.add(alias.asname or alias.name)
        missing = expected_exports - tc_exports
        assert (
            not missing
        ), f"{init_path} TYPE_CHECKING block missing exports: {sorted(missing)}"


def test_standard_py_has_no_dead_spherepack_references() -> None:
    src = pathlib.Path(standard.__file__).read_text(encoding="utf-8")
    assert "_spherepack" not in src
    assert "properly compiled" not in src


@pytest.mark.parametrize("bad_rsphere", [float("inf"), float("-inf"), float("nan")])
def test_vectorwind_non_finite_rsphere_raises_value_error(bad_rsphere: float) -> None:
    u, v = _sample_uv_regular()
    with pytest.raises(ValueError, match="sphere radius"):
        VectorWind(u, v, rsphere=bad_rsphere)

    u_da, v_da = _sample_xr_uv_regular()
    with pytest.raises(ValueError, match="sphere radius"):
        XrVectorWind(u_da, v_da, rsphere=bad_rsphere)

    pl = np.array([8, 12, 16, 16, 12, 8], dtype=np.int32)
    npts = int(pl.sum())
    ru = np.ones(npts, dtype=np.float64)
    rv = np.zeros(npts, dtype=np.float64)
    with pytest.raises(ValueError, match="rsphere"):
        ReducedVectorWind(ru, rv, pl, rsphere=bad_rsphere)


def test_vectorwind_options_forwarding_and_defaults() -> None:
    u, v = _sample_uv_regular(nlat=12, nlon=24)

    # Default behavior preserves finite validation on NaNs and configures
    # Spharmt with "ignore"
    u_nan = u.copy()
    u_nan[3, 4] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        VectorWind(u_nan, v)

    vw_default = VectorWind(u, v)
    assert vw_default.s.missing_policy == "ignore"
    assert vw_default.s.max_ntrunc == 11

    # Explicit missing_policy="fill" + gridfill_kwargs + lat_order + max_ntrunc
    vw_fill = VectorWind(
        u_nan,
        v,
        missing_policy="fill",
        gridfill_kwargs={"max_iter": 100},
        lat_order="north_to_south",
        max_ntrunc=6,
    )
    assert vw_fill.s.missing_policy == "fill"
    assert vw_fill.s.gridfill_kwargs == {"max_iter": 100}
    assert vw_fill.s.lat_order == "north_to_south"
    assert vw_fill.s.max_ntrunc == 6
    vrt = vw_fill.vorticity()
    assert vrt.shape == u.shape
    assert np.isfinite(vrt).all()

    with pytest.raises(ValueError, match="ntrunc"):
        vw_fill.vorticity(truncation=8)


def test_xarray_vectorwind_options_forwarding() -> None:
    u_da, v_da = _sample_xr_uv_regular(nlat=13, nlon=24)
    u_nan = u_da.copy()
    u_nan.values[3, 4] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        XrVectorWind(u_nan, v_da)

    vw = XrVectorWind(
        u_nan,
        v_da,
        missing_policy="fill",
        gridfill_kwargs={"max_iter": 100},
        lat_order="north_to_south",
        max_ntrunc=6,
    )
    assert vw._api.s.missing_policy == "fill"
    assert vw._api.s.gridfill_kwargs == {"max_iter": 100}
    assert vw._api.s.lat_order == "north_to_south"
    assert vw._api.s.max_ntrunc == 6
    vrt = vw.vorticity()
    assert vrt.shape == u_da.shape
    assert np.isfinite(vrt.values).all()


def test_reduced_vectorwind_options_forwarding() -> None:
    pl = np.array([8, 12, 16, 16, 12, 8], dtype=np.int32)
    rng = np.random.default_rng(7)
    ru = rng.standard_normal(int(pl.sum()))
    rv = rng.standard_normal(int(pl.sum()))

    ru_nan = ru.copy()
    ru_nan[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ReducedVectorWind(ru_nan, rv, pl)

    rvw = ReducedVectorWind(ru_nan, rv, pl, max_ntrunc=3, missing_policy="fill")
    assert rvw.max_ntrunc == 3
    if hasattr(rvw.s, "max_ntrunc"):
        assert rvw.s.max_ntrunc == 3
    assert rvw.s.missing_policy == "fill"
    vrt = rvw.vorticity()
    assert vrt.shape == ru.shape
    assert np.isfinite(vrt).all()

    with pytest.raises(ValueError, match="ntrunc"):
        rvw.vorticity(truncation=4)

    # Xarray ReducedVectorWind forwarding
    ru_da = xr.DataArray(ru_nan, dims=("point",), coords={"point": np.arange(ru.size)})
    rv_da = xr.DataArray(rv, dims=("point",), coords={"point": np.arange(rv.size)})
    xr_rvw = XrReducedVectorWind(ru_da, rv_da, pl, max_ntrunc=3, missing_policy="fill")
    assert xr_rvw.max_ntrunc == 3
    if hasattr(xr_rvw.s, "max_ntrunc"):
        assert xr_rvw.s.max_ntrunc == 3
    assert xr_rvw.s.missing_policy == "fill"
    xr_vrt = xr_rvw.vorticity()
    assert xr_vrt.shape == ru_da.shape
    assert np.isfinite(xr_vrt.values).all()


@pytest.mark.parametrize("s2n_order", ["south_to_north", "S2N"])
def test_vectorwind_south_to_north_coriolis_and_rws_match_flipped_n2s(
    s2n_order: str,
) -> None:
    u_n2s, v_n2s = _sample_uv_regular(nlat=13, nlon=24)
    u_s2n = u_n2s[::-1].copy()
    v_s2n = v_n2s[::-1].copy()

    vw_n2s = VectorWind(u_n2s, v_n2s, lat_order="north_to_south")
    vw_s2n = VectorWind(u_s2n, v_s2n, lat_order=s2n_order)

    np.testing.assert_allclose(
        vw_s2n.planetaryvorticity(),
        vw_n2s.planetaryvorticity()[::-1],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        vw_s2n.absolutevorticity(),
        vw_n2s.absolutevorticity()[::-1],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        vw_s2n.rossbywavesource(),
        vw_n2s.rossbywavesource()[::-1],
        rtol=1e-11,
        atol=1e-11,
    )


def test_xarray_vectorwind_rejects_mismatched_explicit_lat_order() -> None:
    u_n2s, v_n2s = _sample_xr_uv_regular(nlat=13, nlon=24)
    u_s2n = u_n2s.isel(lat=slice(None, None, -1))
    v_s2n = v_n2s.isel(lat=slice(None, None, -1))

    with pytest.raises(ValueError, match="north_to_south"):
        XrVectorWind(u_s2n, v_s2n, lat_order="north_to_south")

    with pytest.raises(ValueError, match="south_to_north"):
        XrVectorWind(u_n2s, v_n2s, lat_order="south_to_north")


def test_vectorwind_accepts_numpy_float_rsphere_and_rejects_bool() -> None:
    u, v = _sample_uv_regular(nlat=13, nlon=24)
    vw = VectorWind(u, v, rsphere=np.float64(6.3712e6))
    assert float(vw.rsphere) == pytest.approx(6.3712e6)

    with pytest.raises(ValueError, match="sphere radius"):
        VectorWind(u, v, rsphere=np.bool_(True))
