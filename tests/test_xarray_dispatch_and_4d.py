"""Tests for extended xarray auto-dispatch, DataArray regridding, and 4D+ support."""

from __future__ import annotations

import subprocess
import sys

import dask.array as da_dask
import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

# ---------------------------------------------------------------------------
# Lazy xarray import verification
# ---------------------------------------------------------------------------


class TestLazyXarrayImports:
    """Verify NumPy paths in windspharm, ROF, and causality do not import xarray."""

    @pytest.mark.parametrize(
        "code",
        [
            (
                "import sys, numpy as np; "
                "from skyborn.windspharm import ReducedVectorWind; "
                "pl = np.array([8, 12, 16, 16, 12, 8], dtype=np.int32); "
                "npts = int(pl.sum()); "
                "rvw = ReducedVectorWind(np.ones(npts), np.zeros(npts), pl); "
                "assert isinstance(rvw.magnitude(), np.ndarray); "
                "assert 'xarray' not in sys.modules"
            ),
            (
                "import sys, numpy as np; "
                "from skyborn.ROF import AttributionModel; "
                "rng = np.random.default_rng(0); "
                "nt, nf = 12, 2; "
                "X = rng.standard_normal((nt, nf)); "
                "y = rng.standard_normal(nt); "
                "A = rng.standard_normal((nt, nt)); "
                "Cf = A @ A.T + np.eye(nt); "
                "Z2 = rng.standard_normal((nt, 20)); "
                "res = AttributionModel(X, y).ols(Cf, np.eye(nf), Z2); "
                "assert isinstance(res['beta_hat'], np.ndarray); "
                "assert 'xarray' not in sys.modules"
            ),
            (
                "import sys, numpy as np; "
                "from skyborn.calc.causality import liang; "
                "rng = np.random.default_rng(0); "
                "res = liang(rng.standard_normal(50), rng.standard_normal(50)); "
                "assert isinstance(res, dict); "
                "assert 'xarray' not in sys.modules"
            ),
        ],
    )
    def test_numpy_paths_do_not_import_xarray(self, code: str) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# ReducedVectorWind auto-dispatch
# ---------------------------------------------------------------------------


class TestReducedVectorWindAutoDispatch:
    """Verify skyborn.windspharm.ReducedVectorWind xarray auto-dispatch."""

    @staticmethod
    def _sample_reduced_winds():
        pl = np.array([16, 20, 24, 28, 32, 28, 24, 20, 16], dtype=np.int32)
        npts = int(pl.sum())
        rng = np.random.default_rng(20260601)
        u_np = rng.standard_normal((npts, 2)).astype(np.float64)
        v_np = rng.standard_normal((npts, 2)).astype(np.float64)
        coords = {"point": np.arange(npts), "level": np.array([850.0, 500.0])}
        u_da = xr.DataArray(u_np, dims=("point", "level"), coords=coords)
        v_da = xr.DataArray(v_np, dims=("point", "level"), coords=coords)
        return pl, u_np, v_np, u_da, v_da

    def test_reduced_vectorwind_numpy_and_xarray_dispatch(self) -> None:
        from skyborn.windspharm import ReducedVectorWind
        from skyborn.windspharm.reduced import ReducedVectorWind as StdReducedVectorWind
        from skyborn.windspharm.xarray import ReducedVectorWind as XrReducedVectorWind

        pl, u_np, v_np, u_da, v_da = self._sample_reduced_winds()

        rvw_np = ReducedVectorWind(u_np, v_np, pl)
        assert type(rvw_np) is StdReducedVectorWind
        assert isinstance(rvw_np, ReducedVectorWind)
        vrt_np = rvw_np.vorticity(truncation=5)
        assert isinstance(vrt_np, np.ndarray)

        rvw_xr = ReducedVectorWind(u_da, v_da, pl)
        assert type(rvw_xr) is XrReducedVectorWind
        assert isinstance(rvw_xr, ReducedVectorWind)
        vrt_xr = rvw_xr.vorticity(truncation=5)
        assert isinstance(vrt_xr, xr.DataArray)
        assert vrt_xr.dims == ("point", "level")
        assert_allclose(vrt_xr.coords["level"].values, [850.0, 500.0])
        assert "standard_name" in vrt_xr.attrs

        vrt_ref = XrReducedVectorWind(u_da, v_da, pl).vorticity(truncation=5)
        assert_allclose(vrt_xr.values, vrt_ref.values)

        # Keyword u/v also dispatches cleanly
        rvw_kw = ReducedVectorWind(u=u_da, v=v_da, pl=pl)
        assert type(rvw_kw) is XrReducedVectorWind

    def test_reduced_vectorwind_mixed_and_duplicate_args_raise(self) -> None:
        from skyborn.windspharm import ReducedVectorWind

        pl, u_np, v_np, u_da, v_da = self._sample_reduced_winds()

        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            ReducedVectorWind(u_da, v_np, pl)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            ReducedVectorWind(u_np, v_da, pl)
        with pytest.raises(TypeError, match="multiple values for argument 'u'"):
            ReducedVectorWind(u_da, v_da, pl, u=u_da)
        with pytest.raises(TypeError, match="multiple values for argument 'v'"):
            ReducedVectorWind(u_da, v_da, pl, v=v_da)


# ---------------------------------------------------------------------------
# Regridder DataArray support
# ---------------------------------------------------------------------------


class TestRegridderDataArraySupport:
    """Verify Regridder.regrid_dataarray and DataArray dispatch in regrid_dataset."""

    @staticmethod
    def _sample_dataarray_and_grids(
        *,
        dims: tuple[str, ...] = ("time", "lat", "lon"),
        descending_lat: bool = False,
        name: str | None = "temperature",
    ):
        from skyborn.interp.regridding import Grid

        lon_src = np.linspace(0.0, 340.0, 18)
        lat_src = (
            np.linspace(80.0, -80.0, 9)
            if descending_lat
            else np.linspace(-80.0, 80.0, 9)
        )
        time = np.arange(3)
        lon2d, lat2d = np.meshgrid(lon_src, lat_src)
        base = (
            280.0 + 15.0 * np.cos(np.deg2rad(lat2d)) + 2.0 * np.sin(np.deg2rad(lon2d))
        )
        data = np.stack([base + t for t in time], axis=0)

        da = xr.DataArray(
            data,
            dims=("time", "lat", "lon"),
            coords={"time": time, "lat": lat_src, "lon": lon_src},
            name=name,
            attrs={"units": "K", "long_name": "Air temperature"},
        )
        if dims != ("time", "lat", "lon"):
            da = da.transpose(*dims)

        target_grid = Grid.from_degrees(
            np.linspace(10.0, 330.0, 11),
            np.linspace(-70.0, 70.0, 7),
        )
        source_grid = Grid.from_degrees(lon_src, lat_src)
        return da, source_grid, target_grid

    @pytest.mark.parametrize("method", ["nearest", "bilinear", "conservative"])
    @pytest.mark.parametrize("dims", [("time", "lat", "lon"), ("lon", "lat", "time")])
    def test_regrid_dataset_and_regrid_dataarray_preserve_metadata(
        self, method: str, dims: tuple[str, ...]
    ) -> None:
        from skyborn.interp.regridding import (
            BilinearRegridder,
            ConservativeRegridder,
            NearestRegridder,
            regrid_dataset,
        )

        da, source_grid, target_grid = self._sample_dataarray_and_grids(dims=dims)

        out_fn = regrid_dataset(da, target_grid, method=method)
        assert isinstance(out_fn, xr.DataArray)
        assert out_fn.dims == dims
        assert out_fn.name == "temperature"
        assert out_fn.attrs == da.attrs
        assert_allclose(out_fn.coords["time"].values, da.coords["time"].values)

        # Matches Dataset regridding
        ds_ref = regrid_dataset(
            da.to_dataset(name="temperature"), target_grid, method=method
        )
        assert_allclose(out_fn.values, ds_ref["temperature"].values, equal_nan=True)

        # Direct Regridder.regrid_dataarray and Regridder.regrid_dataset(da)
        cls_map = {
            "nearest": NearestRegridder,
            "bilinear": BilinearRegridder,
            "conservative": ConservativeRegridder,
        }
        regridder = cls_map[method](source_grid, target_grid)
        out_method = regridder.regrid_dataarray(da)
        out_dispatch = regridder.regrid_dataset(da)
        assert isinstance(out_method, xr.DataArray)
        assert isinstance(out_dispatch, xr.DataArray)
        assert out_method.dims == dims
        assert out_method.attrs == da.attrs
        assert_allclose(out_method.values, out_fn.values, equal_nan=True)
        assert_allclose(out_dispatch.values, out_fn.values, equal_nan=True)

    def test_regrid_dataarray_handles_unnamed_colliding_name_and_descending_lat(
        self,
    ) -> None:
        from skyborn.interp.regridding import regrid_dataset

        da_asc, _, target_grid = self._sample_dataarray_and_grids(
            descending_lat=False, name=None
        )
        da_desc, _, _ = self._sample_dataarray_and_grids(
            descending_lat=True, name="lat"
        )

        out_asc = regrid_dataset(da_asc, target_grid, method="bilinear")
        out_desc = regrid_dataset(da_desc, target_grid, method="bilinear")
        assert out_asc.name is None
        assert out_desc.name == "lat"
        assert_allclose(out_desc.values, out_asc.values, rtol=1e-10, atol=1e-10)

    def test_regrid_dataarray_preserves_dask_laziness_and_cf_coords(self) -> None:
        from skyborn.interp.regridding import BilinearRegridder, Grid, regrid_dataset

        da, source_grid, target_grid = self._sample_dataarray_and_grids()
        da_dask_xr = da.copy(data=da_dask.from_array(da.values, chunks=(1, 9, 18)))

        regridder = BilinearRegridder(source_grid, target_grid)
        out_dask = regridder.regrid_dataarray(da_dask_xr)
        assert isinstance(out_dask, xr.DataArray)
        assert hasattr(out_dask.data, "compute")
        assert_allclose(
            out_dask.compute().values, regridder.regrid_dataarray(da).values
        )

        # CF-attribute coordinate detection on non-standard dim names
        da_cf = da.rename({"lon": "rlon", "lat": "rlat"})
        da_cf["rlon"].attrs["standard_name"] = "longitude"
        da_cf["rlat"].attrs["standard_name"] = "latitude"
        out_cf = regrid_dataset(da_cf, target_grid, method="bilinear")
        assert isinstance(out_cf, xr.DataArray)
        assert out_cf.dims == ("time", "rlat", "rlon")
        assert_allclose(out_cf.values, regrid_dataset(da, target_grid).values)

        # Reject non-DataArray in regrid_dataarray
        with pytest.raises(TypeError, match="expects an xarray.DataArray"):
            regridder.regrid_dataarray(da.to_dataset(name="temperature"))  # type: ignore[arg-type]

        # Grid.from_dataset also accepts DataArray
        assert Grid.from_dataset(da) == source_grid


# ---------------------------------------------------------------------------
# 4D+ convective diagnostics (CAPE, DCAPE, SRH)
# ---------------------------------------------------------------------------


class TestConvective4DSupport:
    """Verify 4D+ (..., level, lat, lon) support in cape, dcape, and srh."""

    @staticmethod
    def _sample_cape_4d():
        p = np.array(
            [
                1000.0,
                950.0,
                900.0,
                850.0,
                800.0,
                750.0,
                700.0,
                650.0,
                600.0,
                550.0,
                500.0,
                450.0,
                400.0,
                350.0,
                300.0,
                250.0,
                200.0,
                150.0,
                100.0,
            ]
        )
        t = np.array(
            [
                30.0,
                29.0,
                28.0,
                27.0,
                18.0,
                15.0,
                12.0,
                9.0,
                6.0,
                3.0,
                0.0,
                -4.0,
                -9.0,
                -15.0,
                -23.0,
                -33.0,
                -46.0,
                -64.0,
                -80.0,
            ]
        )
        td = np.array(
            [
                24.0,
                23.0,
                22.0,
                21.0,
                14.0,
                11.0,
                8.0,
                5.0,
                2.0,
                -1.0,
                -4.0,
                -8.0,
                -13.0,
                -19.0,
                -27.0,
                -37.0,
                -50.0,
                -68.0,
                -85.0,
            ]
        )
        nt, nlev, nlat, nlon = 3, len(p), 2, 3
        p4 = np.broadcast_to(p[None, :, None, None], (nt, nlev, nlat, nlon)).copy()
        t_offsets = np.array([0.0, 1.5, -1.0])[:, None, None, None]
        td_offsets = np.array([0.0, 0.8, -0.5])[:, None, None, None]
        t4 = (
            np.broadcast_to(t[None, :, None, None], (nt, nlev, nlat, nlon)).copy()
            + t_offsets
        )
        td4 = (
            np.broadcast_to(td[None, :, None, None], (nt, nlev, nlat, nlon)).copy()
            + td_offsets
        )
        coords = {
            "time": np.arange(nt),
            "level": p,
            "lat": np.array([10.0, 20.0]),
            "lon": np.array([100.0, 110.0, 120.0]),
        }
        dims = ("time", "level", "lat", "lon")
        p_da = xr.DataArray(p4, dims=dims, coords=coords, attrs={"units": "hPa"})
        t_da = xr.DataArray(t4, dims=dims, coords=coords, attrs={"units": "degC"})
        td_da = xr.DataArray(td4, dims=dims, coords=coords, attrs={"units": "degC"})
        return p4, t4, td4, p_da, t_da, td_da

    def test_cape_cin_4d_and_5d_match_per_timestep_3d(self) -> None:
        from skyborn.calc.cape import (
            calculate_cape_cin,
            calculate_most_unstable_cape_cin,
            calculate_most_unstable_parcel,
            calculate_parcel_profile,
        )

        p4, t4, td4, p_da, t_da, td_da = self._sample_cape_4d()

        # 1. calculate_cape_cin (NumPy + xarray)
        res_np = calculate_cape_cin(p4, t4, td4)
        res_xr = calculate_cape_cin(p_da, t_da, td_da)
        assert all(
            isinstance(arr, np.ndarray) and arr.shape == (3, 2, 3) for arr in res_np
        )
        assert all(
            isinstance(da, xr.DataArray) and da.dims == ("time", "lat", "lon")
            for da in res_xr
        )
        assert_allclose(res_xr[0].coords["time"].values, [0, 1, 2])
        assert_allclose(res_xr[0].coords["lat"].values, [10.0, 20.0])
        for t_idx in range(3):
            ref = calculate_cape_cin(p4[t_idx], t4[t_idx], td4[t_idx])
            for k in range(4):
                assert_allclose(
                    res_np[k][t_idx], ref[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )
                assert_allclose(
                    res_xr[k].values[t_idx],
                    ref[k],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )

        # 2. calculate_parcel_profile (NumPy + xarray)
        prof_np = calculate_parcel_profile(p4, t4, td4)
        prof_xr = calculate_parcel_profile(p_da, t_da, td_da)
        assert prof_np.shape == p4.shape
        assert isinstance(prof_xr, xr.DataArray)
        assert prof_xr.dims == ("time", "level", "lat", "lon")
        for t_idx in range(3):
            ref_prof = calculate_parcel_profile(p4[t_idx], t4[t_idx], td4[t_idx])
            assert_allclose(prof_np[t_idx], ref_prof, rtol=1e-12, atol=1e-12)
            assert_allclose(prof_xr.values[t_idx], ref_prof, rtol=1e-12, atol=1e-12)

        # 3. calculate_most_unstable_parcel (NumPy + xarray)
        mup_np = calculate_most_unstable_parcel(p4, t4, td4, depth=300.0)
        mup_xr = calculate_most_unstable_parcel(p_da, t_da, td_da, depth=300.0)
        assert all(arr.shape == p4.shape for arr in mup_np)
        assert all(
            isinstance(da, xr.DataArray) and da.dims == p_da.dims for da in mup_xr[:3]
        )
        assert mup_xr[3].shape == p4.shape
        for t_idx in range(3):
            ref_mup = calculate_most_unstable_parcel(
                p4[t_idx], t4[t_idx], td4[t_idx], depth=300.0
            )
            for k in range(4):
                assert_allclose(
                    mup_np[k][t_idx], ref_mup[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )

        # 4. calculate_most_unstable_cape_cin (NumPy + xarray)
        mu_np = calculate_most_unstable_cape_cin(p4, t4, td4, depth=300.0)
        mu_xr = calculate_most_unstable_cape_cin(p_da, t_da, td_da, depth=300.0)
        assert all(arr.shape == (3, 2, 3) for arr in mu_np)
        assert all(
            isinstance(da, xr.DataArray) and da.dims == ("time", "lat", "lon")
            for da in mu_xr
        )
        for t_idx in range(3):
            ref_mu = calculate_most_unstable_cape_cin(
                p4[t_idx], t4[t_idx], td4[t_idx], depth=300.0
            )
            for k in range(4):
                assert_allclose(
                    mu_np[k][t_idx], ref_mu[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )
                assert_allclose(
                    mu_xr[k].values[t_idx],
                    ref_mu[k],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )

        # 5. 5D (member, time, level, lat, lon) works too
        p5 = xr.concat([p_da, p_da], dim="member").assign_coords(member=["m1", "m2"])
        t5 = xr.concat([t_da, t_da], dim="member").assign_coords(member=["m1", "m2"])
        td5 = xr.concat([td_da, td_da], dim="member").assign_coords(member=["m1", "m2"])
        res_5d = calculate_cape_cin(p5, t5, td5)
        assert res_5d[0].dims == ("member", "time", "lat", "lon")
        assert list(res_5d[0].coords["member"].values) == ["m1", "m2"]
        assert_allclose(
            res_5d[0].sel(member="m1").values, res_xr[0].values, equal_nan=True
        )

        # Mixed inputs raise TypeError
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            calculate_cape_cin(p_da, t4, td4)

    def test_dcape_4d_matches_per_timestep_3d(self) -> None:
        from skyborn.calc.dcape import calculate_dcape

        p4, t4, td4, p_da, t_da, td_da = self._sample_cape_4d()
        dcape_np = calculate_dcape(p4, t4, td4)
        dcape_xr = calculate_dcape(p_da, t_da, td_da)

        assert isinstance(dcape_np, np.ndarray) and dcape_np.shape == (3, 2, 3)
        assert isinstance(dcape_xr, xr.DataArray) and dcape_xr.dims == (
            "time",
            "lat",
            "lon",
        )
        assert dcape_xr.attrs["units"] == "J kg-1"
        for t_idx in range(3):
            ref = calculate_dcape(p4[t_idx], t4[t_idx], td4[t_idx])
            assert_allclose(
                dcape_np[t_idx], ref, rtol=1e-12, atol=1e-12, equal_nan=True
            )
            assert_allclose(
                dcape_xr.values[t_idx], ref, rtol=1e-12, atol=1e-12, equal_nan=True
            )

        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            calculate_dcape(p_da, t4, td_da)

    def test_srh_4d_matches_per_timestep_3d(self) -> None:
        from skyborn.calc.srh import calculate_storm_relative_helicity

        h1 = np.array([0.0, 250.0, 500.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0])
        u1 = np.array([2.0, 5.0, 8.0, 12.0, 15.0, 18.0, 22.0, 25.0])
        v1 = np.array([0.0, 4.0, 8.0, 10.0, 9.0, 6.0, 2.0, -1.0])
        nt, nlev, nlat, nlon = 3, len(h1), 2, 3
        h4 = np.broadcast_to(h1[None, :, None, None], (nt, nlev, nlat, nlon)).copy()
        u4 = (
            np.broadcast_to(u1[None, :, None, None], (nt, nlev, nlat, nlon)).copy()
            + np.array([0.0, 2.0, -1.0])[:, None, None, None]
        )
        v4 = (
            np.broadcast_to(v1[None, :, None, None], (nt, nlev, nlat, nlon)).copy()
            + np.array([0.0, -1.5, 1.0])[:, None, None, None]
        )
        coords = {
            "time": np.arange(nt),
            "level": h1,
            "lat": [30.0, 35.0],
            "lon": [-95.0, -90.0, -85.0],
        }
        dims = ("time", "level", "lat", "lon")
        h_da = xr.DataArray(h4, dims=dims, coords=coords)
        u_da = xr.DataArray(u4, dims=dims, coords=coords)
        v_da = xr.DataArray(v4, dims=dims, coords=coords)

        res_np = calculate_storm_relative_helicity(
            h4, u4, v4, depth=3000.0, storm_u=7.0, storm_v=7.0
        )
        res_xr = calculate_storm_relative_helicity(
            h_da, u_da, v_da, depth=3000.0, storm_u=7.0, storm_v=7.0
        )
        assert all(
            isinstance(arr, np.ndarray) and arr.shape == (3, 2, 3) for arr in res_np
        )
        assert all(
            isinstance(da, xr.DataArray) and da.dims == ("time", "lat", "lon")
            for da in res_xr
        )
        for t_idx in range(3):
            ref = calculate_storm_relative_helicity(
                h4[t_idx], u4[t_idx], v4[t_idx], depth=3000.0, storm_u=7.0, storm_v=7.0
            )
            for k in range(3):
                assert_allclose(
                    res_np[k][t_idx], ref[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )
                assert_allclose(
                    res_xr[k].values[t_idx],
                    ref[k],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )

        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            calculate_storm_relative_helicity(h_da, u4, v4, depth=3000.0)


# ---------------------------------------------------------------------------
# ROF AttributionModel xarray support
# ---------------------------------------------------------------------------


class TestROFAttributionModelXarray:
    """Verify AttributionModel xarray support for OLS and Ribes workflows."""

    @staticmethod
    def _sample_rof_data():
        rng = np.random.default_rng(2026)
        nt, nf = 30, 2
        years = np.arange(1990, 1990 + nt)
        forcings = ["GHG", "NAT"]
        y = rng.standard_normal(nt) * 0.5 + np.linspace(0.0, 2.0, nt)
        X = np.column_stack(
            [
                rng.standard_normal(nt) * 0.3 + np.linspace(0.0, 1.5, nt),
                rng.standard_normal(nt) * 0.2
                + 0.2 * np.sin(np.linspace(0, 4 * np.pi, nt)),
            ]
        )
        A = rng.standard_normal((nt, nt))
        Cf = A @ A.T + 0.2 * np.eye(nt)
        Proj = np.eye(nf)
        Z2 = rng.standard_normal((nt, 80))
        Cy = 0.2 * np.eye(nt)
        Cxi = np.stack([0.1 * np.eye(nt), 0.15 * np.eye(nt)], axis=0)
        X_da = xr.DataArray(
            X,
            dims=("year", "forcing"),
            coords={"year": years, "forcing": forcings},
            attrs={"units": "K"},
        )
        y_da = xr.DataArray(
            y,
            dims=("year",),
            coords={"year": years},
            attrs={"units": "K", "source": "obs"},
        )
        return X, y, Cf, Proj, Z2, Cxi, Cy, X_da, y_da

    def test_ols_and_ribes_preserve_labels_and_match_numpy(self) -> None:
        from skyborn.ROF import AttributionModel, OLSResult, RibesResult

        X, y, Cf, Proj, Z2, Cxi, Cy, X_da, y_da = self._sample_rof_data()

        np_model = AttributionModel(X, y)
        np_ols = np_model.ols(Cf, Proj, Z2)
        np_ribes = np_model.ribes(Cxi, Cy)

        # Standard (year, forcing) and transposed (forcing, year) DataArrays
        for x_in in (X_da, X_da.transpose("forcing", "year")):
            xr_model = AttributionModel(x_in, y_da)
            xr_ols = xr_model.ols(Cf, Proj, Z2)
            assert isinstance(xr_ols, OLSResult)
            for key in ("beta_hat", "beta_hat_inf", "beta_hat_sup"):
                assert isinstance(xr_ols[key], xr.DataArray)
                assert xr_ols[key].dims == ("forcing",)
                assert list(xr_ols[key].coords["forcing"].values) == ["GHG", "NAT"]
                assert_allclose(xr_ols[key].values, np_ols[key], rtol=1e-12, atol=1e-12)
            assert_allclose(xr_ols.consistency_pvalue, np_ols.consistency_pvalue)

            xr_ribes = xr_model.ribes(Cxi, Cy)
            assert isinstance(xr_ribes, RibesResult)
            y_star, xi_star, cy_star, cxi_star = xr_ribes
            assert isinstance(y_star, xr.DataArray) and y_star.dims == ("year",)
            assert isinstance(xi_star, xr.DataArray) and xi_star.dims == (
                "year",
                "forcing",
            )
            assert isinstance(cy_star, xr.DataArray) and cy_star.dims == (
                "year",
                "year_2",
            )
            assert isinstance(cxi_star, xr.DataArray) and cxi_star.dims == (
                "forcing",
                "year",
                "year_2",
            )
            assert y_star.attrs["source"] == "obs"
            assert list(xi_star.coords["forcing"].values) == ["GHG", "NAT"]
            for actual, expected in zip(xr_ribes, np_ribes):
                assert_allclose(actual.values, expected, rtol=1e-12, atol=1e-12)

    def test_rof_alignment_and_mixed_input_rejection(self) -> None:
        from skyborn.ROF import AttributionModel

        X, y, Cf, Proj, Z2, Cxi, Cy, X_da, y_da = self._sample_rof_data()

        # Overlapping coordinate alignment
        model_aligned = AttributionModel(
            X_da.isel(year=slice(0, 25)), y_da.isel(year=slice(5, 30))
        )
        assert model_aligned.nt == 20

        # Mixed inputs raise TypeError
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            AttributionModel(X_da, y)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            AttributionModel(X, y_da)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            AttributionModel(X, y).ols(xr.DataArray(Cf), Proj, Z2)
        with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
            AttributionModel(X, y).ribes(Cxi, xr.DataArray(Cy))


# ---------------------------------------------------------------------------
# Causality xarray support
# ---------------------------------------------------------------------------


class TestCausalityXarraySupport:
    """Verify xarray support in liang, liang_causality, and granger_causality."""

    @staticmethod
    def _sample_coupled_series(n: int = 80):
        rng = np.random.default_rng(12345)
        y2 = np.zeros(n)
        y1 = np.zeros(n)
        for i in range(1, n):
            y2[i] = 0.6 * y2[i - 1] + rng.standard_normal()
            y1[i] = 0.4 * y1[i - 1] + 0.5 * y2[i - 1] + rng.standard_normal()
        return y1, y2

    def test_liang_and_liang_causality_1d_and_spatial_xarray(self) -> None:
        from skyborn.calc.causality import liang, liang_causality

        y1, y2 = self._sample_coupled_series(80)
        time = np.arange(80)
        y1_da = xr.DataArray(y1, dims=("time",), coords={"time": time}, name="sst")
        y2_da = xr.DataArray(y2, dims=("time",), coords={"time": time}, name="nino")

        # 1D liang
        ref_liang = liang(y1, y2)
        xr_liang = liang(y1_da, y2_da)
        assert isinstance(xr_liang, xr.Dataset)
        assert xr_liang.attrs["target_name"] == "sst"
        assert xr_liang.attrs["source_name"] == "nino"
        for key in ("T21", "tau21", "Z", "dH1_star", "dH1_noise"):
            assert_allclose(float(xr_liang[key]), ref_liang[key], rtol=1e-12)

        # 1D liang_causality
        xr_lc = liang_causality(y1_da, y2_da, signif_test="isospec", nsim=40, rng=7)
        assert isinstance(xr_lc, xr.Dataset)
        assert "quantile" in xr_lc.coords
        assert xr_lc["T21_noise"].dims == ("quantile",)
        assert_allclose(float(xr_lc["T21"]), ref_liang["T21"], rtol=1e-12)

        # 3D (time, lat, lon) target vs 1D (time,) index preserves spatial coords
        lat = np.array([-10.0, 10.0])
        lon = np.array([150.0, 180.0, 210.0])
        grid_vals = np.broadcast_to(y1[:, None, None], (80, 2, 3)).copy()
        grid_vals[:, 0, 2] = np.nan  # Masked ocean/land cell
        y1_grid = xr.DataArray(
            grid_vals,
            dims=("time", "lat", "lon"),
            coords={"time": time, "lat": lat, "lon": lon},
            name="temp",
        )
        grid_res = liang(y1_grid, y2_da)
        assert isinstance(grid_res, xr.Dataset)
        assert grid_res["T21"].dims == ("lat", "lon")
        assert_allclose(grid_res.coords["lat"].values, lat)
        assert_allclose(grid_res.coords["lon"].values, lon)
        assert_allclose(grid_res["T21"].values[0, 0], ref_liang["T21"], rtol=1e-12)
        assert np.isnan(grid_res["T21"].values[0, 2])

        grid_lc = liang_causality(
            y1_grid, y2_da, signif_test="isospec", nsim=20, rng=11
        )
        assert grid_lc["T21"].dims == ("lat", "lon")
        assert grid_lc["T21_noise"].dims == ("lat", "lon", "quantile")
        assert np.isnan(grid_lc["T21"].values[0, 2])

    def test_granger_causality_xarray_and_validation(self) -> None:
        from skyborn.calc.causality import granger_causality, liang, liang_causality

        y1, y2 = self._sample_coupled_series(80)
        time = np.arange(80)
        y1_da = xr.DataArray(y1, dims=("time",), coords={"time": time}, name="target")
        y2_da = xr.DataArray(y2, dims=("time",), coords={"time": time}, name="source")

        raw = granger_causality(y1, y2, maxlag=2, verbose=False)
        ds = granger_causality(y1_da, y2_da, maxlag=2, verbose=False)
        assert isinstance(ds, xr.Dataset)
        assert list(ds.coords["lag"].values) == [1, 2]
        assert ds.attrs["target_name"] == "target"
        assert ds.attrs["source_name"] == "source"
        assert_allclose(
            float(ds["ssr_ftest_pvalue"].sel(lag=1)),
            raw[1][0]["ssr_ftest"][1],
            rtol=1e-12,
        )

        # Mixed inputs and unsupported dim kwarg on NumPy raise TypeError
        for fn in (liang, liang_causality, granger_causality):
            with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
                fn(y1_da, y2)
            with pytest.raises(TypeError, match="Mixed xarray.DataArray and NumPy"):
                fn(y1, y2_da)
            with pytest.raises(TypeError, match="unsupported keyword argument 'dim'"):
                fn(y1, y2, dim="time")
