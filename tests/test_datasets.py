"""Unit tests for offline synthetic datasets in ``skyborn.datasets``."""

from __future__ import annotations

import importlib
import sys

import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def test_datasets_is_exported_lazily_from_skyborn() -> None:
    original = {
        name: mod
        for name, mod in sys.modules.items()
        if name == "skyborn" or name.startswith("skyborn.")
    }
    for name in list(original):
        sys.modules.pop(name, None)

    try:
        skyborn = importlib.import_module("skyborn")
        assert "datasets" in skyborn.__all__
        assert "datasets" in dir(skyborn)
        assert "skyborn.datasets" not in sys.modules

        ds_mod = skyborn.datasets
        assert ds_mod.__name__ == "skyborn.datasets"
        assert "skyborn.datasets" in sys.modules
    finally:
        for name in list(sys.modules):
            if name == "skyborn" or name.startswith("skyborn."):
                sys.modules.pop(name, None)
        sys.modules.update(original)


def test_list_and_load_datasets() -> None:
    import skyborn

    names = skyborn.datasets.list_datasets()
    assert names == [
        "example_emergent_constraint",
        "example_masked_field",
        "example_monthly_series",
        "example_wind",
    ]
    for name in names:
        ds = skyborn.datasets.load_dataset(name)
        assert isinstance(ds, xr.Dataset)
        assert ds.attrs.get("Conventions") == "CF-1.8"

    with pytest.raises(ValueError, match="Unknown dataset"):
        skyborn.datasets.load_dataset("nonexistent_dataset")


def test_example_wind_metadata_determinism_and_validation() -> None:
    import skyborn

    ds1 = skyborn.datasets.example_wind()
    ds2 = skyborn.datasets.example_wind()
    xr.testing.assert_identical(ds1, ds2)

    assert set(ds1.data_vars) == {"u", "v", "z"}
    assert ds1["u"].dims == ("latitude", "longitude")
    assert ds1["u"].shape == (37, 72)
    assert ds1["u"].attrs["units"] == "m s-1"
    assert ds1["v"].attrs["units"] == "m s-1"
    assert ds1["z"].attrs["units"] == "m2 s-2"
    assert ds1.coords["latitude"].attrs["units"] == "degrees_north"
    assert ds1.coords["longitude"].attrs["units"] == "degrees_east"
    assert np.isfinite(ds1["u"].values).all()
    assert np.isfinite(ds1["v"].values).all()
    assert np.isfinite(ds1["z"].values).all()

    ds_other = skyborn.datasets.example_wind(seed=99)
    assert not np.allclose(ds1["u"].values, ds_other["u"].values)

    with pytest.raises(ValueError, match="nlat"):
        skyborn.datasets.example_wind(nlat=3)
    with pytest.raises(ValueError, match="nlon"):
        skyborn.datasets.example_wind(nlon=4)


def test_example_masked_field_metadata_and_determinism() -> None:
    import skyborn

    ds1 = skyborn.datasets.example_masked_field()
    ds2 = skyborn.datasets.example_masked_field()
    xr.testing.assert_identical(ds1, ds2)

    assert set(ds1.data_vars) == {"temperature", "u", "v", "missing_mask"}
    assert ds1["temperature"].attrs["units"] == "K"
    assert ds1["u"].attrs["units"] == "m s-1"
    assert ds1["v"].attrs["units"] == "m s-1"
    mask = ds1["missing_mask"].values
    assert mask.dtype == np.bool_
    assert 0 < int(mask.sum()) < mask.size
    assert np.isnan(ds1["temperature"].values[mask]).all()
    assert np.isfinite(ds1["temperature"].values[~mask]).all()


def test_example_monthly_series_metadata_and_validation() -> None:
    import skyborn

    ds1 = skyborn.datasets.example_monthly_series()
    ds2 = skyborn.datasets.example_monthly_series()
    xr.testing.assert_identical(ds1, ds2)

    assert set(ds1.data_vars) == {"precip", "t2m"}
    assert ds1["precip"].dims == ("time", "latitude", "longitude")
    assert ds1["precip"].shape == (240, 19, 36)
    assert ds1["precip"].attrs["units"] == "mm day-1"
    assert ds1["t2m"].attrs["units"] == "K"
    assert ds1.coords["time"].attrs["axis"] == "T"
    assert float(ds1["precip"].min()) >= 0.0

    with pytest.raises(ValueError, match="n_years"):
        skyborn.datasets.example_monthly_series(n_years=1)


def test_example_emergent_constraint_metadata_and_validation() -> None:
    import skyborn

    ds1 = skyborn.datasets.example_emergent_constraint()
    ds2 = skyborn.datasets.example_emergent_constraint()
    xr.testing.assert_identical(ds1, ds2)

    assert set(ds1.data_vars) == {"historical_metric", "ecs", "obs_mean", "obs_std"}
    assert ds1["historical_metric"].dims == ("model",)
    assert ds1["ecs"].dims == ("model",)
    assert ds1.sizes["model"] == 24
    assert ds1["ecs"].attrs["units"] == "K"
    assert float(ds1["obs_std"]) > 0.0

    with pytest.raises(ValueError, match="n_models"):
        skyborn.datasets.example_emergent_constraint(n_models=2)


def test_example_wind_compatible_with_windspharm_spharm_and_curly_vector() -> None:
    import skyborn
    from skyborn.plot import curly_vector
    from skyborn.spharm import SpharmTransform
    from skyborn.windspharm.xarray import VectorWind

    ds = skyborn.datasets.example_wind()

    vw = VectorWind(ds["u"], ds["v"])
    vrt = vw.vorticity()
    div = vw.divergence()
    sf, vp = vw.sfvp()
    assert vrt.shape == ds["u"].shape
    assert div.shape == ds["u"].shape
    assert sf.shape == ds["u"].shape
    assert vp.shape == ds["u"].shape
    assert np.isfinite(vrt.values).all()

    transform = SpharmTransform(
        ds.sizes["longitude"],
        ds.sizes["latitude"],
        gridtype="regular",
    )
    z_spec = transform.grdtospec(ds["z"].values)
    z_reconstructed = transform.spectogrd(z_spec)
    assert z_reconstructed.shape == ds["z"].shape
    assert np.isfinite(z_reconstructed).all()

    fig, ax = plt.subplots()
    try:
        plot_set = curly_vector(
            ds,
            x="longitude",
            y="latitude",
            u="u",
            v="v",
            ax=ax,
            density=0.8,
        )
        assert plot_set is not None
    finally:
        plt.close(fig)


def test_example_masked_field_compatible_with_gridfill() -> None:
    import skyborn
    from skyborn.gridfill.xarray import gridfill, gridfill_vector

    ds = skyborn.datasets.example_masked_field()
    filled_temp = gridfill(ds["temperature"])
    assert filled_temp.shape == ds["temperature"].shape
    assert np.isfinite(filled_temp.values).all()

    filled_u, filled_v = gridfill_vector(ds["u"], ds["v"])
    assert filled_u.shape == ds["u"].shape
    assert filled_v.shape == ds["v"].shape
    assert np.isfinite(filled_u.values).all()
    assert np.isfinite(filled_v.values).all()


def test_example_monthly_series_compatible_with_mann_kendall() -> None:
    import skyborn
    from skyborn.calc.mann_kendall import mann_kendall_xarray

    ds = skyborn.datasets.example_monthly_series(n_years=10, nlat=9, nlon=18)
    result = mann_kendall_xarray(ds["precip"], dim="time")
    assert isinstance(result, xr.Dataset)
    assert {"trend", "h", "p", "z", "tau"}.issubset(result.data_vars)
    assert result["trend"].shape == (9, 18)


def test_example_emergent_constraint_compatible_with_emergent_constraints() -> None:
    import skyborn
    from skyborn.calc.emergent_constraints import (
        emergent_constraint_posterior,
        emergent_constraint_prior,
        gaussian_pdf,
    )

    ds = skyborn.datasets.example_emergent_constraint()
    x_grid = np.linspace(0.2, 1.2, 200)
    y_grid = np.linspace(1.0, 6.0, 200)
    obs_pdf = gaussian_pdf(float(ds["obs_mean"]), float(ds["obs_std"]), x_grid)

    prior_pdf, regression_line, prediction_error = emergent_constraint_prior(
        ds["historical_metric"], ds["ecs"], x_grid, y_grid
    )
    post_pdf, post_std, post_mean = emergent_constraint_posterior(
        ds["historical_metric"], ds["ecs"], x_grid, y_grid, obs_pdf
    )

    assert prior_pdf.shape == (len(y_grid), len(x_grid))
    assert regression_line.shape == x_grid.shape
    assert np.isfinite(prediction_error).all()
    assert post_pdf.shape == y_grid.shape
    assert np.isfinite(post_mean)
    assert post_std < float(ds["ecs"].std())
