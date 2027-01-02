"""Execute every homepage Python snippet in docs/app.js against live skyborn."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.axes import Axes

from skyborn.interp import Grid

matplotlib.use("Agg")

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_APP_JS_PATH = _REPO_ROOT / "docs" / "app.js"
_GUARDRAILS_PATH = _REPO_ROOT / "tools" / "check_ci_guardrails.py"

_SPEC = importlib.util.spec_from_file_location("check_ci_guardrails", _GUARDRAILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_GUARDRAILS = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault(_SPEC.name, _GUARDRAILS)
_SPEC.loader.exec_module(_GUARDRAILS)

_LIANG_EXPECTED_KEYS = frozenset(
    {
        "T21",
        "tau21",
        "Z",
        "dH1_star",
        "dH1_noise",
        "signif_qs",
        "T21_noise",
        "tau21_noise",
    }
)


def _load_app_js_snippets() -> list[tuple[str, int, str]]:
    text = _APP_JS_PATH.read_text(encoding="utf-8")
    return _GUARDRAILS.extract_app_js_python_snippets(text, "docs/app.js")


class _StubGeoAxes(Axes):
    """Minimal Matplotlib Axes subclass implementing Cartopy's set_global()."""

    def set_global(self) -> None:
        self.set_xlim(0.0, 360.0)
        self.set_ylim(-90.0, 90.0)


class _StubProjection:
    """Minimal projection shim compatible with Figure.add_subplot(projection=...)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def _as_mpl_axes(self) -> tuple[type[Axes], dict[str, Any]]:
        return _StubGeoAxes, {}


def _ensure_cartopy_crs(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return real cartopy.crs if installed, else install a minimal headless stub."""
    try:
        import cartopy.crs as ccrs

        return ccrs
    except ImportError:
        cartopy_mod = types.ModuleType("cartopy")
        crs_mod = types.ModuleType("cartopy.crs")
        crs_mod.PlateCarree = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        crs_mod.Robinson = _StubProjection  # type: ignore[attr-defined]
        cartopy_mod.crs = crs_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cartopy", cartopy_mod)
        monkeypatch.setitem(sys.modules, "cartopy.crs", crs_mod)
        return crs_mod


def _make_era5_wind_dataset(rng: np.random.Generator) -> xr.Dataset:
    """Build an in-memory dataset for VectorWind and F480 S2N SpharmTransform."""
    lat = np.linspace(-90.0, 90.0, 17)
    lon = np.linspace(0.0, 360.0, 32, endpoint=False)
    lon2d, lat2d = np.meshgrid(lon, lat)
    u = 12.0 * np.cos(np.deg2rad(lat2d)) + 0.5 * rng.standard_normal(lat2d.shape)
    v = 4.0 * np.sin(np.deg2rad(lon2d)) * np.cos(np.deg2rad(lat2d))

    # F480 Gaussian S2N field for SpharmTransform(1920, 960, ..., lat_order="S2N")
    lat_f480 = np.linspace(-89.8, 89.8, 960, dtype=np.float32)
    lon_f480 = np.linspace(0.0, 360.0, 1920, endpoint=False, dtype=np.float32)
    t_f480 = (
        280.0 + 15.0 * np.cos(np.deg2rad(lat_f480))[:, np.newaxis]
        + np.zeros((1, 1920), dtype=np.float32)
    ).astype(np.float32)

    return xr.Dataset(
        {
            "u": (("lat", "lon"), u),
            "v": (("lat", "lon"), v),
            "t": (("lat_f480", "lon_f480"), t_f480),
        },
        coords={"lat": lat, "lon": lon, "lat_f480": lat_f480, "lon_f480": lon_f480},
    )


def _make_gpcp_precip(rng: np.random.Generator) -> xr.DataArray:
    """Build a small in-memory monthly precipitation DataArray for Mann-Kendall."""
    time = pd.date_range("2020-01-01", periods=24, freq="ME")
    lat = np.linspace(-30.0, 30.0, 4)
    lon = np.linspace(0.0, 300.0, 6)
    trend = np.linspace(0.0, 1.5, time.size)[:, np.newaxis, np.newaxis]
    data = 3.0 + trend + 0.1 * rng.standard_normal((time.size, lat.size, lon.size))
    return xr.DataArray(
        data,
        coords={"time": time, "lat": lat, "lon": lon},
        dims=("time", "lat", "lon"),
        name="precip",
    )


def _make_plot_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, Any], plt.Figure]:
    """Build synthetic plotting inputs and a headless Agg figure."""
    ccrs = _ensure_cartopy_crs(monkeypatch)
    fig = plt.figure(figsize=(6, 3.5))
    ax = fig.add_subplot(1, 1, 1)

    lon = np.linspace(0.0, 350.0, 18)
    lat = np.linspace(-60.0, 60.0, 13)
    lon2d, lat2d = np.meshgrid(lon, lat)
    u = 10.0 * np.cos(np.deg2rad(lat2d))
    v = 4.0 * np.sin(np.deg2rad(lon2d))
    psi = 3.0e7 * np.sin(np.deg2rad(lat2d)) * np.cos(np.deg2rad(lon2d))
    sig_mask = np.abs(lat2d) < 30.0

    ds = xr.Dataset(
        {
            "u": (("lat", "lon"), u),
            "v": (("lat", "lon"), v),
            "u_div": (("lat", "lon"), u * 0.3),
            "v_div": (("lat", "lon"), v * 0.3),
        },
        coords={"lat": lat, "lon": lon},
    )
    ns: dict[str, Any] = {
        "ax": ax,
        "ccrs": ccrs,
        "ds": ds,
        "lat": lat,
        "lon": lon,
        "psi": psi,
        "sig_mask": sig_mask,
    }
    return ns, fig


def _make_interp_namespace(rng: np.random.Generator) -> dict[str, Any]:
    """Build synthetic inputs for gridfill, regridding, and hybrid-to-pressure."""
    lat_gf = np.linspace(-80.0, 80.0, 12)
    lon_gf = np.linspace(0.0, 330.0, 24)
    lon2d, lat2d = np.meshgrid(lon_gf, lat_gf)
    sst_vals = (
        290.0
        + 10.0 * np.cos(np.deg2rad(lat2d))
        + 2.0 * np.sin(np.deg2rad(lon2d))
    )
    sst_vals[5:7, 10:13] = np.nan
    sst_with_gaps = xr.DataArray(
        sst_vals,
        coords={"lat": lat_gf, "lon": lon_gf},
        dims=("lat", "lon"),
        name="sst",
    )

    lon_src = np.linspace(0.0, 180.0, 19)
    lat_src = np.linspace(-60.0, 60.0, 13)
    lon_dst = np.linspace(10.0, 170.0, 13)
    lat_dst = np.linspace(-50.0, 50.0, 9)
    precip_in = np.abs(rng.standard_normal((lon_src.size, lat_src.size))) + 1.0

    # Hybrid-sigma levels spanning ~100 hPa (top) to ~1000 hPa (surface)
    lev = np.arange(5)
    hyam = xr.DataArray(
        np.array([0.10, 0.15, 0.10, 0.05, 0.00], dtype=np.float64),
        coords={"lev": lev},
        dims=("lev",),
    )
    hybm = xr.DataArray(
        np.array([0.00, 0.15, 0.45, 0.75, 0.98], dtype=np.float64),
        coords={"lev": lev},
        dims=("lev",),
    )
    lat_h = np.array([-30.0, 0.0, 30.0])
    lon_h = np.array([0.0, 90.0, 180.0, 270.0])
    ps = xr.DataArray(
        np.full((lat_h.size, lon_h.size), 101325.0, dtype=np.float64),
        coords={"lat": lat_h, "lon": lon_h},
        dims=("lat", "lon"),
    )
    temp_profile = np.array([210.0, 235.0, 260.0, 280.0, 298.0], dtype=np.float64)
    temp_ml = xr.DataArray(
        np.broadcast_to(
            temp_profile[:, None, None], (lev.size, lat_h.size, lon_h.size)
        ).copy(),
        coords={"lev": lev, "lat": lat_h, "lon": lon_h},
        dims=("lev", "lat", "lon"),
    )

    return {
        "sst_with_gaps": sst_with_gaps,
        "lon_src": lon_src,
        "lat_src": lat_src,
        "lon_dst": lon_dst,
        "lat_dst": lat_dst,
        "precip_in": precip_in,
        "src_grid": Grid.from_degrees(lon_src, lat_src),
        "dst_grid": Grid.from_degrees(lon_dst, lat_dst),
        "temp_ml": temp_ml,
        "ps": ps,
        "hyam": hyam,
        "hybm": hybm,
    }


def _make_thermo_namespace(rng: np.random.Generator) -> dict[str, Any]:
    """Build realistic tropical sounding and coupled series in documented SI units."""
    p_mb = np.array(
        [
            1000.0,
            925.0,
            850.0,
            700.0,
            600.0,
            500.0,
            400.0,
            300.0,
            250.0,
            200.0,
            150.0,
            100.0,
            70.0,
            50.0,
        ],
        dtype=np.float32,
    )
    t_k = np.array(
        [
            300.0,
            295.5,
            291.0,
            282.5,
            275.5,
            267.5,
            256.5,
            241.5,
            232.0,
            220.5,
            207.0,
            196.0,
            198.0,
            205.0,
        ],
        dtype=np.float32,
    )
    q_kgkg = np.array(
        [
            0.018,
            0.015,
            0.012,
            0.007,
            0.0045,
            0.0025,
            0.0012,
            0.0004,
            0.00018,
            6e-5,
            2e-5,
            5e-6,
            3e-6,
            3e-6,
        ],
        dtype=np.float32,
    )
    u_prof = np.linspace(5.0, 40.0, p_mb.size, dtype=np.float64)
    t_prof = t_k.astype(np.float64)

    n = 100
    y_series = rng.standard_normal(n)
    x_series = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        x_series[i] = (
            0.5 * x_series[i - 1]
            + 0.6 * y_series[i - 1]
            + 0.2 * rng.standard_normal()
        )

    return {
        "sst_k": np.float32(302.15),
        "psl_pa": np.float32(101000.0),
        "p_mb": p_mb,
        "t_k": t_k,
        "q_kgkg": q_kgkg,
        "u_prof": u_prof,
        "t_prof": t_prof,
        "x_series": x_series,
        "y_series": y_series,
    }


def _execute_snippet(
    label: str,
    code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Execute one extracted docs/app.js Python snippet against live skyborn."""
    rng = np.random.default_rng(42)
    era5_ds = _make_era5_wind_dataset(rng)
    gpcp_da = _make_gpcp_precip(rng)

    def _fake_open_dataset(path: Any, *args: Any, **kwargs: Any) -> xr.Dataset:
        if str(path) == "era5_wind_200hpa.nc":
            return era5_ds
        raise AssertionError(
            f"Unexpected xr.open_dataset path in snippet {label}: {path!r}"
        )

    def _fake_open_dataarray(path: Any, *args: Any, **kwargs: Any) -> xr.DataArray:
        if str(path) == "gpcp_precip_monthly.nc":
            return gpcp_da
        raise AssertionError(
            f"Unexpected xr.open_dataarray path in snippet {label}: {path!r}"
        )

    monkeypatch.setattr(xr, "open_dataset", _fake_open_dataset)
    monkeypatch.setattr(xr, "open_dataarray", _fake_open_dataarray)

    plot_ns, fig = _make_plot_namespace(monkeypatch)
    interp_ns = _make_interp_namespace(rng)
    thermo_ns = _make_thermo_namespace(rng)

    era5_t2m_s2n = era5_ds["t"].values
    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "era5_t2m_s2n": era5_t2m_s2n,
        "gpcp_precip": gpcp_da,
        **plot_ns,
        **interp_ns,
        **thermo_ns,
    }

    try:
        exec(compile(code, label, "exec"), namespace)
    finally:
        plt.close(fig)
        plt.close("all")

    return namespace


def _assert_physical_sanity(code: str, ns: dict[str, Any]) -> None:
    """Assert physically valid outputs for whichever workflow a snippet exercised."""
    if "SpharmTransform" in code:
        assert 'lat_order="S2N"' in code or "lat_order='S2N'" in code
        assert np.all(np.isfinite(ns["spec"]))
        if "smooth" in ns:
            assert ns["smooth"].shape == (960, 1920)
            assert np.all(np.isfinite(ns["smooth"]))
    if "VectorWind" in code:
        for var_name in ("psi", "chi", "u_rot", "v_rot", "u_div", "v_div", "rws"):
            assert np.all(np.isfinite(ns[var_name].values))

    if "mann_kendall_xarray" in code:
        mk_ds = ns.get("mk", ns.get("res"))
        assert isinstance(mk_ds, xr.Dataset)
        assert "p" in mk_ds and "trend" in mk_ds
        assert np.all(np.isfinite(mk_ds["trend"].values))

    if "curly_vector(" in code:
        assert ns["cv"] is not None
    if "arrow_contour(" in code:
        assert ns["cs"] is not None

    if "gridfill(" in code:
        assert not np.any(np.isnan(ns["sst_filled"].values))
    if "regrid_array(" in code:
        assert ns["precip_out"].shape == ns["dst"].shape
        assert np.all(np.isfinite(ns["precip_out"]))
    if "interp_hybrid_to_pressure(" in code:
        temp_pl = ns["temp_pl"]
        assert isinstance(temp_pl, xr.DataArray)
        plev = np.asarray(temp_pl.coords["plev"].values, dtype=np.float64)
        # Pressure levels must be in Pascals (e.g., 85000, 50000, 20000 Pa), not hPa
        assert np.all(plev >= 10000.0), (
            f"Expected pressure levels in Pa, got {plev.tolist()}"
        )
        assert np.allclose(plev, [85000.0, 50000.0, 20000.0])
        assert np.all(np.isfinite(temp_pl.values))

    if "potential_intensity(" in code:
        pmin = float(np.asarray(ns["pmin"]).item())
        vmax = float(np.asarray(ns["vmax"]).item())
        ifl = int(np.asarray(ns["ifl"]).item())
        assert np.isfinite(pmin) and np.isfinite(vmax)
        assert ifl == 1
        assert 800.0 < pmin < 1050.0
        assert vmax > 0.0

    if "baroc_growth_rate(" in code:
        sigma = np.asarray(ns["sigma"], dtype=np.float64)
        assert np.all(np.isfinite(sigma))

    if "liang_causality(" in code:
        res = ns["res"]
        assert isinstance(res, dict)
        assert _LIANG_EXPECTED_KEYS.issubset(res.keys())
        assert np.isfinite(float(res["T21"]))
        assert np.isfinite(float(res["tau21"]))


def test_app_js_snippet_extraction_and_locale_parity() -> None:
    """All STAGE_PRESETS (EN/ZH) and CODE_SNIPPETS blocks extract with EN/ZH parity."""
    snippets = _load_app_js_snippets()
    # 4 STAGE_PRESETS * 2 locales (en, zh) + 5 CODE_SNIPPETS = 13 snippets
    assert len(snippets) == 13

    stage_snippets = snippets[:8]
    for idx in range(0, len(stage_snippets), 2):
        en_label, _, en_code = stage_snippets[idx]
        zh_label, _, zh_code = stage_snippets[idx + 1]
        assert en_code == zh_code, (
            f"STAGE_PRESETS EN ({en_label}) and ZH ({zh_label}) commands diverged"
        )


@pytest.mark.parametrize(
    ("label", "code"),
    [(label, code) for label, _, code in _load_app_js_snippets()],
    ids=[label for label, _, _ in _load_app_js_snippets()],
)
def test_homepage_snippet_executes_and_produces_valid_physics(
    label: str,
    code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every extracted homepage snippet runs against live skyborn with valid physics."""
    ns = _execute_snippet(label, code, monkeypatch)
    _assert_physical_sanity(code, ns)


@pytest.mark.parametrize(
    ("needle", "replacement", "expected_exc"),
    [
        ("regrid_array(precip_in)", "regrid(precip_in)", AttributeError),
        (
            "liang_causality(x_series, y_series)",
            "liang_causality(x_series, y_series, dt=1.0)",
            TypeError,
        ),
        (
            "pmin, vmax, ifl = potential_intensity(",
            "vmax, pmin, ifl, t0, otl = potential_intensity(",
            ValueError,
        ),
        (
            "new_levels=[85000.0, 50000.0, 20000.0]",
            "new_levels=[850, 500, 200]",
            AssertionError,
        ),
    ],
    ids=["broken-method", "unknown-kwarg", "wrong-unpack", "hpa-new-levels"],
)
def test_homepage_snippet_harness_catches_api_and_unit_regressions(
    needle: str,
    replacement: str,
    expected_exc: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broken method, kwarg, unpack count, or hPa level must fail the test harness."""
    snippets = _load_app_js_snippets()
    matching = [(label, code) for label, _, code in snippets if needle in code]
    assert matching, f"Expected to find {needle!r} in docs/app.js snippets"
    label, code = matching[-1]
    broken_code = code.replace(needle, replacement, 1)

    with pytest.raises(expected_exc):
        ns = _execute_snippet(label, broken_code, monkeypatch)
        _assert_physical_sanity(broken_code, ns)
