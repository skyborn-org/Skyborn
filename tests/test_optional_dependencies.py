"""Tests for optional dependency packaging metadata and lazy import guards."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

import numpy as np
import pytest
import xarray as xr

from skyborn._optional import import_optional_dependency

REPO_ROOT = Path(__file__).resolve().parents[1]


class _BlockingFinder:
    """Meta-path finder that blocks imports matching any blocked prefix."""

    def __init__(self, blocked_prefixes: tuple[str, ...]):
        self._blocked_prefixes = blocked_prefixes

    def find_spec(self, fullname, path=None, target=None):
        if any(
            fullname == prefix or fullname.startswith(f"{prefix}.")
            for prefix in self._blocked_prefixes
        ):
            raise ModuleNotFoundError(f"No module named '{fullname}'", name=fullname)
        return None


@contextmanager
def _block_imports(*blocked_prefixes: str):
    """Temporarily block importing the specified top-level packages."""
    saved_modules = {
        name: mod
        for name, mod in sys.modules.items()
        if any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in blocked_prefixes
        )
    }
    for name in list(saved_modules):
        sys.modules.pop(name, None)

    finder = _BlockingFinder(blocked_prefixes)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        for name in list(sys.modules):
            if any(
                name == prefix or name.startswith(f"{prefix}.")
                for prefix in blocked_prefixes
            ):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


@contextmanager
def _isolated_modules(*prefixes: str):
    """Temporarily remove modules matching prefixes from sys.modules."""
    saved = {
        name: mod
        for name, mod in sys.modules.items()
        if any(name == p or name.startswith(f"{p}.") for p in prefixes)
    }
    for name in list(saved):
        sys.modules.pop(name, None)
    try:
        yield
    finally:
        for name in list(sys.modules):
            if any(name == p or name.startswith(f"{p}.") for p in prefixes):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_pyproject_core_and_optional_dependencies():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert deps == [
        "numpy",
        "pandas",
        "xarray",
        "scipy",
        "skyborn-plot>=0.2.7",
        "skyborn-spharm>=0.2.2",
        "skyborn-backend>=0.2.4",
    ]

    extras = pyproject["project"]["optional-dependencies"]
    assert extras["meteo"] == ["metpy"]
    assert extras["causality"] == ["statsmodels"]
    assert extras["dask"] == ["dask"]
    assert extras["regrid"] == ["scikit-learn"]
    assert set(extras["all"]) == {"metpy", "statsmodels", "dask", "scikit-learn"}
    for preserved in ("cdo", "grib", "dev"):
        assert preserved in extras
    assert "docs" not in extras
    for extra_deps in extras.values():
        assert not any("sphinx" in dep.lower() for dep in extra_deps)


def test_conda_recipe_excludes_unused_and_optional_run_deps():
    recipe_text = (REPO_ROOT / "recipe" / "meta.yaml").read_text("utf-8")
    in_run = False
    run_deps: list[str] = []
    for line in recipe_text.splitlines():
        stripped = line.strip()
        if stripped == "run:":
            in_run = True
            continue
        if in_run:
            if not stripped or not line.startswith("    "):
                break
            if stripped.startswith("- "):
                run_deps.append(stripped[2:].split()[0])

    for excluded in (
        "matplotlib-base",
        "netcdf4",
        "metpy",
        "tqdm",
        "statsmodels",
        "scikit-learn",
        "dask",
    ):
        assert excluded not in run_deps


def test_unused_get_f_regression_removed():
    import skyborn.calc.calculations as calculations

    assert not hasattr(calculations, "_get_f_regression")


def test_import_optional_dependency_error_message():
    with pytest.raises(ImportError) as exc_info:
        import_optional_dependency(
            "nonexistent_pkg_xyz.sub",
            extra="regrid",
            feature="nearest_neighbor_indices",
            package_name="scikit-learn",
        )
    msg = str(exc_info.value)
    assert "nearest_neighbor_indices" in msg
    assert "scikit-learn" in msg
    assert "pip install scikit-learn" in msg
    assert 'pip install "skyborn[regrid]"' in msg


def test_core_modules_import_cleanly_without_optional_extras():
    blocked = (
        "metpy",
        "statsmodels",
        "dask",
        "sklearn",
        "netCDF4",
        "tqdm",
    )
    target_modules = (
        "skyborn",
        "skyborn.calc",
        "skyborn.calc.causality",
        "skyborn.calc.mann_kendall",
        "skyborn.calc.ventilation",
        "skyborn.interp",
    )
    with _isolated_modules("skyborn"):
        with _block_imports(*blocked):
            for mod_name in target_modules:
                mod = importlib.import_module(mod_name)
                assert mod is not None


def test_calculate_theta_se_requires_meteo_extra():
    from skyborn.calc.calculations import calculate_theta_se

    with _block_imports("metpy"):
        with pytest.raises(ImportError, match=r'pip install "skyborn\[meteo\]"'):
            calculate_theta_se(300.0, 1000.0, 0.015, 20.0)


def test_absolute_vorticity_850_requires_meteo_extra():
    from skyborn.calc.ventilation.ventilation import absolute_vorticity_850

    lat = np.linspace(-20, 20, 5)
    lon = np.linspace(0, 20, 5)
    ds = xr.Dataset(
        {
            "U": (("level", "latitude", "longitude"), np.ones((1, 5, 5))),
            "V": (("level", "latitude", "longitude"), np.zeros((1, 5, 5))),
        },
        coords={"level": [850], "latitude": lat, "longitude": lon},
    )

    with _block_imports("metpy"):
        with pytest.raises(ImportError, match=r'pip install "skyborn\[meteo\]"'):
            absolute_vorticity_850(ds)


def test_causality_statsmodels_functions_require_causality_extra():
    from skyborn.calc.causality.core import (
        ar1_fit_evenly,
        granger_causality,
        liang_causality,
        sm_ar1_sim,
    )

    rng = np.random.default_rng(0)
    y1 = rng.standard_normal(40)
    y2 = rng.standard_normal(40)

    with _block_imports("statsmodels"):
        # Non-statsmodels path continues working
        result = liang_causality(y1, y2)
        assert result is not None

        with pytest.raises(ImportError, match=r'pip install "skyborn\[causality\]"'):
            granger_causality(y1, y2, maxlag=1, verbose=False)

        with pytest.raises(ImportError, match=r'pip install "skyborn\[causality\]"'):
            ar1_fit_evenly(y1)

        with pytest.raises(ImportError, match=r'pip install "skyborn\[causality\]"'):
            sm_ar1_sim(32, 4, 0.5, 1.0, backend="python")


def test_nearest_neighbor_indices_and_regridder_require_regrid_extra():
    from skyborn.interp.regridding import (
        Grid,
        NearestRegridder,
        nearest_neighbor_indices,
    )

    src = Grid.from_degrees(lon=np.linspace(0, 10, 4), lat=np.linspace(-10, 10, 3))
    tgt = Grid.from_degrees(lon=np.linspace(0, 10, 3), lat=np.linspace(-10, 10, 2))

    with _block_imports("sklearn"):
        with pytest.raises(ImportError, match=r'pip install "skyborn\[regrid\]"'):
            nearest_neighbor_indices(src, tgt)

        regridder = NearestRegridder(src, tgt)
        with pytest.raises(ImportError, match=r'pip install "skyborn\[regrid\]"'):
            _ = regridder.indices


def test_mann_kendall_eager_works_and_dask_chunked_requires_dask_extra():
    from skyborn.calc.mann_kendall import mann_kendall_xarray

    data = xr.DataArray(
        np.arange(60, dtype=np.float64).reshape(15, 2, 2),
        dims=("time", "lat", "lon"),
    )

    class _FakeChunkedArray(np.ndarray):
        chunks = ((15,), (1, 1), (2,))

    fake_chunked = data.values.view(_FakeChunkedArray)
    chunked_da = xr.DataArray(fake_chunked, dims=("time", "lat", "lon"))

    with _block_imports("dask"):
        eager_res = mann_kendall_xarray(data, dim="time")
        assert "trend" in eager_res

        with pytest.raises(ImportError, match=r'pip install "skyborn\[dask\]"'):
            mann_kendall_xarray(chunked_da, dim="time", use_dask=True)


def test_triple_to_grid_eager_works_and_chunked_requires_dask_extra():
    from skyborn.interp.triple_to_grid import triple_to_grid

    x_in = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    y_in = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    x_out = np.array([0.0, 1.5, 3.0], dtype=np.float64)
    y_out = np.array([0.0, 1.5, 3.0], dtype=np.float64)

    class _FakeChunkedArray(np.ndarray):
        chunks = ((4,),)

    fake_chunked = data.view(_FakeChunkedArray)
    chunked_da = xr.DataArray(fake_chunked, dims=("n",))

    with _block_imports("dask"):
        eager_grid = triple_to_grid(data, x_in, y_in, x_out, y_out)
        assert eager_grid.shape == (3, 3)

        with pytest.raises(ImportError, match=r'pip install "skyborn\[dask\]"'):
            triple_to_grid(chunked_da, x_in, y_in, x_out, y_out)


def test_packaging_manifests_and_workflows_match_pyproject():
    import skyborn

    assert not (REPO_ROOT / "requirements" / "docs.txt").exists()

    coverage_wf = (REPO_ROOT / ".github" / "workflows" / "test-coverage.yml").read_text(
        "utf-8"
    )
    assert 'pip install -e ".[dev]"' in coverage_wf
    assert "requirements/dev.txt" not in coverage_wf

    env_text = (REPO_ROOT / "environment.yml").read_text("utf-8")
    for required in (
        "pandas",
        "scipy",
        "skyborn-plot",
        "skyborn-spharm",
        "skyborn-backend",
    ):
        assert required in env_text
    for forbidden in (
        "sphinx",
        "myst-parser",
        "nbsphinx",
        "libblas",
        "liblapack",
        "pkg-config",
    ):
        assert forbidden not in env_text.lower()

    recipe_text = (REPO_ROOT / "recipe" / "meta.yaml").read_text("utf-8")
    assert f'set version = "{skyborn.__version__}"' in recipe_text
    assert "skyborn-org/Skyborn" in recipe_text
    assert "QianyeSu/Skyborn" not in recipe_text
    assert "noarch: python" in recipe_text
    assert "hatchling" in recipe_text
    for required in ("skyborn-plot", "skyborn-spharm", "skyborn-backend"):
        assert required in recipe_text
    for forbidden in (
        "compiler('c')",
        "compiler('fortran')",
        "cython",
        "meson",
        "ninja",
        "_spherepack",
        "tropopause_height",
    ):
        assert forbidden not in recipe_text.lower()


def test_no_stale_fortran_extra_in_source_and_docs_extras_parity():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    user_extras = [name for name in extras if name != "dev"]
    assert user_extras == ["meteo", "causality", "dask", "regrid", "all", "cdo", "grib"]

    for py_file in (REPO_ROOT / "src" / "skyborn").rglob("*.py"):
        text = py_file.read_text("utf-8")
        assert "skyborn[fortran]" not in text.lower(), f"Stale extra in {py_file}"

    trop_doc = (
        REPO_ROOT / "src" / "skyborn" / "calc" / "troposphere" / "core.py"
    ).read_text("utf-8")
    assert "skyborn-backend" in trop_doc

    readme_text = (REPO_ROOT / "README.md").read_text("utf-8")
    index_text = (REPO_ROOT / "docs" / "index.html").read_text("utf-8")
    app_js_text = (REPO_ROOT / "docs" / "app.js").read_text("utf-8")
    en_idx = app_js_text.index("en: {")
    zh_idx = app_js_text.index("zh: {")
    en_section = app_js_text[en_idx:zh_idx]
    zh_section = app_js_text[zh_idx:]

    for extra in user_extras:
        token = f"skyborn[{extra}]"
        assert token in readme_text, f"Missing {token} in README.md"
        assert token in index_text, f"Missing {token} in docs/index.html"
        assert token in en_section, f"Missing {token} in EN docs/app.js"
        assert token in zh_section, f"Missing {token} in ZH docs/app.js"

    api_html = (REPO_ROOT / "docs" / "api.html").read_text("utf-8")
    for extra in ("meteo", "causality", "dask", "regrid", "cdo"):
        assert f"skyborn[{extra}]" in api_html, f"Missing skyborn[{extra}] in api.html"
