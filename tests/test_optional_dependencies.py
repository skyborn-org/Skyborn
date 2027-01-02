"""Tests for trimmed core dependencies and optional-extra ImportError hints."""

from __future__ import annotations

import builtins
import importlib
import pathlib
import re
import sys

import numpy as np
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

EXPECTED_CORE_PACKAGES = {
    "numpy",
    "pandas",
    "xarray",
    "scipy",
    "dask",
    "skyborn-spharm",
    "skyborn-backend",
}

REMOVED_CORE_PACKAGES = {
    "netcdf4",
    "tqdm",
    "matplotlib",
    "matplotlib-base",
    "skyborn-plot",
    "statsmodels",
    "scikit-learn",
    "metpy",
}


def _normalize_pkg_name(spec: str) -> str:
    """Extract lowercase package name from a requirement spec string."""
    match = re.match(r"^\s*([A-Za-z0-9_.-]+)", spec)
    assert match is not None, f"Could not parse requirement spec: {spec!r}"
    return match.group(1).lower().replace("_", "-")


def _block_imports(monkeypatch: pytest.MonkeyPatch, blocked_roots: tuple[str, ...]):
    """Block importing any module whose top-level package is in blocked_roots."""
    real_import = builtins.__import__

    for name in list(sys.modules):
        top = name.split(".", 1)[0]
        if top in blocked_roots:
            monkeypatch.delitem(sys.modules, name, raising=False)

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in blocked_roots:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


class TestPackagingDependencies:
    """Verify core dependency trimming across pyproject.toml, requirements, and conda."""

    def test_pyproject_core_dependencies_and_optional_extras(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = data["project"]["dependencies"]
        dep_names = {_normalize_pkg_name(dep) for dep in deps}

        assert len(deps) == 7
        assert dep_names == EXPECTED_CORE_PACKAGES
        assert dep_names.isdisjoint(REMOVED_CORE_PACKAGES)

        extras = data["project"]["optional-dependencies"]
        for expected_extra in ("plot", "stats", "cdo", "grib", "all", "dev", "docs"):
            assert expected_extra in extras

        plot_names = {_normalize_pkg_name(dep) for dep in extras["plot"]}
        assert plot_names == {"skyborn-plot", "matplotlib"}

        stats_names = {_normalize_pkg_name(dep) for dep in extras["stats"]}
        assert stats_names == {"statsmodels", "scikit-learn", "metpy"}

        all_spec = " ".join(extras["all"])
        for extra in ("plot", "stats", "cdo", "grib"):
            assert extra in all_spec

    def test_requirements_base_matches_core_dependencies(self):
        lines = [
            line.strip()
            for line in (REPO_ROOT / "requirements/base.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        names = {_normalize_pkg_name(line) for line in lines}
        assert len(lines) == 7
        assert names == EXPECTED_CORE_PACKAGES
        assert names.isdisjoint(REMOVED_CORE_PACKAGES)

    def test_conda_recipe_run_requirements_match_core_dependencies(self):
        text = (REPO_ROOT / "recipe/meta.yaml").read_text(encoding="utf-8")
        match = re.search(
            r"^\s*run:\s*\n((?:\s+-\s+.+\n)+)", text, flags=re.MULTILINE
        )
        assert match is not None, "Could not locate requirements.run in recipe/meta.yaml"

        run_items = [
            line.strip().lstrip("-").strip()
            for line in match.group(1).splitlines()
            if line.strip()
        ]
        run_names = {_normalize_pkg_name(item) for item in run_items} - {"python"}
        assert len(run_names) == 7
        assert run_names == EXPECTED_CORE_PACKAGES
        assert run_names.isdisjoint(REMOVED_CORE_PACKAGES)


class TestOptionalImportErrorHints:
    """Verify every optional import path emits an actionable pip install hint."""

    def test_skyborn_plot_missing_raises_install_hint(self, monkeypatch):
        for name in list(sys.modules):
            if name in {"skyborn.plot", "skybornplot"} or name.startswith(
                ("skyborn.plot.", "skybornplot.")
            ):
                monkeypatch.delitem(sys.modules, name, raising=False)
        _block_imports(monkeypatch, ("skybornplot",))

        with pytest.raises(ImportError, match=r'pip install "skyborn\[plot\]"'):
            importlib.import_module("skyborn.plot")

    def test_causality_liang_works_and_statsmodels_helpers_raise_hint(
        self, monkeypatch
    ):
        for name in list(sys.modules):
            if name == "skyborn.calc.causality" or name.startswith(
                "skyborn.calc.causality."
            ):
                monkeypatch.delitem(sys.modules, name, raising=False)
        _block_imports(monkeypatch, ("statsmodels",))

        causality_core = importlib.import_module("skyborn.calc.causality.core")
        rng = np.random.default_rng(0)
        y1 = rng.standard_normal(40)
        y2 = rng.standard_normal(40)

        # Liang causality must work without statsmodels.
        result = causality_core.liang(y1, y2)
        assert np.isfinite(result["T21"])
        assert np.isfinite(result["tau21"])

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            causality_core.granger_causality(y1, y2, maxlag=1, verbose=False)

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            causality_core.ar1_fit_evenly(y1)

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            causality_core.sm_ar1_sim(20, 4, 0.5, 1.0, backend="python")

    def test_calculations_metpy_and_sklearn_helpers_raise_hint(self, monkeypatch):
        import skyborn.calc.calculations as calc_mod

        _block_imports(monkeypatch, ("metpy", "sklearn"))

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            calc_mod._get_metpy_calc()

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            calc_mod._get_metpy_units()

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            calc_mod._get_f_regression()

    def test_ventilation_metpy_helper_raises_hint(self, monkeypatch):
        import skyborn.calc.ventilation.ventilation as vent_mod

        _block_imports(monkeypatch, ("metpy",))

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            vent_mod._get_metpy_calc()

    def test_units_registry_metpy_helper_raises_hint(self, monkeypatch):
        import skyborn._units as units_mod

        monkeypatch.setattr(units_mod, "_UNITS_REGISTRY", None)
        _block_imports(monkeypatch, ("metpy",))

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            units_mod.get_unit_registry()

    def test_regridding_balltree_fallback_raises_hint(self, monkeypatch):
        import skyborn.interp.regridding as regrid_mod

        monkeypatch.setattr(regrid_mod, "_ENABLE_NATIVE_NEAREST", False)
        _block_imports(monkeypatch, ("sklearn",))

        src = regrid_mod.Grid.from_degrees(
            lon=np.array([0.0, 10.0]), lat=np.array([0.0, 10.0])
        )
        tgt = regrid_mod.Grid.from_degrees(
            lon=np.array([5.0]), lat=np.array([5.0])
        )

        with pytest.raises(ImportError, match=r'pip install "skyborn\[stats\]"'):
            regrid_mod.nearest_neighbor_indices(src, tgt)
