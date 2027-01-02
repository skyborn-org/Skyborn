"""Tests for the lightweight package root."""

import importlib
import subprocess
import sys
from contextlib import contextmanager

import pytest


@contextmanager
def _isolated_skyborn_imports():
    original_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "skyborn" or name.startswith("skyborn.")
    }

    for name in list(original_modules):
        sys.modules.pop(name, None)

    try:
        yield
    finally:
        for name in list(sys.modules):
            if name == "skyborn" or name.startswith("skyborn."):
                sys.modules.pop(name, None)
        sys.modules.update(original_modules)


def test_import_skyborn_does_not_preload_heavy_submodules():
    with _isolated_skyborn_imports():
        skyborn = importlib.import_module("skyborn")

        assert skyborn.__version__
        assert "skyborn.calc" not in sys.modules
        assert "skyborn.gridfill" not in sys.modules
        assert "skyborn.plot" not in sys.modules
        assert "skyborn.spharm" not in sys.modules
        assert "skyborn.windspharm" not in sys.modules


def test_legacy_top_level_export_resolves_lazily():
    with _isolated_skyborn_imports():
        skyborn = importlib.import_module("skyborn")

        from skyborn.calc.causality import liang_causality as calc_liang_causality
        from skyborn.causality import liang_causality

        assert skyborn.liang_causality is liang_causality
        assert calc_liang_causality is liang_causality
        assert "skyborn.causality" in sys.modules
        assert "skyborn.calc.causality" in sys.modules


def test_common_top_level_exports_do_not_import_entire_calc_package():
    with _isolated_skyborn_imports():
        skyborn = importlib.import_module("skyborn")

        from skyborn.calc.calculations import linear_regression

        assert skyborn.linear_regression is linear_regression
        assert "skyborn.calc.calculations" in sys.modules
        assert "skyborn.calc.geostrophic" not in sys.modules
        assert "skyborn.spharm" not in sys.modules
        assert "skyborn.windspharm" not in sys.modules


def test_import_skyborn_calc_does_not_preload_extension_subpackages():
    with _isolated_skyborn_imports():
        calc = importlib.import_module("skyborn.calc")

        assert "linear_regression" in dir(calc)
        assert "skyborn.calc.geostrophic" not in sys.modules
        assert "skyborn.calc.GPI" not in sys.modules
        assert "skyborn.calc.troposphere" not in sys.modules
        assert "skyborn.spharm" not in sys.modules
        assert "skyborn.windspharm" not in sys.modules


def test_calc_lazy_exports_resolve_submodules_and_objects():
    with _isolated_skyborn_imports():
        calc = importlib.import_module("skyborn.calc")

        geostrophic_module = calc.geostrophic
        assert geostrophic_module.__name__ == "skyborn.calc.geostrophic"
        assert "skyborn.calc.geostrophic" in sys.modules

        from skyborn.calc.calculations import pearson_correlation

        assert calc.pearson_correlation is pearson_correlation
        assert "skyborn.calc.calculations" in sys.modules


def test_calc_causality_lazy_exports_resolve():
    with _isolated_skyborn_imports():
        calc = importlib.import_module("skyborn.calc")

        causality_module = calc.causality
        assert causality_module.__name__ == "skyborn.calc.causality"
        assert calc.liang is causality_module.liang


def test_calc_unknown_attribute_raises_attribute_error():
    with _isolated_skyborn_imports():
        calc = importlib.import_module("skyborn.calc")

        try:
            calc.this_does_not_exist
        except AttributeError as exc:
            assert "this_does_not_exist" in str(exc)
        else:
            raise AssertionError("Expected AttributeError for unknown calc attribute")


@contextmanager
def _isolated_plot_imports():
    original_modules = {
        name: module
        for name, module in sys.modules.items()
        if name in {"skyborn", "skybornplot"}
        or name.startswith(("skyborn.", "skybornplot."))
    }
    original_meta_path = list(sys.meta_path)

    for name in list(original_modules):
        sys.modules.pop(name, None)

    try:
        yield
    finally:
        for name in list(sys.modules):
            if name in {"skyborn", "skybornplot"} or name.startswith(
                ("skyborn.", "skybornplot.")
            ):
                sys.modules.pop(name, None)
        sys.modules.update(original_modules)
        sys.meta_path[:] = original_meta_path


def test_skyborn_plot_exports_match_skybornplot_and_stay_lazy():
    with _isolated_plot_imports():
        plot = importlib.import_module("skyborn.plot")
        skybornplot = importlib.import_module("skybornplot")

        assert plot.__all__ == list(skybornplot.__all__)

        plot_dir = dir(plot)
        for name in (
            "streamline",
            "geo_raster",
            "lic_plot",
            "repel_labels",
            "split_vertical_axes",
        ):
            assert name in plot_dir

        for submodule in (
            "skybornplot.contour",
            "skybornplot.lic",
            "skybornplot.plotting",
            "skybornplot.raster",
            "skybornplot.scatter",
            "skybornplot.streamline",
            "skybornplot.text",
            "skybornplot.vector",
            "skyborn.plot.streamline",
            "skyborn.plot.vector",
        ):
            assert submodule not in sys.modules


def test_skyborn_plot_submodule_imports_do_not_shadow_exported_callables():
    with _isolated_plot_imports():
        plot = importlib.import_module("skyborn.plot")
        skybornplot = importlib.import_module("skybornplot")

        streamline_mod = importlib.import_module("skyborn.plot.streamline")
        assert sys.modules["skyborn.plot.streamline"] is streamline_mod
        assert callable(plot.streamline)
        assert plot.streamline is skybornplot.streamline
        assert plot.streamline is streamline_mod.streamline

        scatter_mod = importlib.import_module("skyborn.plot.scatter")
        assert sys.modules["skyborn.plot.scatter"] is scatter_mod
        assert callable(plot.scatter)
        assert plot.scatter is skybornplot.scatter
        assert plot.scatter is scatter_mod.scatter


def test_skyborn_plot_unknown_attribute_raises_attribute_error():
    with _isolated_plot_imports():
        plot = importlib.import_module("skyborn.plot")

        try:
            plot.this_does_not_exist
        except AttributeError as exc:
            assert "skyborn.plot" in str(exc)
            assert "this_does_not_exist" in str(exc)
        else:
            raise AssertionError("Expected AttributeError for unknown plot attribute")


@contextmanager
def _isolated_companion_imports(blocked_roots: tuple[str, ...] = ()):
    tracked_roots = (
        "skyborn",
        "skybornplot",
        "skybornspharm",
        "skybornbackend",
        "skyborn_cdo",
    )
    prefixes = tuple(f"{root}." for root in tracked_roots)
    original_modules = {
        name: module
        for name, module in sys.modules.items()
        if name in tracked_roots or name.startswith(prefixes)
    }
    original_meta_path = list(sys.meta_path)

    for name in list(original_modules):
        sys.modules.pop(name, None)
    for root in blocked_roots:
        sys.modules[root] = None

    try:
        yield
    finally:
        for name in list(sys.modules):
            if name in tracked_roots or name.startswith(prefixes):
                sys.modules.pop(name, None)
        sys.modules.update(original_modules)
        sys.meta_path[:] = original_meta_path


def test_top_level_restored_namespaces_resolve_lazily():
    with _isolated_skyborn_imports():
        skyborn = importlib.import_module("skyborn")

        top_dir = dir(skyborn)
        for name in ("cdo", "gradients", "causality"):
            assert name in top_dir
            assert f"skyborn.{name}" not in sys.modules

        gradients_mod = skyborn.gradients
        assert gradients_mod.__name__ == "skyborn.gradients"
        assert "skyborn.gradients" in sys.modules
        assert "skyborn.plot" not in sys.modules
        assert "skyborn.spharm" not in sys.modules

        causality_mod = skyborn.causality
        assert causality_mod.__name__ == "skyborn.causality"
        assert "skyborn.causality" in sys.modules


def test_top_level_cdo_raises_actionable_import_error_when_missing():
    with _isolated_companion_imports(blocked_roots=("skyborn_cdo",)):
        skyborn = importlib.import_module("skyborn")

        with pytest.raises(ImportError) as exc_info:
            _ = skyborn.cdo

        message = str(exc_info.value)
        assert "skyborn.cdo" in message
        assert "skyborn-cdo" in message
        assert "pip install skyborn-cdo" in message


def test_calc_filter_and_geostrophic_xarray_resolve_lazily():
    with _isolated_skyborn_imports():
        skyborn = importlib.import_module("skyborn")
        calc = skyborn.calc

        assert "filter" in dir(calc)
        assert "skyborn.calc.filter" not in sys.modules

        filter_mod = calc.filter
        assert filter_mod.__name__ == "skyborn.calc.filter"
        assert "skyborn.calc.filter" in sys.modules
        assert "skyborn.calc.filter.lanczos" not in sys.modules

        geostrophic_mod = calc.geostrophic
        assert "xarray" in dir(geostrophic_mod)
        assert "xarray" in geostrophic_mod.__all__
        assert "geostrophic_direction" not in (geostrophic_mod.__doc__ or "")
        assert "skyborn.calc.geostrophic.xarray" not in sys.modules

        geostrophic_xr = geostrophic_mod.xarray
        assert geostrophic_xr.__name__ == "skyborn.calc.geostrophic.xarray"
        assert "skyborn.calc.geostrophic.xarray" in sys.modules

        with pytest.raises(AttributeError, match="does_not_exist"):
            _ = geostrophic_mod.does_not_exist


def test_import_skyborn_plot_does_not_trigger_matplotlib_in_fresh_process():
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, skyborn.plot; "
                "assert 'matplotlib' not in sys.modules, 'matplotlib eagerly imported'"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_missing_skyborn_plot_raises_actionable_module_not_found_error():
    with _isolated_companion_imports(blocked_roots=("skybornplot",)):
        skyborn = importlib.import_module("skyborn")

        with pytest.raises(ModuleNotFoundError) as attr_exc:
            _ = skyborn.plot.curly_vector
        attr_msg = str(attr_exc.value)
        assert isinstance(attr_exc.value, ImportError)
        assert "skyborn.plot" in attr_msg
        assert "skyborn-plot" in attr_msg
        assert "pip install skyborn-plot" in attr_msg

        with pytest.raises(ModuleNotFoundError) as submod_exc:
            importlib.import_module("skyborn.plot.vector")
        submod_msg = str(submod_exc.value)
        assert "skyborn.plot" in submod_msg
        assert "skyborn-plot" in submod_msg
        assert "pip install skyborn-plot" in submod_msg


def test_missing_skyborn_spharm_raises_actionable_module_not_found_error():
    with _isolated_companion_imports(blocked_roots=("skybornspharm",)):
        with pytest.raises(ModuleNotFoundError) as exc_info:
            importlib.import_module("skyborn.spharm")

        message = str(exc_info.value)
        assert isinstance(exc_info.value, ImportError)
        assert "skyborn.spharm" in message
        assert "skyborn-spharm" in message
        assert "pip install skyborn-spharm" in message


def test_package_alias_finder_raises_actionable_error_for_missing_companions():
    with _isolated_companion_imports(
        blocked_roots=("skybornplot", "skybornspharm", "skybornbackend")
    ):
        alias_mod = importlib.import_module("skyborn._package_alias")
        finder = alias_mod._SubpackageAliasFinder()
        finder.register(
            "skyborn.plot",
            "skybornplot",
            distribution="skyborn-plot",
            install_hint="pip install skyborn-plot",
        )
        finder.register(
            "skyborn.spharm",
            "skybornspharm",
            distribution="skyborn-spharm",
            install_hint="pip install skyborn-spharm",
        )
        finder.register_exact(
            "skyborn.calc.geostrophic.geostrophicwind",
            "skybornbackend.calc.geostrophic.geostrophicwind",
            distribution="skyborn-backend",
            install_hint="pip install skyborn-backend",
        )

        cases = (
            ("skyborn.plot.vector", "skyborn-plot", "pip install skyborn-plot"),
            (
                "skyborn.spharm.spherical_harmonics",
                "skyborn-spharm",
                "pip install skyborn-spharm",
            ),
            (
                "skyborn.calc.geostrophic.geostrophicwind",
                "skyborn-backend",
                "pip install skyborn-backend",
            ),
        )
        for fullname, dist_name, pip_cmd in cases:
            with pytest.raises(ModuleNotFoundError) as exc_info:
                finder.find_spec(fullname)
            message = str(exc_info.value)
            assert isinstance(exc_info.value, ImportError)
            assert fullname in message
            assert dist_name in message
            assert pip_cmd in message

        with pytest.raises(ModuleNotFoundError) as helper_exc:
            alias_mod.import_companion_module(
                "skybornbackend.interp.regrid",
                alias_name="skyborn.interp.regrid",
            )
        helper_msg = str(helper_exc.value)
        assert "skyborn.interp.regrid" in helper_msg
        assert "skyborn-backend" in helper_msg
        assert "pip install skyborn-backend" in helper_msg
