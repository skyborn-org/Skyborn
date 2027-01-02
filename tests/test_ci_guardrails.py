"""Tests for CI waiver-ratchet guardrails in tools/check_ci_guardrails.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

_GUARDRAILS_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_ci_guardrails.py"
)
_SPEC = importlib.util.spec_from_file_location("check_ci_guardrails", _GUARDRAILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_GUARDRAILS = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _GUARDRAILS
_SPEC.loader.exec_module(_GUARDRAILS)


def _base_pyproject() -> str:
    return (
        "[tool.ruff.lint.per-file-ignores]\n"
        '"src/skyborn/ROF/model.py" = ["E501"]\n'
        "\n"
        "[[tool.mypy.overrides]]\n"
        'module = ["skyborn.calc.calculations"]\n'
        "ignore_errors = true\n"
    )


def test_waiver_ratchet_passes_when_unchanged():
    base = _base_pyproject()
    assert _GUARDRAILS.check_pyproject_waivers_text(base, base) == []


def test_waiver_ratchet_rejects_new_mypy_override():
    base = _base_pyproject()
    expanded = (
        "[tool.ruff.lint.per-file-ignores]\n"
        '"src/skyborn/ROF/model.py" = ["E501"]\n'
        "\n"
        "[[tool.mypy.overrides]]\n"
        'module = ["skyborn.calc.calculations", "skyborn.gradients"]\n'
        "ignore_errors = true\n"
    )
    errors = _GUARDRAILS.check_pyproject_waivers_text(expanded, base)
    assert any("skyborn.gradients" in err for err in errors)


def test_waiver_ratchet_rejects_readded_legacy_mypy_override_vs_base():
    base = _base_pyproject()
    readded = (
        "[tool.ruff.lint.per-file-ignores]\n"
        '"src/skyborn/ROF/model.py" = ["E501"]\n'
        "\n"
        "[[tool.mypy.overrides]]\n"
        'module = ["skyborn.calc.calculations", "skyborn.calc.GPI.core"]\n'
        "ignore_errors = true\n"
    )
    errors = _GUARDRAILS.check_pyproject_waivers_text(readded, base)
    assert any("ratchet regression" in err and "GPI.core" in err for err in errors)


def test_waiver_ratchet_rejects_directory_wide_ruff_glob():
    base = _base_pyproject()
    globbed = (
        "[tool.ruff.lint.per-file-ignores]\n"
        '"src/**" = ["E501"]\n'
        "\n"
        "[[tool.mypy.overrides]]\n"
        'module = ["skyborn.calc.calculations"]\n'
        "ignore_errors = true\n"
    )
    errors = _GUARDRAILS.check_pyproject_waivers_text(globbed, base)
    assert any("directory-wide glob ignore" in err for err in errors)


def test_waiver_ratchet_rejects_locked_ruff_rule():
    base = _base_pyproject()
    locked = (
        "[tool.ruff.lint.per-file-ignores]\n"
        '"src/skyborn/ROF/model.py" = ["E501", "F401"]\n'
        "\n"
        "[[tool.mypy.overrides]]\n"
        'module = ["skyborn.calc.calculations"]\n'
        "ignore_errors = true\n"
    )
    errors = _GUARDRAILS.check_pyproject_waivers_text(locked, base)
    assert any("locked rule F401" in err for err in errors)


def test_waiver_ratchet_rejects_new_per_file_ruff_ignore_vs_base():
    base = _base_pyproject()
    expanded = (
        "[tool.ruff.lint.per-file-ignores]\n"
        '"src/skyborn/ROF/model.py" = ["E501"]\n'
        '"src/skyborn/new_module.py" = ["E501"]\n'
        "\n"
        "[[tool.mypy.overrides]]\n"
        'module = ["skyborn.calc.calculations"]\n'
        "ignore_errors = true\n"
    )
    errors = _GUARDRAILS.check_pyproject_waivers_text(expanded, base)
    assert any("new_module.py" in err for err in errors)
