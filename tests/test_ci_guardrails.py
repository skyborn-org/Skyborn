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


def test_workflow_action_pins_accepts_sha_local_and_digest_docker():
    wf = (
        "name: CI\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        "    timeout-minutes: 15\n"
        "    steps:\n"
        "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        '      - uses: "actions/setup-python@'
        '6d4fd22b20465ccc0f7354476588e8df7c9ca0e0" # v7\n'
        "      - uses: ./.github/actions/setup-env\n"
        "      - uses: docker://alpine@sha256:"
        + "a" * 64
        + "\n"
        "      - run: |\n"
        "          uses: actions/checkout@v7\n"
        "  reusable:\n"
        "    uses: ./.github/workflows/shared.yml\n"
    )
    assert (
        _GUARDRAILS.check_workflow_action_pins_source(wf, ".github/workflows/ci.yml")
        == []
    )


def test_workflow_action_pins_rejects_mutable_tags_branches_and_unpinned_docker(
    tmp_path: pathlib.Path,
):
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "unpinned.yml").write_text(
        "name: Unpinned\n"
        "jobs:\n"
        "  publish:\n"
        "    runs-on: ubuntu-latest\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - uses: actions/checkout@v7\n"
        "      - uses: pypa/gh-action-pypi-publish@release/v1\n"
        "      - uses: actions/setup-python@3D3C42E5AAC5BA805825DA76410C181273BA90B1\n"
        "      - uses: docker://alpine:3.20\n",
        encoding="utf-8",
    )
    (wf_dir / "extra.yaml").write_text(
        "name: Extra\n"
        "jobs:\n"
        "  call:\n"
        "    uses: org/repo/.github/workflows/reusable.yml@main\n",
        encoding="utf-8",
    )
    errors = _GUARDRAILS.scan_workflow_action_pins(tmp_path)
    assert len(errors) == 5, errors
    assert any(
        ".github/workflows/unpinned.yml:7:" in err
        and "actions/checkout@v7" in err
        and "<owner>/<repo>@<40-hex-sha> # <version>" in err
        for err in errors
    )
    assert any(
        ".github/workflows/unpinned.yml:8:" in err and "release/v1" in err
        for err in errors
    )
    assert any(
        ".github/workflows/unpinned.yml:9:" in err for err in errors
    )
    assert any(
        ".github/workflows/unpinned.yml:10:" in err and "docker://alpine:3.20" in err
        for err in errors
    )
    assert any(
        ".github/workflows/extra.yaml:4:" in err and "reusable.yml@main" in err
        for err in errors
    )


def test_repo_workflows_pass_action_pin_guardrail():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    assert _GUARDRAILS.scan_workflow_action_pins(repo_root) == []


def test_workflow_supply_chain_guard_accepts_pinned_workflows(tmp_path: pathlib.Path):
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "pinned.yml").write_text(
        "name: Pinned\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        "          IMAGE=quay.io/pypa/manylinux_2_28_x86_64@sha256:8b07e7e2\n"
        "          curl --proto '=https' --tlsv1.2 -sSfL -o /tmp/a.tgz "
        "https://example.com/a.tgz\n"
        "          printf '%s  %s\\n' \"$SHA\" /tmp/a.tgz | sha256sum -c -\n"
        "          gh release download v1.7.12 --repo rhysd/actionlint "
        "--pattern '*.tar.gz'\n",
        encoding="utf-8",
    )
    assert _GUARDRAILS.scan_workflow_supply_chain(tmp_path) == []


def test_workflow_supply_chain_guard_rejects_unpinned_and_piped_downloads(
    tmp_path: pathlib.Path,
):
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "unsafe.yml").write_text(
        "name: Unsafe\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        "          docker pull quay.io/pypa/manylinux_2_28_x86_64:latest\n"
        "          curl --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\n"
        "          wget -qO- https://example.com/install.sh \\\n"
        "            | bash\n"
        "          gh release download --repo rhysd/actionlint "
        "--pattern '*_linux_amd64.tar.gz'\n",
        encoding="utf-8",
    )
    errors = _GUARDRAILS.scan_workflow_supply_chain(tmp_path)
    assert len(errors) == 4, errors
    assert any(":8:" in err and ":latest" in err for err in errors)
    assert any(":9:" in err and "curl/wget" in err for err in errors)
    assert any(":10:" in err and "curl/wget" in err for err in errors)
    assert any(":12:" in err and "gh release download" in err for err in errors)


def test_workflow_checkout_persist_credentials_accepts_false():
    wf = (
        "name: CI\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        "    timeout-minutes: 15\n"
        "    steps:\n"
        "      - name: Checkout repository\n"
        "        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "        with:\n"
        "          fetch-depth: 0\n"
        "          persist-credentials: false # do not write token to .git/config\n"
        "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "        with:\n"
        '          persist-credentials: "false"\n'
        "      - name: With before uses\n"
        "        with:\n"
        "          persist-credentials: false\n"
        "        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "      - run: |\n"
        "          - uses: actions/checkout@v7\n"
    )
    assert (
        _GUARDRAILS.check_workflow_checkout_persist_credentials_source(
            wf, ".github/workflows/ci.yml"
        )
        == []
    )


def test_workflow_checkout_persist_credentials_rejects_missing_and_true(
    tmp_path: pathlib.Path,
):
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "bad.yml").write_text(
        "name: Bad\n"
        "jobs:\n"
        "  check:\n"
        "    runs-on: ubuntu-latest\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - name: Missing with block\n"
        "        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "      - name: Missing persist-credentials\n"
        "        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "        with:\n"
        "          fetch-depth: 0\n"
        "      - name: Explicitly true\n"
        "        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "        with:\n"
        "          persist-credentials: true\n"
        "      - name: Wrong section\n"
        "        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "        env:\n"
        "          persist-credentials: false\n",
        encoding="utf-8",
    )
    errors = _GUARDRAILS.scan_workflow_checkout_persist_credentials(tmp_path)
    assert len(errors) == 4, errors
    assert any(
        ".github/workflows/bad.yml:8:" in err and "persist-credentials: false" in err
        for err in errors
    )
    assert any(
        ".github/workflows/bad.yml:10:" in err and "persist-credentials: false" in err
        for err in errors
    )
    assert any(
        ".github/workflows/bad.yml:16:" in err and "persist-credentials='true'" in err
        for err in errors
    )
    assert any(
        ".github/workflows/bad.yml:18:" in err and "persist-credentials: false" in err
        for err in errors
    )


def test_repo_workflows_pass_checkout_persist_credentials_guardrail():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    assert _GUARDRAILS.scan_workflow_checkout_persist_credentials(repo_root) == []
