"""Unit tests for tools/check_docs_integrity.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "tools" / "check_docs_integrity.py"


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_docs_integrity", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


docs_checker = _load_module()


def _create_valid_docs_tree(root: Path) -> Path:
    docs_dir = root / "docs"
    for rel in docs_checker.REQUIRED_FILES:
        target = docs_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".html":
            target.write_text("<html><body>ok</body></html>\n", encoding="utf-8")
        else:
            target.write_text("ok\n", encoding="utf-8")

    (docs_dir / "index.html").write_text(
        "\n".join(
            [
                (
                    "<!DOCTYPE html><html><head>"
                    '<link rel="stylesheet" href="styles.css?v=1"></head>'
                ),
                "<body>",
                '<a href="#top">Top</a>',
                '<a href="https://example.com/docs">External HTTPS</a>',
                '<a href="http://example.com/legacy">External HTTP</a>',
                '<a href="api.html#overview">API</a>',
                '<img src="assets/skyborn-logo.svg">',
                '<script src="app.js?rev=2#init"></script>',
                "</body></html>",
            ]
        ),
        encoding="utf-8",
    )
    (docs_dir / "tutorials" / "spharm_tutorial.html").write_text(
        '<html><body><a href="../index.html#home">Home</a>'
        '<img src="../assets/architecture.svg"></body></html>\n',
        encoding="utf-8",
    )
    return docs_dir


def test_valid_docs_tree_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs_dir = _create_valid_docs_tree(tmp_path)

    exit_code = docs_checker.main([str(docs_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert (
        "Verified 10 static HTML pages and 19 required assets cleanly." in captured.out
    )


def test_missing_required_asset_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs_dir = _create_valid_docs_tree(tmp_path)
    (docs_dir / "assets" / "benchmarks-dark.svg").unlink()

    exit_code = docs_checker.main([str(docs_dir)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert (
        "Missing required static docs file: assets/benchmarks-dark.svg" in captured.err
    )


def test_broken_local_href_and_src_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs_dir = _create_valid_docs_tree(tmp_path)
    (docs_dir / "api.html").write_text(
        '<html><body><a href="missing-page.html?tab=1#sec">Broken</a></body></html>\n',
        encoding="utf-8",
    )
    (docs_dir / "tutorials" / "gridfill_tutorial.html").write_text(
        '<html><body><img src="../assets/does-not-exist.svg"></body></html>\n',
        encoding="utf-8",
    )

    exit_code = docs_checker.main([str(docs_dir)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Broken local ref" in captured.err
    assert "missing-page.html" in captured.err
    assert "../assets/does-not-exist.svg" in captured.err


@pytest.mark.parametrize(
    ("rel_path", "forbidden_text"),
    [
        ("api.html", "<p>Legacy invlap helper</p>"),
        ("app.js", "// inverse_laplacian removed"),
        ("styles.css", "/* inv_lap */"),
        ("assets/architecture.svg", "<svg><text>逆拉普拉斯</text></svg>"),
    ],
)
def test_forbidden_text_match_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    rel_path: str,
    forbidden_text: str,
) -> None:
    docs_dir = _create_valid_docs_tree(tmp_path)
    (docs_dir / rel_path).write_text(forbidden_text, encoding="utf-8")

    exit_code = docs_checker.main([str(docs_dir)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Forbidden inverse-Laplacian reference" in captured.err
    assert rel_path in captured.err


def test_missing_docs_directory_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_dir = tmp_path / "nonexistent-docs"

    exit_code = docs_checker.main([str(missing_dir)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Docs directory does not exist" in captured.err
