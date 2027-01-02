#!/usr/bin/env python3
"""Static documentation integrity checks for GitHub Pages and CI."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

sys.dont_write_bytecode = True

REQUIRED_FILES: tuple[str, ...] = (
    ".nojekyll",
    "index.html",
    "api.html",
    "tutorials.html",
    "migration.html",
    "changelog.html",
    "styles.css",
    "app.js",
    "assets/skyborn-logo.svg",
    "assets/skyborn-tile-icon.svg",
    "assets/architecture.svg",
    "assets/architecture-dark.svg",
    "assets/benchmarks.svg",
    "assets/benchmarks-dark.svg",
    "tutorials/spharm_tutorial.html",
    "tutorials/windspharm_tutorial.html",
    "tutorials/mann_kendall_tutorial.html",
    "tutorials/gridfill_tutorial.html",
    "tutorials/skyborn_plot_gallery.html",
    "tutorials/ecs_emergent_constraints.html",
)

LOCAL_REF_RE = re.compile(r'(?:src|href)="([^"]+)"')
FORBIDDEN_PATTERN = re.compile(
    r"invlap|inverse.?laplac|inv_lap|逆拉普拉斯",
    re.IGNORECASE,
)
FORBIDDEN_FORTRAN_EXTRA_RE = re.compile(r"skyborn\[fortran\]", re.IGNORECASE)
FORBIDDEN_SPHINX_BUILD_RE = re.compile(
    r"\b(?:sphinx|sphinx-book-theme|sphinx-copybutton|myst-nb|myst-parser|nbsphinx)\b",
    re.IGNORECASE,
)
TEXT_SUFFIXES: frozenset[str] = frozenset(
    {".html", ".css", ".js", ".svg", ".md", ".rst", ".txt"}
)


def collect_html_files(docs_dir: Path) -> list[Path]:
    """Return sorted top-level and tutorial HTML files under ``docs_dir``."""
    return list(sorted(docs_dir.glob("*.html"))) + list(
        sorted((docs_dir / "tutorials").glob("*.html"))
    )


def _load_optional_extras(pyproject_path: Path) -> dict[str, list[str]]:
    """Load ``[project.optional-dependencies]`` from ``pyproject.toml``."""
    data: dict[str, Any] = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    raw_extras = project.get("optional-dependencies", {})
    return {
        str(name): [str(dep) for dep in deps]
        for name, deps in raw_extras.items()
        if isinstance(deps, list)
    }


def _extract_app_js_i18n_sections(app_js_text: str) -> tuple[str, str] | None:
    """Extract the English and Chinese blocks from ``I18N`` in ``docs/app.js``."""
    en_match = re.search(r"\ben\s*:\s*\{", app_js_text)
    zh_match = re.search(r"\bzh\s*:\s*\{", app_js_text)
    if en_match is None or zh_match is None or zh_match.start() <= en_match.start():
        return None
    end_match = re.search(r"\n\s*\};\s*\n", app_js_text[zh_match.start() :])
    zh_end = (
        zh_match.start() + end_match.start()
        if end_match is not None
        else len(app_js_text)
    )
    en_section = app_js_text[en_match.start() : zh_match.start()]
    zh_section = app_js_text[zh_match.start() : zh_end]
    return en_section, zh_section


def validate_optional_extras_parity(docs_dir: Path, pyproject_path: Path) -> list[str]:
    """Verify docs, bilingual app.js, and manifests stay in sync with pyproject.toml."""
    errors: list[str] = []
    extras = _load_optional_extras(pyproject_path)

    if "docs" in extras:
        errors.append(
            "Obsolete Sphinx 'docs' extra found in pyproject.toml "
            "[project.optional-dependencies]."
        )

    for extra_name, deps in extras.items():
        for dep in deps:
            if FORBIDDEN_SPHINX_BUILD_RE.search(dep):
                errors.append(
                    f"Forbidden Sphinx build dependency {dep!r} in pyproject.toml "
                    f"extra [{extra_name}]."
                )

    user_extras = [name for name in extras if name != "dev"]

    index_path = docs_dir / "index.html"
    if index_path.is_file():
        index_text = index_path.read_text(encoding="utf-8")
        for extra in user_extras:
            token = f"skyborn[{extra}]"
            if token not in index_text:
                errors.append(f"Missing optional extra '{token}' in {index_path}.")

    app_js_path = docs_dir / "app.js"
    if app_js_path.is_file():
        app_js_text = app_js_path.read_text(encoding="utf-8")
        sections = _extract_app_js_i18n_sections(app_js_text)
        if sections is None:
            errors.append(f"Unable to locate EN/ZH I18N sections in {app_js_path}.")
        else:
            en_section, zh_section = sections
            for extra in user_extras:
                token = f"skyborn[{extra}]"
                if token not in en_section:
                    errors.append(
                        f"Missing optional extra '{token}' in EN I18N of {app_js_path}."
                    )
                if token not in zh_section:
                    errors.append(
                        f"Missing optional extra '{token}' in ZH I18N of {app_js_path}."
                    )

    repo_root = pyproject_path.parent
    readme_path = repo_root / "README.md"
    if readme_path.is_file():
        readme_text = readme_path.read_text(encoding="utf-8")
        for extra in user_extras:
            token = f"skyborn[{extra}]"
            if token not in readme_text:
                errors.append(f"Missing optional extra '{token}' in {readme_path}.")

    legacy_docs_reqs = repo_root / "requirements" / "docs.txt"
    if legacy_docs_reqs.exists():
        errors.append(f"Obsolete Sphinx requirements file exists: {legacy_docs_reqs}.")

    env_path = repo_root / "environment.yml"
    if env_path.is_file():
        env_text = env_path.read_text(encoding="utf-8")
        if FORBIDDEN_SPHINX_BUILD_RE.search(env_text):
            errors.append(f"Forbidden Sphinx build reference in {env_path}.")

    src_dir = repo_root / "src"
    if src_dir.is_dir():
        for py_file in sorted(src_dir.rglob("*.py")):
            py_text = py_file.read_text(encoding="utf-8", errors="ignore")
            if FORBIDDEN_FORTRAN_EXTRA_RE.search(py_text):
                errors.append(f"Stale 'skyborn[fortran]' reference in {py_file}.")

    return errors


def validate_docs(
    docs_dir: Path,
    *,
    pyproject_path: Path | None = None,
) -> tuple[list[str], int]:
    """Validate required static docs assets, local refs, forbidden text, and parity.

    Returns a ``(errors, html_page_count)`` tuple.
    """
    if not docs_dir.is_dir():
        return [f"Docs directory does not exist: {docs_dir}"], 0

    errors: list[str] = []

    for rel in REQUIRED_FILES:
        if not (docs_dir / rel).exists():
            errors.append(f"Missing required static docs file: {rel}")

    html_files = collect_html_files(docs_dir)
    for page in html_files:
        text = page.read_text(encoding="utf-8")
        for attr in LOCAL_REF_RE.findall(text):
            if attr.startswith(("http://", "https://", "#")):
                continue
            clean = attr.split("#", 1)[0].split("?", 1)[0]
            if clean and not (page.parent / clean).resolve().exists():
                errors.append(f"Broken local ref in {page}: {clean}")

    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            content = path.read_text(encoding="utf-8", errors="ignore")
            if FORBIDDEN_PATTERN.search(content):
                errors.append(f"Forbidden inverse-Laplacian reference in {path}")
            if FORBIDDEN_FORTRAN_EXTRA_RE.search(content):
                errors.append(f"Stale 'skyborn[fortran]' reference in {path}")

    resolved_pyproject = (
        pyproject_path
        if pyproject_path is not None
        else docs_dir.resolve().parent / "pyproject.toml"
    )
    if resolved_pyproject.is_file():
        errors.extend(validate_optional_extras_parity(docs_dir, resolved_pyproject))

    return errors, len(html_files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "docs_dir",
        nargs="?",
        default="docs",
        help="Path to the static documentation root directory (default: docs).",
    )
    args = parser.parse_args(argv)
    docs_dir = Path(args.docs_dir)

    errors, html_count = validate_docs(docs_dir)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"Verified {html_count} static HTML pages and "
        f"{len(REQUIRED_FILES)} required assets cleanly."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
