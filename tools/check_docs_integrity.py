#!/usr/bin/env python3
"""Static documentation integrity checks for GitHub Pages and CI."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

REQUIRED_FILES: tuple[str, ...] = (
    ".nojekyll",
    "index.html",
    "api.html",
    "tutorials.html",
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
TEXT_SUFFIXES: frozenset[str] = frozenset(
    {".html", ".css", ".js", ".svg", ".md", ".rst", ".txt"}
)


def collect_html_files(docs_dir: Path) -> list[Path]:
    """Return sorted top-level and tutorial HTML files under ``docs_dir``."""
    return list(sorted(docs_dir.glob("*.html"))) + list(
        sorted((docs_dir / "tutorials").glob("*.html"))
    )


def validate_docs(docs_dir: Path) -> tuple[list[str], int]:
    """Validate required static docs assets, local refs, and forbidden text.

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
