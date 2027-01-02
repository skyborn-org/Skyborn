#!/usr/bin/env python3
"""Synchronize and validate shared docs header and footer navigation from a manifest."""

from __future__ import annotations

import argparse
import fnmatch
import html
import json
import pathlib
import re
import sys
from typing import Any

sys.dont_write_bytecode = True

TOPBAR_START = "<!-- NAV:TOPBAR:START -->"
TOPBAR_END = "<!-- NAV:TOPBAR:END -->"
FOOTER_START = "<!-- NAV:FOOTER:START -->"
FOOTER_END = "<!-- NAV:FOOTER:END -->"

TOPBAR_NAV_RE = re.compile(
    r'(<nav\b[^>]*class="[^"]*\btopbar-nav\b[^"]*"[^>]*>)(.*?)(</nav>)',
    re.DOTALL,
)
FOOTER_LINKS_RE = re.compile(
    r'(<div\b[^>]*class="[^"]*\bfooter-links\b[^"]*"[^>]*>)(.*?)(</div>)',
    re.DOTALL,
)


def load_manifest(manifest_path: pathlib.Path) -> dict[str, Any]:
    """Load and minimally validate the navigation manifest JSON."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest '{manifest_path}' must contain a JSON object.")
    for section in ("topbar", "footer"):
        items = data.get(section)
        if not isinstance(items, list) or not items:
            raise ValueError(
                f"Manifest '{manifest_path}' must define non-empty '{section}' list."
            )
        for item in items:
            for field in ("id", "href", "i18nKey", "en", "zh"):
                if not isinstance(item.get(field), str) or not item[field]:
                    raise ValueError(
                        f"Manifest '{manifest_path}' {section} item "
                        f"missing string field '{field}'."
                    )
    return data


def discover_html_pages(docs_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return all static HTML pages under docs/ excluding Sphinx docs/source/."""
    pages: list[pathlib.Path] = []
    for path in sorted(docs_dir.rglob("*.html")):
        rel_parts = path.relative_to(docs_dir).parts
        if "source" in rel_parts:
            continue
        pages.append(path)
    return pages


def _relative_prefix(rel_path: pathlib.PurePosixPath) -> str:
    depth = len(rel_parts) - 1 if (rel_parts := rel_path.parts) else 0
    return "../" * depth


def _resolve_href(href: str, prefix: str, *, external: bool = False) -> str:
    if external or href.startswith(("http://", "https://", "#", "mailto:")):
        return href
    return f"{prefix}{href}"


def _is_active_item(item: dict[str, Any], rel_posix: str) -> bool:
    patterns = item.get("activeFor") or []
    return any(fnmatch.fnmatch(rel_posix, pat) for pat in patterns)


def render_topbar_links(
    manifest: dict[str, Any],
    rel_posix: str,
    indent: str,
) -> str:
    """Render canonical topbar anchor tags for a given page relative to docs/."""
    prefix = _relative_prefix(pathlib.PurePosixPath(rel_posix))
    lines = [f"{indent}{TOPBAR_START}"]
    for item in manifest["topbar"]:
        external = bool(item.get("external", False))
        href = _resolve_href(item["href"], prefix, external=external)
        is_active = _is_active_item(item, rel_posix)
        classes = "nav-link hud-label is-active" if is_active else "nav-link hud-label"
        attrs = [
            f'href="{html.escape(href, quote=True)}"',
            f'class="{classes}"',
        ]
        if is_active:
            attrs.append('aria-current="page"')
        if external:
            attrs.append('target="_blank"')
            attrs.append('rel="noopener noreferrer"')
            i18n_key = html.escape(item["i18nKey"], quote=True)
            label = html.escape(item["en"])
            lines.append(
                f"{indent}<a {' '.join(attrs)}>"
                f'<span data-i18n="{i18n_key}">{label}</span>'
                '<span class="sr-only" data-en=" (opens in new tab)" '
                'data-zh="（在新标签页打开）"> (opens in new tab)</span></a>'
            )
        else:
            attrs.append(f'data-i18n="{html.escape(item["i18nKey"], quote=True)}"')
            label = html.escape(item["en"])
            lines.append(f"{indent}<a {' '.join(attrs)}>{label}</a>")
    lines.append(f"{indent}{TOPBAR_END}")
    return "\n".join(lines)


def render_footer_links(
    manifest: dict[str, Any],
    rel_posix: str,
    indent: str,
) -> str:
    """Render canonical shared footer anchor tags for a given page relative to docs/."""
    prefix = _relative_prefix(pathlib.PurePosixPath(rel_posix))
    lines = [f"{indent}{FOOTER_START}"]
    for item in manifest["footer"]:
        external = bool(item.get("external", False))
        href = _resolve_href(item["href"], prefix, external=external)
        attrs = [f'href="{html.escape(href, quote=True)}"']
        if external:
            attrs.append('target="_blank"')
            attrs.append('rel="noopener noreferrer"')
            i18n_key = html.escape(item["i18nKey"], quote=True)
            label = html.escape(item["en"])
            lines.append(
                f"{indent}<a {' '.join(attrs)}>"
                f'<span data-i18n="{i18n_key}">{label}</span>'
                '<span class="sr-only" data-en=" (opens in new tab)" '
                'data-zh="（在新标签页打开）"> (opens in new tab)</span></a>'
            )
        else:
            attrs.append(f'data-i18n="{html.escape(item["i18nKey"], quote=True)}"')
            label = html.escape(item["en"])
            lines.append(f"{indent}<a {' '.join(attrs)}>{label}</a>")
    lines.append(f"{indent}{FOOTER_END}")
    return "\n".join(lines)


def _detect_indent(block: str, marker: str, default: str = "          ") -> str:
    match = re.search(rf"(?m)^([ \t]*){re.escape(marker)}", block)
    if match:
        return match.group(1)
    anchor_match = re.search(r"(?m)^([ \t]*)<a\b", block)
    if anchor_match:
        return anchor_match.group(1)
    return default


def _replace_delimited_block(
    container_inner: str,
    start_marker: str,
    end_marker: str,
    replacement: str,
    *,
    allow_trailing: bool,
) -> tuple[str | None, str | None]:
    """Replace a delimited block inside a container and validate surrounding content."""
    pattern = re.compile(
        rf"^[ \t]*{re.escape(start_marker)}.*?^[ \t]*{re.escape(end_marker)}",
        re.DOTALL | re.MULTILINE,
    )
    matches = list(pattern.finditer(container_inner))
    if len(matches) != 1:
        return None, (
            f"expected exactly 1 {start_marker} ... {end_marker} block, "
            f"found {len(matches)}"
        )

    m = matches[0]
    before = container_inner[: m.start()]
    after = container_inner[m.end() :]
    if before.strip():
        return None, f"unexpected content before {start_marker}: {before.strip()!r}"
    if not allow_trailing and after.strip():
        return None, f"unexpected content after {end_marker}: {after.strip()!r}"

    updated = before + replacement + after
    return updated, None


def sync_page_content(
    content: str,
    rel_posix: str,
    manifest: dict[str, Any],
) -> tuple[str, list[str]]:
    """Return synchronized HTML content and any structural errors for one page."""
    errors: list[str] = []
    updated = content

    topbar_match = TOPBAR_NAV_RE.search(updated)
    if not topbar_match:
        errors.append(f'{rel_posix}: missing <nav class="topbar-nav"> element')
    else:
        inner = topbar_match.group(2)
        indent = _detect_indent(inner, TOPBAR_START)
        expected_topbar = render_topbar_links(manifest, rel_posix, indent)
        new_inner, err = _replace_delimited_block(
            inner,
            TOPBAR_START,
            TOPBAR_END,
            expected_topbar,
            allow_trailing=False,
        )
        if err:
            errors.append(f"{rel_posix}: topbar-nav {err}")
        elif new_inner is not None:
            updated = (
                updated[: topbar_match.start(2)]
                + new_inner
                + updated[topbar_match.end(2) :]
            )

    footer_match = FOOTER_LINKS_RE.search(updated)
    if not footer_match:
        errors.append(f'{rel_posix}: missing <div class="footer-links"> element')
    else:
        inner = footer_match.group(2)
        indent = _detect_indent(inner, FOOTER_START)
        expected_footer = render_footer_links(manifest, rel_posix, indent)
        new_inner, err = _replace_delimited_block(
            inner,
            FOOTER_START,
            FOOTER_END,
            expected_footer,
            allow_trailing=True,
        )
        if err:
            errors.append(f"{rel_posix}: footer-links {err}")
        elif new_inner is not None:
            updated = (
                updated[: footer_match.start(2)]
                + new_inner
                + updated[footer_match.end(2) :]
            )

    return updated, errors


def _parse_i18n_block(js_source: str, lang: str) -> dict[str, str]:
    """Extract single-quoted key/value pairs from I18N.<lang> in docs/app.js."""
    i18n_match = re.search(r"var\s+I18N\s*=\s*\{(.*?)\n\s*\};", js_source, re.DOTALL)
    if not i18n_match:
        return {}
    body = i18n_match.group(1)
    lang_match = re.search(
        rf"\b{re.escape(lang)}\s*:\s*\{{(.*?)\n\s*\}}",
        body,
        re.DOTALL,
    )
    if not lang_match:
        return {}
    entries: dict[str, str] = {}
    for key, val in re.findall(
        r"'([^']+)'\s*:\s*'((?:\\.|[^'\\])*)'",
        lang_match.group(1),
    ):
        entries[key] = val.replace("\\'", "'")
    return entries


def check_app_js_i18n(
    app_js_path: pathlib.Path,
    manifest: dict[str, Any],
) -> list[str]:
    """Verify docs/app.js I18N entries match canonical manifest labels."""
    if not app_js_path.is_file():
        return [f"Missing {app_js_path.as_posix()}"]
    source = app_js_path.read_text(encoding="utf-8")
    en_dict = _parse_i18n_block(source, "en")
    zh_dict = _parse_i18n_block(source, "zh")

    errors: list[str] = []
    for section in ("topbar", "footer"):
        for item in manifest[section]:
            key = item["i18nKey"]
            if en_dict.get(key) != item["en"]:
                errors.append(
                    f"docs/app.js I18N.en['{key}'] = {en_dict.get(key)!r}, "
                    f"expected {item['en']!r} from manifest"
                )
            if zh_dict.get(key) != item["zh"]:
                errors.append(
                    f"docs/app.js I18N.zh['{key}'] = {zh_dict.get(key)!r}, "
                    f"expected {item['zh']!r} from manifest"
                )
    return errors


def run_sync(
    docs_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    *,
    check: bool = False,
) -> tuple[int, list[str], list[str]]:
    """Run synchronization or validation across all docs HTML pages."""
    manifest = load_manifest(manifest_path)
    pages = discover_html_pages(docs_dir)
    if not pages:
        return 1, [], [f"No HTML pages found under {docs_dir}"]

    errors: list[str] = []
    changed: list[str] = []

    errors.extend(check_app_js_i18n(docs_dir / "app.js", manifest))

    for page in pages:
        rel_posix = page.relative_to(docs_dir).as_posix()
        original = page.read_text(encoding="utf-8")
        synced, page_errors = sync_page_content(original, rel_posix, manifest)
        errors.extend(page_errors)
        if synced != original:
            changed.append(rel_posix)
            if not check and not page_errors:
                page.write_text(synced, encoding="utf-8")

    if check and changed:
        for rel_posix in changed:
            errors.append(
                f"docs/{rel_posix}: navigation out of sync with "
                f"{manifest_path.name} (run 'python3 -B tools/sync_docs_nav.py')"
            )

    return (1 if errors else 0), changed, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docs-dir",
        default="docs",
        help="Path to the static docs directory (default: docs).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to nav-manifest.json (default: <docs-dir>/nav-manifest.json).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Verify all docs HTML pages and app.js I18N "
            "match the manifest without writing."
        ),
    )
    args = parser.parse_args(argv)

    docs_dir = pathlib.Path(args.docs_dir).resolve()
    manifest_path = (
        pathlib.Path(args.manifest).resolve()
        if args.manifest
        else docs_dir / "nav-manifest.json"
    )

    rc, changed, errors = run_sync(docs_dir, manifest_path, check=args.check)
    if errors:
        for err in errors:
            print(f"[sync-docs-nav] ERROR: {err}", file=sys.stderr)
        return rc

    if args.check:
        pages = discover_html_pages(docs_dir)
        print(
            f"[sync-docs-nav] OK: {len(pages)} docs HTML pages and app.js I18N "
            f"match {manifest_path.name}."
        )
    else:
        if changed:
            print(
                f"[sync-docs-nav] Updated {len(changed)} file(s): "
                + ", ".join(f"docs/{p}" for p in changed)
            )
        else:
            print("[sync-docs-nav] All docs HTML pages are already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
