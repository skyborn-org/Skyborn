#!/usr/bin/env python3
"""Deterministic static API reference generator for docs/api.html.

Inspects live public symbols from ``skyborn`` (including ``skyborn.plot`` /
``skyborn-plot``) combined with curated overload signature metadata from
``tools/api_signature_manifest.json`` to render ``docs/api.html``.

Usage:
    python3 -B tools/generate_api_docs.py          # regenerate docs/api.html
    python3 -B tools/generate_api_docs.py --check  # verify zero drift & HTML quality
"""

from __future__ import annotations

import argparse
import ast
import difflib
import html
import importlib
import importlib.util
import inspect
import json
import pathlib
import re
import sys
import textwrap
import types
from dataclasses import dataclass
from typing import Any, ForwardRef, Union, get_args, get_origin

import numpy as np

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "tools" / "api_signature_manifest.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "docs" / "api.html"
DEFAULT_NAV_MANIFEST_PATH = REPO_ROOT / "docs" / "nav-manifest.json"
SIG_PREVIEW_MAX_LEN = 96


def _render_shared_nav() -> tuple[str, str]:
    """Render shared topbar and footer navigation links via tools/sync_docs_nav.py."""
    sync_path = REPO_ROOT / "tools" / "sync_docs_nav.py"
    spec = importlib.util.spec_from_file_location("sync_docs_nav", sync_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load navigation helper from {sync_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("sync_docs_nav", mod)
    spec.loader.exec_module(mod)
    manifest = mod.load_manifest(DEFAULT_NAV_MANIFEST_PATH)
    topbar_html: str = mod.render_topbar_links(manifest, "api.html", "          ")
    footer_html: str = mod.render_footer_links(manifest, "api.html", "          ")
    return topbar_html, footer_html


# Single-pass inline rST / Sphinx markup tokenizer:
#   1. Sphinx role: :func:`...`, :py:class:`...`, :meth:`label <target>`, etc.
#   2. Double-backtick inline literal: ``...``
#   3. rST external link: `Label <https://example.com>`_ or `__`
#   4. Single-backtick cross-ref / code: `.LineCollection`, `gridfill`, etc.
_INLINE_MARKUP_RE = re.compile(
    r"(?P<role>:(?:[a-zA-Z0-9_]+:)*[a-zA-Z0-9_]+:`(?P<role_body>[^`\n]+)`)"
    r"|(?P<double>``(?P<double_body>.+?)``)"
    r"|(?P<extlink>`(?P<extlink_label>[^`<>\n]+?)\s*<(?P<extlink_url>https?://[^>\s]+)>`_{1,2})"
    r"|(?P<single>`(?P<single_body>[^`\n]+)`)"
)
_ROLE_LABEL_TARGET_RE = re.compile(r"^(.*?)\s*<([^>]+)>$")

_NUMPY_SECTION_NAMES = frozenset(
    {
        "parameters",
        "other parameters",
        "returns",
        "yields",
        "receives",
        "raises",
        "warns",
        "warnings",
        "notes",
        "see also",
        "references",
        "examples",
        "attributes",
        "methods",
        "supported call styles",
    }
)
_GOOGLE_SECTION_RE = re.compile(
    r"^(Args|Arguments|Parameters|Keyword Args|Returns|Yields|Raises|"
    r"Notes|Note|Examples|Example|Attributes|See Also|References|Warnings)\s*:\s*$"
)
_BOLD_SECTION_RE = re.compile(r"^\*\*([^*]+?):?\*\*\s*$")
_SPHINX_PARAM_RE = re.compile(
    r"^:(param|parameter|arg|argument|key|keyword)\s+([^:]+):\s*(.*)$"
)
_SPHINX_TYPE_RE = re.compile(r"^:type\s+([^:]+):\s*(.*)$")
_SPHINX_RETURN_RE = re.compile(r"^:(returns?|rtype):\s*(.*)$")

# Validation patterns
_RAW_DOUBLE_BACKTICK_RE = re.compile(r"``[^`]+``")
_RAW_SPHINX_ROLE_RE = re.compile(
    r":(?:py:)?(?:func|class|meth|mod|attr|exc|data|obj|const|ref|doc):`[^`]+`"
)
_MANGLED_CODE_TAG_RE = re.compile(r"`<code>|</code>`|<code>[^<]*<code>")
_GENERIC_VARIADIC_RE = re.compile(r"\(\*args,\s*\*\*kwargs\)")
_LEAKED_RST_LINK_RE = re.compile(
    r"(?:`|<code>)[^`<>\n]*?(?:<|&lt;)https?://[^>\s&]+(?:>|&gt;)(?:`|</code>)_{1,2}"
)
_MULTILINE_ARRAY_REPR_RE = re.compile(r"array\(\[[^\]]*\n[^\]]*\]")
_API_ENTRY_TAG_RE = re.compile(r"<details\b[^>]*\bclass=\"api-entry\"[^>]*>")
_ENTRY_ID_ATTR_RE = re.compile(r'\bid="(api-[a-z0-9-]+)"')


@dataclass(frozen=True)
class ParamRow:
    """One rendered parameter or symbol table row."""

    name: str
    type_and_default: str
    description: str


@dataclass(frozen=True)
class ParsedParam:
    """One parameter extracted from a docstring."""

    raw_name: str
    member_names: tuple[str, ...]
    type_str: str
    description: str


@dataclass(frozen=True)
class ParsedDocstring:
    """Structured summary, parameters, and returns parsed from a docstring."""

    summary: str
    params: tuple[ParsedParam, ...]
    returns: str


def _clean_sphinx_target(body: str) -> str:
    """Extract clean display text from a Sphinx role target."""
    match = _ROLE_LABEL_TARGET_RE.match(body.strip())
    if match:
        label = match.group(1).strip()
        target = match.group(2).strip()
        display = label or target
    else:
        display = body.strip()
    if display.startswith("~"):
        display = display[1:].split(".")[-1]
    elif display.startswith("."):
        display = display[1:]
    return display


def render_inline_markup(text: str) -> str:
    """Convert rST double-backticks and Sphinx roles into safe HTML <code> tags."""
    if not text:
        return ""
    out: list[str] = []
    last = 0
    for match in _INLINE_MARKUP_RE.finditer(text):
        start, end = match.span()
        if start > last:
            out.append(html.escape(text[last:start]))
        if match.group("role") is not None:
            display = _clean_sphinx_target(match.group("role_body"))
            out.append(f"<code>{html.escape(display)}</code>")
        elif match.group("double") is not None:
            out.append(f"<code>{html.escape(match.group('double_body'))}</code>")
        elif match.group("extlink") is not None:
            label = match.group("extlink_label").strip()
            url = match.group("extlink_url").strip()
            out.append(
                f'<a class="api-ext-link" href="{html.escape(url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">'
                f"{html.escape(label)}</a>"
            )
        elif match.group("single") is not None:
            body = match.group("single_body")
            if body.startswith("~"):
                body = body[1:].split(".")[-1]
            elif body.startswith(".") and not body.startswith(".."):
                body = body[1:]
            out.append(f"<code>{html.escape(body)}</code>")
        last = end
    if last < len(text):
        out.append(html.escape(text[last:]))
    return "".join(out)


def _split_param_members(raw_name: str) -> tuple[str, ...]:
    """Split grouped parameter names like 'x, y1, y2' into clean member names."""
    parts = [part.strip() for part in raw_name.split(",") if part.strip()]
    return tuple(parts)


def _is_numpy_section_header(lines: list[str], idx: int) -> str | None:
    """Return lowercased NumPy section name if lines[idx] + lines[idx+1] is a header."""
    if idx + 1 >= len(lines):
        return None
    title = lines[idx].strip()
    underline = lines[idx + 1].strip()
    if not title or len(underline) < 3:
        return None
    if set(underline) <= {"-", "=", "~"} and title.lower() in _NUMPY_SECTION_NAMES:
        return title.lower()
    return None


def _extract_summary(lines: list[str]) -> str:
    """Extract the first non-empty summary paragraph from docstring lines."""
    summary_lines: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if summary_lines:
                break
            continue
        if (
            _is_numpy_section_header(lines, idx) is not None
            or _GOOGLE_SECTION_RE.match(stripped)
            or _BOLD_SECTION_RE.match(stripped)
            or _SPHINX_PARAM_RE.match(stripped)
            or _SPHINX_RETURN_RE.match(stripped)
        ):
            break
        summary_lines.append(stripped)
    return " ".join(summary_lines).strip()


def _parse_numpy_params(section_lines: list[str]) -> list[ParsedParam]:
    """Parse a NumPy-style Parameters section, preserving grouped names."""
    params: list[ParsedParam] = []
    current_name: str | None = None
    current_type = ""
    current_desc: list[str] = []

    def _flush() -> None:
        nonlocal current_name, current_type, current_desc
        if current_name is not None:
            desc_text = _collapse_description_lines(current_desc)
            params.append(
                ParsedParam(
                    raw_name=current_name,
                    member_names=_split_param_members(current_name),
                    type_str=current_type,
                    description=desc_text,
                )
            )
        current_name = None
        current_type = ""
        current_desc = []

    for line in section_lines:
        if not line.strip():
            if current_desc:
                current_desc.append("")
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            _flush()
            stripped = line.strip()
            if ":" in stripped:
                left, right = stripped.split(":", 1)
                current_name = left.strip()
                current_type = right.strip()
            else:
                current_name = stripped
                current_type = ""
        elif current_name is not None:
            current_desc.append(line.strip())

    _flush()
    return params


def _collapse_description_lines(lines: list[str]) -> str:
    """Join multi-line parameter description lines into clean readable prose."""
    cleaned: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        cleaned.append(s)
    return " ".join(cleaned).strip()


def _parse_google_params(section_lines: list[str]) -> list[ParsedParam]:
    """Parse a Google-style Args:/Parameters: section."""
    non_empty = [line for line in section_lines if line.strip()]
    if not non_empty:
        return []
    base_indent = min(len(line) - len(line.lstrip(" ")) for line in non_empty)
    params: list[ParsedParam] = []
    current_name: str | None = None
    current_type = ""
    current_desc: list[str] = []

    def _flush() -> None:
        nonlocal current_name, current_type, current_desc
        if current_name is not None:
            params.append(
                ParsedParam(
                    raw_name=current_name,
                    member_names=_split_param_members(current_name),
                    type_str=current_type,
                    description=_collapse_description_lines(current_desc),
                )
            )
        current_name = None
        current_type = ""
        current_desc = []

    entry_re = re.compile(r"^([*\w,\s]+?)(?:\s*\(([^)]+)\))?\s*:\s*(.*)$")
    for line in section_lines:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent <= base_indent:
            m = entry_re.match(stripped)
            if m:
                _flush()
                current_name = m.group(1).strip()
                current_type = (m.group(2) or "").strip()
                first_desc = m.group(3).strip()
                current_desc = [first_desc] if first_desc else []
                continue
        if current_name is not None:
            current_desc.append(stripped)

    _flush()
    return params


def _parse_bold_params(section_lines: list[str]) -> list[ParsedParam]:
    """Parse windspharm-style **Arguments:** / **Optional argument:** sections."""
    params: list[ParsedParam] = []
    current_name: str | None = None
    current_desc: list[str] = []
    param_header_re = re.compile(r"^\*([^*]+)\*$")

    def _flush() -> None:
        nonlocal current_name, current_desc
        if current_name is not None:
            params.append(
                ParsedParam(
                    raw_name=current_name,
                    member_names=_split_param_members(current_name),
                    type_str="",
                    description=_collapse_description_lines(current_desc),
                )
            )
        current_name = None
        current_desc = []

    for line in section_lines:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            m = param_header_re.match(stripped)
            if m:
                _flush()
                current_name = m.group(1).strip()
                continue
        if current_name is not None:
            current_desc.append(stripped)

    _flush()
    return params


def _parse_sphinx_docstring(lines: list[str]) -> tuple[list[ParsedParam], str]:
    """Parse Sphinx :param:/:type:/:returns: directives."""
    param_order: list[str] = []
    param_desc: dict[str, list[str]] = {}
    param_types: dict[str, str] = {}
    return_lines: list[str] = []
    active_field: tuple[str, str] | None = None

    for line in lines:
        stripped = line.strip()
        m_param = _SPHINX_PARAM_RE.match(stripped)
        if m_param:
            name = m_param.group(2).strip()
            body = m_param.group(3).strip()
            if name not in param_desc:
                param_order.append(name)
                param_desc[name] = []
            if body:
                param_desc[name].append(body)
            active_field = ("param", name)
            continue
        m_type = _SPHINX_TYPE_RE.match(stripped)
        if m_type:
            name = m_type.group(1).strip()
            param_types[name] = m_type.group(2).strip()
            active_field = None
            continue
        m_ret = _SPHINX_RETURN_RE.match(stripped)
        if m_ret:
            body = m_ret.group(2).strip()
            if body:
                return_lines.append(body)
            active_field = ("return", "")
            continue
        if not stripped:
            active_field = None
            continue
        if active_field is not None and line.startswith(" "):
            kind, key = active_field
            if kind == "param":
                param_desc[key].append(stripped)
            elif kind == "return":
                return_lines.append(stripped)

    params = [
        ParsedParam(
            raw_name=name,
            member_names=_split_param_members(name),
            type_str=param_types.get(name, ""),
            description=_collapse_description_lines(param_desc[name]),
        )
        for name in param_order
    ]
    return params, "\n".join(return_lines).strip()


def parse_docstring(doc: str) -> ParsedDocstring:
    """Parse NumPy, Google, Sphinx, or windspharm-style docstrings."""
    if not doc:
        return ParsedDocstring(summary="", params=(), returns="")

    lines = inspect.cleandoc(doc).splitlines()
    summary = _extract_summary(lines)

    # 1. Try NumPy-style sections
    numpy_sections: dict[str, list[str]] = {}
    i = 0
    current_sec: str | None = None
    while i < len(lines):
        sec_name = _is_numpy_section_header(lines, i)
        if sec_name is not None:
            current_sec = sec_name
            numpy_sections.setdefault(current_sec, [])
            i += 2
            continue
        if current_sec is not None:
            numpy_sections[current_sec].append(lines[i])
        i += 1

    if "parameters" in numpy_sections or "returns" in numpy_sections:
        params = _parse_numpy_params(numpy_sections.get("parameters", []))
        if "other parameters" in numpy_sections:
            params.extend(_parse_numpy_params(numpy_sections["other parameters"]))
        returns = "\n".join(numpy_sections.get("returns", [])).strip()
        return ParsedDocstring(summary=summary, params=tuple(params), returns=returns)

    # 2. Try Google-style sections
    google_sections: dict[str, list[str]] = {}
    current_gsec: str | None = None
    for line in lines:
        m_g = _GOOGLE_SECTION_RE.match(line.strip())
        if m_g and not line.startswith(" "):
            key = m_g.group(1).lower()
            current_gsec = key
            google_sections.setdefault(current_gsec, [])
            continue
        if current_gsec is not None:
            google_sections[current_gsec].append(line)

    if any(
        k in google_sections for k in ("args", "arguments", "parameters", "returns")
    ):
        raw_param_lines: list[str] = []
        for key in ("args", "arguments", "parameters"):
            raw_param_lines.extend(google_sections.get(key, []))
        params = _parse_google_params(raw_param_lines)
        returns = "\n".join(google_sections.get("returns", [])).strip()
        return ParsedDocstring(summary=summary, params=tuple(params), returns=returns)

    # 3. Try windspharm-style **Arguments:** / **Returns:** sections
    bold_sections: dict[str, list[str]] = {}
    current_bsec: str | None = None
    for line in lines:
        m_b = _BOLD_SECTION_RE.match(line.strip())
        if m_b and not line.startswith(" "):
            current_bsec = m_b.group(1).strip().lower()
            bold_sections.setdefault(current_bsec, [])
            continue
        if current_bsec is not None:
            bold_sections[current_bsec].append(line)

    if any(
        k in bold_sections
        for k in (
            "argument",
            "arguments",
            "optional argument",
            "optional arguments",
            "returns",
        )
    ):
        params = []
        for key in ("argument", "arguments", "optional argument", "optional arguments"):
            params.extend(_parse_bold_params(bold_sections.get(key, [])))
        returns = "\n".join(bold_sections.get("returns", [])).strip()
        return ParsedDocstring(summary=summary, params=tuple(params), returns=returns)

    # 4. Try Sphinx :param: / :returns:
    sphinx_params, sphinx_returns = _parse_sphinx_docstring(lines)
    if sphinx_params or sphinx_returns:
        return ParsedDocstring(
            summary=summary, params=tuple(sphinx_params), returns=sphinx_returns
        )

    return ParsedDocstring(summary=summary, params=(), returns="")


def _clean_annotation_text(rendered: str) -> str:
    """Normalize module prefixes and typing wrappers in formatted annotations."""
    rendered = rendered.strip()
    rendered = rendered.replace("typing.", "")
    rendered = rendered.replace("numpy.ndarray", "ndarray")
    rendered = rendered.replace("numpy._typing._array_like._SupportsArray", "ArrayLike")
    rendered = rendered.replace("xarray.core.dataarray.DataArray", "DataArray")
    rendered = rendered.replace("xarray.core.dataset.Dataset", "Dataset")
    rendered = rendered.replace("numpy.ma.core.MaskedArray", "MaskedArray")
    rendered = re.sub(r"\b(?:[a-zA-Z_][\w]*\.)+([A-Z]\w*)", r"\1", rendered)
    return rendered


def _format_annotation(ann: Any) -> str:
    """Format a Python type annotation into a deterministic, concise string."""
    if ann is inspect.Parameter.empty:
        return ""
    if ann is None or ann is type(None):
        return "None"
    if ann is Ellipsis:
        return "..."
    if isinstance(ann, str):
        return ann.strip()
    if isinstance(ann, ForwardRef):
        return _clean_annotation_text(ann.__forward_arg__)
    origin = get_origin(ann)
    if origin in (Union, types.UnionType):
        return " | ".join(_format_annotation(arg) for arg in get_args(ann))
    if origin in (list, tuple, set, frozenset, dict):
        args = get_args(ann)
        if args:
            inner = ", ".join(_format_annotation(arg) for arg in args)
            return f"{origin.__name__}[{inner}]"
        return str(origin.__name__)
    if hasattr(ann, "__name__") and getattr(ann, "__module__", "") in (
        "builtins",
        "numpy",
        "xarray.core.dataarray",
        "xarray.core.dataset",
    ):
        return str(ann.__name__)
    return _clean_annotation_text(inspect.formatannotation(ann))


def _format_scalar_preview(val: Any) -> str:
    """Format one scalar element of a NumPy array deterministically."""
    if isinstance(val, (float, np.floating)):
        return f"{float(val):g}"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return repr(val)


def _format_default(val: Any) -> str:
    """Format a parameter default value deterministically on a single line."""
    if val is inspect.Parameter.empty:
        return ""
    if type(val) is object:
        return "<unset>"
    if isinstance(val, np.ndarray):
        dtype_str = str(val.dtype)
        if val.size == 0:
            return f"array([], shape={val.shape}, dtype={dtype_str})"
        if val.ndim == 1 and val.size <= 6:
            elems = ", ".join(_format_scalar_preview(x) for x in val.tolist())
            return f"array([{elems}], dtype={dtype_str})"
        first = _format_scalar_preview(val.flat[0])
        second = _format_scalar_preview(val.flat[1])
        last = _format_scalar_preview(val.flat[-1])
        return (
            f"array([{first}, {second}, ..., {last}], "
            f"shape={val.shape}, dtype={dtype_str})"
        )
    return re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(val))


def _format_signature(display_name: str, sig: inspect.Signature) -> str:
    """Format a live inspect.Signature without self/cls."""
    parts: list[str] = []
    kw_only_emitted = False
    for param in sig.parameters.values():
        if param.name in ("self", "cls"):
            continue
        if param.kind == inspect.Parameter.KEYWORD_ONLY and not kw_only_emitted:
            if not any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            ):
                parts.append("*")
            kw_only_emitted = True
        prefix = ""
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            prefix = "*"
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            prefix = "**"
        ann = _format_annotation(param.annotation)
        chunk = f"{prefix}{param.name}"
        if ann:
            chunk += f": {ann}"
        if param.default is not inspect.Parameter.empty:
            chunk += f"={_format_default(param.default)}"
        parts.append(chunk)
    return f"{display_name}({', '.join(parts)})"


def _make_sig_preview(sig_text: str) -> str:
    """Truncate long signature strings cleanly for summary previews."""
    if len(sig_text) <= SIG_PREVIEW_MAX_LEN:
        return sig_text
    return sig_text[: SIG_PREVIEW_MAX_LEN - 3].rstrip() + "..."


def _clean_type_markup(text: str) -> str:
    """Strip Sphinx roles and rST backticks from parameter type strings."""
    if not text:
        return ""

    def _replace(match: re.Match[str]) -> str:
        if match.group("role") is not None:
            return _clean_sphinx_target(match.group("role_body"))
        if match.group("double") is not None:
            return match.group("double_body")
        if match.group("extlink") is not None:
            return match.group("extlink_label").strip()
        if match.group("single") is not None:
            body = match.group("single_body")
            if body.startswith("~"):
                return body[1:].split(".")[-1]
            if body.startswith(".") and not body.startswith(".."):
                return body[1:]
            return body
        return match.group(0)

    return _INLINE_MARKUP_RE.sub(_replace, text)


def _format_type_and_default(
    doc_type: str,
    sig_param: inspect.Parameter | None,
) -> str:
    """Combine docstring type metadata with live signature annotation/default."""
    ann = _format_annotation(sig_param.annotation) if sig_param is not None else ""
    has_default = (
        sig_param is not None and sig_param.default is not inspect.Parameter.empty
    )
    default_str = (
        _format_default(sig_param.default) if has_default and sig_param else ""
    )

    type_part = _clean_type_markup(doc_type.strip()) or ann
    if not type_part:
        if sig_param is not None and sig_param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            return "optional"
        type_part = "any"

    if has_default:
        if "default" in type_part.lower():
            return type_part
        return f"{type_part} · default: {default_str}"

    if sig_param is not None and sig_param.kind not in (
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.VAR_KEYWORD,
    ):
        if "optional" not in type_part.lower() and "default" not in type_part.lower():
            return f"{type_part} · required"
    return type_part


def _merge_parameters(
    sig: inspect.Signature,
    doc_params: tuple[ParsedParam, ...],
    *,
    is_variadic_override: bool,
) -> list[ParamRow]:
    """Merge signature and docstring parameters without duplication."""
    sig_params = [p for p in sig.parameters.values() if p.name not in ("self", "cls")]
    sig_by_name = {p.name: p for p in sig_params}

    if not doc_params:
        rows: list[ParamRow] = []
        for param in sig_params:
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            rows.append(
                ParamRow(
                    name=param.name,
                    type_and_default=_format_type_and_default("", param),
                    description="—",
                )
            )
        return rows

    if is_variadic_override:
        rows = []
        for doc_p in doc_params:
            sig_p = (
                sig_by_name.get(doc_p.member_names[0])
                if len(doc_p.member_names) == 1
                else None
            )
            rows.append(
                ParamRow(
                    name=doc_p.raw_name,
                    type_and_default=_format_type_and_default(doc_p.type_str, sig_p),
                    description=doc_p.description or "—",
                )
            )
        return rows

    # Map each individual member name to its ParsedParam index so grouped params
    # like 'x, y1, y2' or 'ax1, ax2' emit exactly once without duplicate rows.
    member_to_doc_idx: dict[str, int] = {}
    for idx, doc_p in enumerate(doc_params):
        for member in doc_p.member_names:
            cleaned = member.lstrip("*")
            member_to_doc_idx.setdefault(member, idx)
            member_to_doc_idx.setdefault(cleaned, idx)

    emitted_doc_indices: set[int] = set()
    rows = []
    for param in sig_params:
        doc_idx = member_to_doc_idx.get(param.name)
        if doc_idx is not None:
            if doc_idx in emitted_doc_indices:
                continue
            emitted_doc_indices.add(doc_idx)
            doc_p = doc_params[doc_idx]
            sig_for_row = param if len(doc_p.member_names) == 1 else None
            rows.append(
                ParamRow(
                    name=doc_p.raw_name,
                    type_and_default=_format_type_and_default(
                        doc_p.type_str, sig_for_row
                    ),
                    description=doc_p.description or "—",
                )
            )
        elif param.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            rows.append(
                ParamRow(
                    name=param.name,
                    type_and_default=_format_type_and_default("", param),
                    description="—",
                )
            )

    for idx, doc_p in enumerate(doc_params):
        if idx in emitted_doc_indices:
            continue
        sig_p = (
            sig_by_name.get(doc_p.member_names[0].lstrip("*"))
            if len(doc_p.member_names) == 1
            else None
        )
        rows.append(
            ParamRow(
                name=doc_p.raw_name,
                type_and_default=_format_type_and_default(doc_p.type_str, sig_p),
                description=doc_p.description or "—",
            )
        )

    return rows


def render_returns_html(returns_text: str, return_annotation: Any) -> str:
    """Render a complete Returns block, preserving multi-item bullet lists."""
    text = returns_text.strip()
    if not text:
        ann = _format_annotation(return_annotation)
        if ann and ann != "None":
            return (
                '<div class="api-returns"><strong>Returns</strong>'
                f"Returns <code>{html.escape(ann)}</code>.</div>"
            )
        return ""

    lines = text.splitlines()
    lead_lines: list[str] = []
    bullets: list[str] = []
    current_bullet: list[str] = []

    def _flush_bullet() -> None:
        if current_bullet:
            bullets.append(" ".join(current_bullet).strip())
            current_bullet.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("- ", "* ")) and not stripped.startswith("**"):
            _flush_bullet()
            current_bullet.append(stripped[2:].strip())
        elif current_bullet:
            current_bullet.append(stripped)
        else:
            lead_lines.append(stripped)
    _flush_bullet()

    lead_text = " ".join(lead_lines).strip()
    # Clean windspharm *var* emphasis in returns when it's a variable name list
    lead_text = re.sub(r"\*([a-zA-Z_][\w]*)\*", r"``\1``", lead_text)
    rendered_lead = render_inline_markup(lead_text)

    if bullets:
        items_html = "".join(
            f"<li>{render_inline_markup(item)}</li>" for item in bullets
        )
        return (
            '<div class="api-returns"><strong>Returns</strong>'
            f"{rendered_lead}<ul>{items_html}</ul></div>"
        )
    return f'<div class="api-returns"><strong>Returns</strong>{rendered_lead}</div>'


def _resolve_symbol(module_name: str, qualname: str) -> Any:
    """Import module_name and traverse qualname attributes."""
    obj: Any = importlib.import_module(module_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    return obj


def _extract_extras_from_ast(
    tree: ast.AST,
) -> tuple[list[str], set[str]]:
    """Return ``(extras, called_names)`` discovered in an AST subtree."""
    extras: list[str] = []
    called_names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        func_name: str | None = None
        if isinstance(func, ast.Name):
            func_name = func.id
        elif isinstance(func, ast.Attribute):
            func_name = func.attr
        if func_name is None:
            continue
        called_names.add(func_name)
        if func_name == "import_optional_dependency":
            for kw in node.keywords:
                if (
                    kw.arg == "extra"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    extras.append(kw.value.value)
        elif func_name == "require_dask_array":
            extras.append("dask")
    return extras, called_names


def _detect_optional_extras(obj: Any) -> tuple[str, ...]:
    """Detect Skyborn optional extra names required by ``obj`` via AST inspection.

    Inspects ``obj``'s source and transitively follows direct calls to
    functions defined in the same module or internal ``skyborn._*`` helper
    modules (e.g. ``_get_metpy_calc``, ``_dask_mann_kendall``,
    ``skyborn._dask.require_dask_array``, ``nearest_neighbor_indices``) to
    collect any ``extra=...`` arguments passed to ``import_optional_dependency``.
    """
    found: list[str] = []
    visited: set[int] = set()
    queue: list[Any] = [obj]

    while queue:
        current = queue.pop(0)
        obj_id = id(current)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        try:
            src = textwrap.dedent(inspect.getsource(current))
            tree = ast.parse(src)
        except (OSError, TypeError, IndentationError, SyntaxError):
            continue

        extras, called_names = _extract_extras_from_ast(tree)
        for extra in extras:
            if extra not in found:
                found.append(extra)

        current_module = inspect.getmodule(current)
        if current_module is None:
            continue
        for name in sorted(called_names):
            candidate = getattr(current_module, name, None)
            if (
                candidate is None
                or not inspect.isfunction(candidate)
                or id(candidate) in visited
            ):
                continue
            cand_module = inspect.getmodule(candidate)
            if cand_module is current_module or (
                cand_module is not None
                and cand_module.__name__.startswith("skyborn._")
            ):
                queue.append(candidate)

    return tuple(found)


def _render_optional_extra_html(extras: tuple[str, ...]) -> tuple[str, str]:
    """Return ``(pill_html, callout_html)`` for optional-dependency extras."""
    if not extras:
        return "", ""
    pills = "".join(
        f'<span class="api-param-pill api-extra-pill">'
        f"EXTRA: [{html.escape(extra)}]</span>"
        for extra in extras
    )
    commands = " or ".join(
        f"<code>pip install &quot;skyborn[{html.escape(extra)}]&quot;</code>"
        for extra in extras
    )
    callout = (
        '<div class="api-returns api-optional-extra">'
        "<strong>Optional Extra</strong>"
        f"Install optional dependency with {commands}.</div>"
    )
    return pills, callout


def _get_effective_docstring(obj: Any) -> ParsedDocstring:
    """Parse docstring from obj, falling back to cls.__init__ for classes."""
    raw_doc = inspect.getdoc(obj) or ""
    parsed = parse_docstring(raw_doc)
    if inspect.isclass(obj):
        init_doc = inspect.getdoc(obj.__init__) or ""
        init_parsed = parse_docstring(init_doc)
        if not parsed.params and init_parsed.params:
            summary = init_parsed.summary or parsed.summary
            if summary.lower().startswith("initialize self") and parsed.summary:
                summary = parsed.summary
            return ParsedDocstring(
                summary=summary,
                params=init_parsed.params,
                returns=parsed.returns or init_parsed.returns,
            )
    return parsed


def _make_entry_id(name: str, section_id: str, seen_ids: set[str]) -> str:
    """Build a deterministic, unique HTML id attribute for an API entry."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "symbol"
    candidate = f"api-{slug}"
    if candidate in seen_ids:
        sec_slug = re.sub(r"[^a-z0-9]+", "-", section_id.lower()).strip("-")
        candidate = f"api-{sec_slug}-{slug}" if sec_slug else f"api-{slug}"
    base = candidate
    suffix = 2
    while candidate in seen_ids:
        candidate = f"{base}-{suffix}"
        suffix += 1
    seen_ids.add(candidate)
    return candidate


def _render_sig_bar_html(entry_id: str, name: str) -> str:
    """Render the signature header bar with a copyable deep-link permalink button."""
    escaped_id = html.escape(entry_id, quote=True)
    escaped_name = html.escape(name, quote=True)
    return (
        '    <div class="api-sig-bar">\n'
        f'      <span class="api-sig-bar__id hud-label">#{escaped_id}</span>\n'
        f'      <button type="button" class="api-permalink-btn hud-label" '
        f'data-permalink-id="{escaped_id}" data-permalink-name="{escaped_name}" '
        f'data-i18n="api.copyLink" '
        f'aria-label="Copy link to {escaped_name}">COPY LINK</button>\n'
        "    </div>"
    )


def _render_entry_html(
    entry_spec: dict[str, Any],
    *,
    entry_id: str,
) -> str:
    """Render one <details class='api-entry'> element from manifest spec."""
    name = str(entry_spec["name"])
    is_default_open = bool(entry_spec.get("default_open", False))
    open_attrs = ' open data-default-open="true"' if is_default_open else ""
    escaped_id = html.escape(entry_id, quote=True)
    sig_bar_html = _render_sig_bar_html(entry_id, name)

    if entry_spec.get("kind") == "static":
        signatures = [str(s) for s in entry_spec["signatures"]]
        sig_preview = str(entry_spec.get("sig_preview") or signatures[0])
        pill_label = str(entry_spec["pill_label"])
        summary_html = render_inline_markup(str(entry_spec["summary"]))
        headers = [str(h) for h in entry_spec["table_headers"]]
        rows_html = "".join(
            "<tr>"
            f'<td class="param-name"><code>{html.escape(str(r["name"]))}</code></td>'
            f'<td class="param-type">{html.escape(str(r["type"]))}</td>'
            f'<td>{render_inline_markup(str(r["desc"]))}</td>'
            "</tr>"
            for r in entry_spec["rows"]
        )
        sig_block = "\n".join(html.escape(s) for s in signatures)
        return (
            f'<details id="{escaped_id}" class="api-entry"{open_attrs}>\n'
            '  <summary class="api-entry__summary">\n'
            '    <div class="api-entry__main">\n'
            f'      <span class="api-entry__name">{html.escape(name)}</span>\n'
            f'      <span class="api-entry__sig-preview">'
            f"{html.escape(_make_sig_preview(sig_preview))}</span>\n"
            "    </div>\n"
            f'    <span class="api-entry__meta">'
            f'<span class="api-param-pill">{html.escape(pill_label)}</span>'
            '<span class="api-entry__chev" aria-hidden="true">▸</span></span>\n'
            "  </summary>\n"
            '  <div class="api-entry__body">\n'
            f"{sig_bar_html}\n"
            f'    <pre class="api-sig"><code>{sig_block}</code></pre>\n'
            f'    <p class="api-entry__desc">{summary_html}</p>\n'
            '    <div class="param-table-wrap"><table class="param-table">'
            f'<caption class="sr-only">{html.escape(name)} parameters</caption>'
            f'<thead><tr><th scope="col">{html.escape(headers[0])}</th>'
            f'<th scope="col">{html.escape(headers[1])}</th>'
            f'<th scope="col">{html.escape(headers[2])}</th></tr></thead>'
            f"<tbody>{rows_html}</tbody></table></div>\n"
            "  </div>\n"
            "</details>"
        )

    obj = _resolve_symbol(str(entry_spec["module"]), str(entry_spec["qualname"]))
    sig = inspect.signature(obj)
    parsed = _get_effective_docstring(obj)

    override_sigs = entry_spec.get("signatures")
    if override_sigs:
        signatures = [str(s) for s in override_sigs]
        sig_preview = str(entry_spec.get("sig_preview") or signatures[0])
        is_variadic_override = True
    else:
        formatted_sig = _format_signature(name, sig)
        signatures = [formatted_sig]
        sig_preview = formatted_sig
        is_variadic_override = False

    summary_raw = str(entry_spec.get("summary_override") or parsed.summary)
    summary_html = render_inline_markup(summary_raw)

    if "params_override" in entry_spec:
        param_rows = [
            ParamRow(
                name=str(p["name"]),
                type_and_default=str(p["type"]),
                description=str(p["desc"]),
            )
            for p in entry_spec["params_override"]
        ]
    else:
        param_rows = _merge_parameters(
            sig,
            parsed.params,
            is_variadic_override=is_variadic_override,
        )

    returns_raw = (
        str(entry_spec["returns_override"])
        if "returns_override" in entry_spec
        else parsed.returns
    )
    returns_html = render_returns_html(returns_raw, sig.return_annotation)

    n_params = len(param_rows)
    pill_label = f"{n_params} PARAM" if n_params == 1 else f"{n_params} PARAMS"

    manifest_extras = entry_spec.get("optional_extras")
    if isinstance(manifest_extras, list):
        optional_extras = tuple(str(e) for e in manifest_extras)
    else:
        optional_extras = _detect_optional_extras(obj)
    extra_pills_html, extra_callout_html = _render_optional_extra_html(optional_extras)

    rows_html = "".join(
        "<tr>"
        f'<td class="param-name"><code>{html.escape(row.name)}</code></td>'
        f'<td class="param-type">{html.escape(row.type_and_default)}</td>'
        f"<td>{render_inline_markup(row.description)}</td>"
        "</tr>"
        for row in param_rows
    )
    table_html = (
        '<div class="param-table-wrap"><table class="param-table">'
        f'<caption class="sr-only">{html.escape(name)} parameters</caption>'
        '<thead><tr><th scope="col">Parameter</th>'
        '<th scope="col">Type &amp; Default</th>'
        '<th scope="col">Description</th></tr></thead>'
        f"<tbody>{rows_html}</tbody></table></div>"
        if param_rows
        else ""
    )

    sig_block = "\n".join(html.escape(s) for s in signatures)
    body_parts = [
        sig_bar_html,
        f'    <pre class="api-sig"><code>{sig_block}</code></pre>',
        f'    <p class="api-entry__desc">{summary_html}</p>',
    ]
    if extra_callout_html:
        body_parts.append(f"    {extra_callout_html}")
    if table_html:
        body_parts.append(f"    {table_html}")
    if returns_html:
        body_parts.append(f"    {returns_html}")

    body_joined = "\n".join(body_parts)
    return (
        f'<details id="{escaped_id}" class="api-entry"{open_attrs}>\n'
        '  <summary class="api-entry__summary">\n'
        '    <div class="api-entry__main">\n'
        f'      <span class="api-entry__name">{html.escape(name)}</span>\n'
        f'      <span class="api-entry__sig-preview">'
        f"{html.escape(_make_sig_preview(sig_preview))}</span>\n"
        "    </div>\n"
        f'    <span class="api-entry__meta">'
        f"{extra_pills_html}"
        f'<span class="api-param-pill">{pill_label}</span>'
        '<span class="api-entry__chev" aria-hidden="true">▸</span></span>\n'
        "  </summary>\n"
        '  <div class="api-entry__body">\n'
        f"{body_joined}\n"
        "  </div>\n"
        "</details>"
    )


def _render_section_html(section: dict[str, Any], seen_ids: set[str]) -> str:
    """Render one <section class='section-band'> with all its API cards."""
    sec_id = html.escape(str(section["id"]))
    raw_sec_id = str(section["id"])
    anchor_en = html.escape(str(section["anchor_label"]))
    anchor_zh = html.escape(str(section["anchor_label_zh"]))
    eyebrow_left = html.escape(str(section["eyebrow_left"]))
    eyebrow_right = html.escape(str(section["eyebrow_right"]))

    cards_html: list[str] = []
    for card in section["cards"]:
        card_id_attr = f' id="{html.escape(str(card["id"]))}"' if card.get("id") else ""
        title = html.escape(str(card["title"]))
        badge = html.escape(str(card["badge"]))
        entries_html = "\n".join(
            _render_entry_html(
                entry,
                entry_id=_make_entry_id(
                    str(entry.get("id") or entry["name"]),
                    str(card.get("id") or raw_sec_id),
                    seen_ids,
                ),
            )
            for entry in card["entries"]
        )
        cards_html.append(
            f'          <div class="api-card"{card_id_attr}>\n'
            '            <div class="api-card__head">\n'
            f'              <h2 class="api-card__title">{title}</h2>\n'
            f'              <span class="cell-badge">{badge}</span>\n'
            "            </div>\n"
            '            <div class="api-card__body">\n'
            '              <div class="api-entries">\n'
            f"{entries_html}\n"
            "              </div>\n"
            "            </div>\n"
            "          </div>"
        )

    cards_joined = "\n".join(cards_html)
    return (
        f'    <section id="{sec_id}" class="section-band" '
        f'data-anchor-label="{anchor_en}" data-anchor-label-zh="{anchor_zh}">\n'
        '      <div class="rail">\n'
        '        <div class="rail-ticks" aria-hidden="true">'
        '<span class="tick tick--left"></span>'
        '<span class="tick tick--right"></span></div>\n'
        '        <div class="eyebrow-bar">\n'
        f'          <span class="eyebrow-bar__left hud-label">{eyebrow_left}</span>\n'
        f'          <span class="eyebrow-bar__right hud-label">{eyebrow_right}</span>\n'
        "        </div>\n"
        '        <div class="section-body">\n'
        f"{cards_joined}\n"
        "        </div>\n"
        "      </div>\n"
        "    </section>"
    )


def generate_api_html(manifest_path: pathlib.Path = DEFAULT_MANIFEST_PATH) -> str:
    """Generate the complete deterministic docs/api.html document."""
    import skyborn

    version = str(skyborn.__version__)
    version_upper = version.upper()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seen_ids: set[str] = set()
    sections_html = "\n\n".join(
        _render_section_html(section, seen_ids) for section in manifest["sections"]
    )
    total_entries = len(seen_ids)

    ver = html.escape(version)
    ver_upper = html.escape(version_upper)
    google_fonts_href = (
        "https://fonts.googleapis.com/css2?"
        "family=Archivo:wdth,wght@100..125,400..800&"
        "family=Geist+Mono:wght@400;500;600;700&"
        "family=Inter:wght@400;500;600&display=swap"
    )
    meta_desc = (
        f"Complete API reference for skyborn {ver}: calc, windspharm, "
        "spharm, plot, interp, gridfill, ROF, gradients, and cdo."
    )
    github_url = "https://github.com/skyborn-org/Skyborn"
    icon_src = "assets/skyborn-tile-icon.svg?v=0.5.2"

    topbar_nav_html, footer_nav_html = _render_shared_nav()

    page_lines = [
        "<!DOCTYPE html>",
        '<html lang="en" data-theme="light">',
        "<head>",
        '  <meta charset="utf-8" />',
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />',
        f"  <title>API Reference — Skyborn v{ver}</title>",
        f'  <meta name="description" content="{meta_desc}" />',
        f'  <link rel="icon" type="image/svg+xml" href="{icon_src}" />',
        "",
        '  <link rel="preconnect" href="https://fonts.googleapis.com" />',
        '  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />',
        f'  <link href="{google_fonts_href}" rel="stylesheet" />',
        "",
        f'  <link rel="stylesheet" href="styles.css?v={ver}" />',
        "  <script>",
        "    (function () {",
        "      try {",
        "        var saved = localStorage.getItem('skyborn-theme');",
        (
            "        var prefersDark = window.matchMedia && "
            "window.matchMedia('(prefers-color-scheme: dark)').matches;"
        ),
        (
            "        document.documentElement.setAttribute("
            "'data-theme', saved || (prefersDark ? 'dark' : 'light'));"
        ),
        "      } catch (e) {}",
        "    })();",
        "  </script>",
        "</head>",
        "<body>",
        (
            '  <a class="skip-link" href="#main-content" '
            'data-en="Skip to main content" '
            'data-zh="跳转到主要内容">Skip to main content</a>'
        ),
        "",
        '  <header class="topbar">',
        '    <div class="rail topbar-inner">',
        '      <div class="topbar-left">',
        '        <a href="index.html" class="brand-cell" aria-label="Skyborn home">',
        f'          <img src="{icon_src}" alt="" width="26" height="26" />',
        "        </a>",
        '        <nav class="topbar-nav" aria-label="Primary navigation">',
        topbar_nav_html,
        "        </nav>",
        "      </div>",
        "",
        '      <div class="topbar-right">',
        '        <div class="seg-group" role="group" aria-label="Language switcher">',
        (
            '          <button type="button" id="lang-en" '
            'class="seg-btn hud-label is-active" data-lang="en" '
            'lang="en" aria-pressed="true">EN</button>'
        ),
        (
            '          <button type="button" id="lang-zh" '
            'class="seg-btn hud-label" data-lang="zh" '
            'lang="zh" aria-pressed="false">中文</button>'
        ),
        "        </div>",
        (
            '        <button type="button" id="theme-toggle" class="tool-btn" '
            'aria-label="Toggle color theme" aria-pressed="false" '
            'title="Toggle theme">'
        ),
        '          <span id="theme-icon" aria-hidden="true">◐</span>',
        "        </button>",
        (
            f'        <a class="github-cta hud-label" href="{github_url}" '
            'target="_blank" rel="noopener noreferrer">'
        ),
        "          <span>GITHUB</span>",
        '          <span aria-hidden="true">↗</span>',
        '          <span class="sr-only"> (opens in new tab)</span>',
        "        </a>",
        "      </div>",
        "    </div>",
        "  </header>",
        "",
        '  <main id="main-content" tabindex="-1">',
        (
            '    <section id="api-top" class="section-band section-band--hero" '
            'data-anchor-label="API" data-anchor-label-zh="API 概览">'
        ),
        '      <div class="rail">',
        '        <div class="eyebrow-bar">',
        (
            '          <span class="eyebrow-bar__left hud-label" '
            f'data-i18n="api.eye">API REFERENCE · V{ver_upper}</span>'
        ),
        (
            '          <span class="eyebrow-bar__right hud-label" '
            'data-i18n="api.eyeMeta">9 SUBMODULES · PURE-PYTHON + RUST</span>'
        ),
        "        </div>",
        "",
        '        <div class="section-body section-body--subpage">',
        '          <div class="section-head">',
        (
            '            <h1 class="display-title" data-i18n="api.title">'
            'Complete <span class="accent">API surface.</span></h1>'
        ),
        (
            '            <p class="section-lead" data-i18n="api.lead">'
            f"Authoritative reference for every public namespace in skyborn {ver}.</p>"
        ),
        "          </div>",
        "",
        '          <div class="api-toolbar">',
        '            <div class="api-pills">',
        '              <a class="api-pill" href="#spharm">spharm</a>',
        '              <a class="api-pill" href="#windspharm">windspharm</a>',
        '              <a class="api-pill" href="#calc">calc</a>',
        '              <a class="api-pill" href="#interp">interp</a>',
        '              <a class="api-pill" href="#gridfill">gridfill</a>',
        '              <a class="api-pill" href="#plot">plot</a>',
        '              <a class="api-pill" href="#rof">ROF</a>',
        '              <a class="api-pill" href="#gradients">gradients</a>',
        '              <a class="api-pill" href="#cdo">cdo</a>',
        "            </div>",
        '            <div class="api-controls">',
        (
            '              <search class="api-search-group" role="search" '
            'aria-labelledby="api-filter-label">'
        ),
        (
            '                <label id="api-filter-label" '
            'class="api-search__label hud-label" for="api-filter" '
            'data-i18n="api.filterLabel">FILTER API</label>'
        ),
        (
            '                <input id="api-filter" class="api-search" type="search" '
            'placeholder="Filter symbols or parameters '
            '(e.g. curly, ref_length_px, CAPE)..." '
            'aria-label="Filter API symbols or parameters" '
            'data-i18n-placeholder="api.filterPlaceholder" '
            'data-i18n-aria-label="api.filterAriaLabel" />'
        ),
        "              </search>",
        (
            '              <button type="button" id="api-expand-toggle" '
            'class="api-toggle-btn hud-label" '
            'aria-expanded="false" '
            'data-i18n="api.expandAll">EXPAND ALL</button>'
        ),
        "            </div>",
        (
            '            <div id="api-filter-status" '
            'class="api-filter-status hud-label" role="status" '
            f'aria-live="polite">{total_entries} SYMBOLS</div>'
        ),
        "          </div>",
        (
            '          <div id="api-empty-state" class="api-card api-empty-state" '
            'role="status" aria-live="polite" hidden>'
        ),
        (
            '            <p class="api-empty-state__title" '
            'data-i18n="api.emptyTitle">No matching API symbols</p>'
        ),
        (
            '            <p class="api-empty-state__hint" '
            'data-i18n="api.emptyHint">Try a module name, function name, or '
            "parameter keyword, or clear the filter to restore all symbols.</p>"
        ),
        (
            '            <button type="button" id="api-clear-filter" '
            'class="api-toggle-btn hud-label" '
            'data-i18n="api.clearFilter">CLEAR FILTER</button>'
        ),
        "          </div>",
        "        </div>",
        "      </div>",
        "    </section>",
        "",
        sections_html,
        "  </main>",
        "",
        '  <footer class="site-footer">',
        '    <div class="rail">',
        (
            '      <div class="rail-ticks" aria-hidden="true">'
            '<span class="tick tick--left"></span>'
            '<span class="tick tick--right"></span></div>'
        ),
        '      <div class="footer-inner">',
        '        <div class="footer-brand">',
        f'          <img src="{icon_src}" alt="" width="20" height="20" />',
        (
            '          <span class="hud-label" data-i18n="foot.copy">'
            f"SKYBORN V{ver_upper} · BSD-3-CLAUSE · SKYBORN-ORG</span>"
        ),
        "        </div>",
        '        <div class="footer-links hud-label">',
        footer_nav_html,
        '          <a href="#api-top" data-i18n="foot.top">TOP ↑</a>',
        "        </div>",
        "      </div>",
        "    </div>",
        "  </footer>",
        "",
        '  <aside aria-label="Page navigation and scroll ruler">',
        (
            '    <nav id="ruler-labels" class="ruler-labels" '
            'aria-label="Section shortcuts"></nav>'
        ),
        (
            '    <div id="scroll-ruler" class="scroll-ruler" role="scrollbar" '
            'aria-label="Page scroll ruler" aria-controls="main-content" '
            'aria-orientation="vertical" aria-valuemin="0" aria-valuemax="100" '
            'aria-valuenow="0" tabindex="0">'
        ),
        '      <div id="ruler-track" class="ruler-track" aria-hidden="true">',
        '        <div id="ruler-viewport-band" class="ruler-viewport-band"></div>',
        '        <div id="ruler-tape" class="ruler-tape"></div>',
        (
            '        <div id="ruler-scrub-bar" class="ruler-scrub-bar" '
            'aria-hidden="true"></div>'
        ),
        (
            '        <div id="ruler-needle" class="ruler-needle">'
            '<div id="ruler-odometer" class="ruler-odometer" '
            'aria-hidden="true"></div></div>'
        ),
        "      </div>",
        "    </div>",
        "  </aside>",
        "",
        f'  <script src="app.js?v={ver}"></script>',
        "</body>",
        "</html>",
        "",
    ]
    return "\n".join(page_lines)


def validate_api_html(html_text: str) -> list[str]:
    """Validate generated or checked-in docs/api.html for markup & API quality."""
    errors: list[str] = []

    variadic = _GENERIC_VARIADIC_RE.findall(html_text)
    if variadic:
        errors.append(
            f"Found {len(variadic)} generic '(*args, **kwargs)' "
            "signature(s) in API HTML."
        )

    double_bt = _RAW_DOUBLE_BACKTICK_RE.findall(html_text)
    if double_bt:
        errors.append(
            f"Found {len(double_bt)} leaked reStructuredText "
            f"double-backtick literal(s): {double_bt[:3]}"
        )

    sphinx_roles = _RAW_SPHINX_ROLE_RE.findall(html_text)
    if sphinx_roles:
        errors.append(
            f"Found {len(sphinx_roles)} leaked Sphinx role(s): {sphinx_roles[:3]}"
        )

    mangled = _MANGLED_CODE_TAG_RE.findall(html_text)
    if mangled:
        errors.append(
            f"Found {len(mangled)} malformed or nested <code> tag(s): {mangled[:3]}"
        )

    open_codes = html_text.count("<code>")
    close_codes = html_text.count("</code>")
    if open_codes != close_codes:
        errors.append(
            f"Unbalanced <code> tags: {open_codes} opening vs {close_codes} closing."
        )

    if '<p class="api-entry__desc"></p>' in html_text:
        errors.append("Found empty <p class='api-entry__desc'></p> description.")

    if "See signature above." in html_text:
        errors.append("Found 'See signature above.' placeholder text.")

    if "_skyborn_arrow_contour_artists" in html_text:
        errors.append(
            "Found stale '_skyborn_arrow_contour_artists' attribute; "
            "expected 'result._skyborn_contour_arrows'."
        )

    if "result._skyborn_contour_arrows" not in html_text:
        errors.append(
            "Missing verified 'result._skyborn_contour_arrows' attribute in API HTML."
        )

    for hook in (
        'id="api-filter"',
        'id="api-expand-toggle"',
        'id="api-filter-status"',
        'class="api-entry"',
    ):
        if hook not in html_text:
            errors.append(f"Missing required DOM hook {hook} for docs/app.js.")

    blank_params = html_text.count("<td>—</td>")
    if blank_params:
        errors.append(
            f"Found {blank_params} blank parameter description placeholder(s) "
            "('<td>—</td>') in API HTML."
        )

    leaked_links = _LEAKED_RST_LINK_RE.findall(html_text)
    if leaked_links:
        errors.append(
            f"Found {len(leaked_links)} leaked rST external link(s): "
            f"{leaked_links[:3]}"
        )

    multiline_arrays = _MULTILINE_ARRAY_REPR_RE.findall(html_text)
    if multiline_arrays:
        errors.append(
            f"Found {len(multiline_arrays)} multi-line NumPy array repr(s) in API HTML."
        )

    entry_tags = _API_ENTRY_TAG_RE.findall(html_text)
    seen_entry_ids: set[str] = set()
    missing_id_count = 0
    duplicate_ids: list[str] = []
    for tag in entry_tags:
        id_match = _ENTRY_ID_ATTR_RE.search(tag)
        if id_match is None:
            missing_id_count += 1
            continue
        eid = id_match.group(1)
        if eid in seen_entry_ids:
            duplicate_ids.append(eid)
        else:
            seen_entry_ids.add(eid)
    if missing_id_count:
        errors.append(
            f"Found {missing_id_count} <details class='api-entry'> element(s) "
            "missing a deterministic 'id=\"api-...\"' attribute."
        )
    if duplicate_ids:
        errors.append(
            f"Found {len(duplicate_ids)} duplicate API entry id(s): "
            f"{duplicate_ids[:5]}"
        )

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the structured API signature metadata manifest JSON.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to docs/api.html.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Verify that docs/api.html matches the generator output and passes "
            "all markup, signature, and DOM hook checks without modifying files."
        ),
    )
    args = parser.parse_args(argv)

    generated = generate_api_html(args.manifest)
    validation_errors = validate_api_html(generated)

    if args.check:
        if not args.output.is_file():
            print(f"API_DOCS_CHECK_FAILED: missing {args.output}", file=sys.stderr)
            return 1
        existing = args.output.read_text(encoding="utf-8")
        existing_errors = validate_api_html(existing)
        all_errors = list(dict.fromkeys(validation_errors + existing_errors))

        if existing != generated:
            diff_lines = list(
                difflib.unified_diff(
                    existing.splitlines(),
                    generated.splitlines(),
                    fromfile=str(args.output),
                    tofile="generated",
                    lineterm="",
                    n=2,
                )
            )
            preview = "\n".join(diff_lines[:40])
            all_errors.insert(
                0,
                "docs/api.html is out of sync with tools/generate_api_docs.py. "
                "Run `python3 -B tools/generate_api_docs.py` to regenerate.\n"
                f"{preview}",
            )

        if all_errors:
            print("API_DOCS_CHECK_FAILED:", file=sys.stderr)
            for err in all_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

        print("API_DOCS_CHECK_OK")
        return 0

    if validation_errors:
        print("API_DOCS_GENERATION_FAILED:", file=sys.stderr)
        for err in validation_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote {args.output} ({len(generated)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
