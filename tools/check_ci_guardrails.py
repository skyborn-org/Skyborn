#!/usr/bin/env python3
"""Lightweight architectural, lazy-import, privacy, PR-diff, and CPD guardrails."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import html
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
import zlib
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib

    def _load_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)

else:

    def _load_toml(text: str) -> dict[str, Any]:  # pragma: no cover
        try:
            import tomli

            return dict(tomli.loads(text))
        except ModuleNotFoundError:
            pass
        try:
            from pip._vendor import tomli as pip_tomli

            return dict(pip_tomli.loads(text))
        except ModuleNotFoundError:
            pass
        import toml

        return dict(toml.loads(text))


sys.dont_write_bytecode = True

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
PRIVACY_PATTERNS: tuple[str, ...] = (
    "/" + "Users/",
    "/" + "Volumes/",
    "gdou" + "_sugon",
    "gdou" + "_GPU",
    "gdou" + "_liuclei",
    "qy" + "su",
    "/data" + "4/",
    "/data" + "5/",
)
PRIVACY_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b" + "comp" + r"ute\d+\b"),
    re.compile(r"\b" + "suqian" + r"ye(?!2000@)"),
)
BINARY_MEDIA_SUFFIXES = frozenset(
    {
        ".zst",
        ".mp4",
        ".gif",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".ico",
        ".woff2",
        ".npy",
        ".nc",
    }
)

FORBIDDEN_HEAVY_TOP_IMPORTS = frozenset(
    {
        "numpy",
        "pandas",
        "xarray",
        "matplotlib",
        "scipy",
        "dask",
        "netCDF4",
        "metpy",
        "statsmodels",
        "sklearn",
    }
)
LIGHTWEIGHT_INIT_MODULES = (
    "src/skyborn/__init__.py",
    "src/skyborn/cdo/__init__.py",
    "src/skyborn/plot/__init__.py",
    "src/skyborn/spharm/__init__.py",
)

PY_MILESTONE_TEST_RE = re.compile(r"\bdef\s+test_(?:phase|audit)")
OVERSIZED_FILE_LINE_THRESHOLD = 3000
TEST_ISSUE_SUFFIX_RE = re.compile(r"^test_.*_[0-9]+\.py$")
ROADMAP_STAGE_FILENAME_RE = re.compile(
    r"(?:^|[_-])(?:stage|phase)[_-]?\d+[a-z]?(?:[_.-]|$)",
    re.IGNORECASE,
)

CACHE_DIR_NAMES = frozenset(
    {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)
CACHE_FILE_SUFFIXES = frozenset({".pyc", ".pyo"})

LOCKED_RUFF_RULES = frozenset({"E721", "E722", "E741", "F401", "F541", "F811", "F841"})
WAIVER_GLOB_CHARS = frozenset({"*", "?", "["})
ALLOWED_LEGACY_MYPY_MODULES = frozenset(
    {
        "skyborn.calc.GPI.core",
        "skyborn.calc.GPI.xarray",
        "skyborn.calc.calculations",
        "skyborn.calc.emergent_constraints",
        "skyborn.calc.cape.core",
        "skyborn.calc.causality.core",
        "skyborn.calc.dcape.core",
        "skyborn.calc.srh.core",
        "skyborn.calc.filter.lanczos",
        "skyborn.calc.geostrophic.core",
        "skyborn.calc.geostrophic.xarray",
        "skyborn.calc.growth_rate.core",
        "skyborn.calc.mann_kendall.bindings",
        "skyborn.calc.mann_kendall.core",
        "skyborn.calc.mann_kendall.partial",
        "skyborn.calc.mann_kendall.regression",
        "skyborn.calc.mann_kendall.variants",
        "skyborn.calc.troposphere.core",
        "skyborn.calc.troposphere.xarray",
        "skyborn.calc.ventilation.ventilation",
        "skyborn.interp.interpolation",
        "skyborn.interp.rcm2points",
        "skyborn.interp.rcm2rgrid",
        "skyborn.interp.regridding",
        "skyborn.interp.triple_to_grid",
    }
)

JS_CMD_RE = re.compile(r"\bcmd\s*:\s*'((?:\\.|[^'\\])*)'")
JS_CODE_ARRAY_RE = re.compile(r"\bcode\s*:\s*\[([\s\S]*?)\]\.join\(\s*'\\n'\s*\)")
JS_SINGLE_QUOTED_RE = re.compile(r"'((?:\\.|[^'\\])*)'")
MD_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n([\s\S]*?)```")
HTML_NB_CODE_RE = re.compile(r'<code\s+class="nb-code">([\s\S]*?)</code>')
HTML_LEAKED_BLOCKQUOTE_RE = re.compile(r"<p>&gt;", re.IGNORECASE)
_JS_ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "'": "'",
    '"': '"',
    "\\": "\\",
}

MAX_WORKFLOW_JOB_TIMEOUT_MINUTES = 60
WORKFLOW_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
WORKFLOW_DOCKER_DIGEST_RE = re.compile(r"^docker://[^@\s]+@sha256:[0-9a-f]{64}$")
_YAML_KEY_RE = re.compile(
    r"""^(?:'([^']+)'|"([^"]+)"|([A-Za-z0-9_.-]+))\s*:(?:\s*(.*))?$"""
)
_YAML_BLOCK_SCALAR_RE = re.compile(r"^[|>](?:[+-]?\d+|\d+[+-]?|[+-])?$")
_INT_LITERAL_RE = re.compile(r"^[+-]?\d+$")
_MUTABLE_LATEST_IMAGE_RE = re.compile(
    r"(?<![A-Za-z0-9._/@:-])"
    r"(?:[A-Za-z0-9.-]+(?::\d+)?/)?"
    r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*:latest(?![A-Za-z0-9._-])"
)
_PIPE_TO_SHELL_RE = re.compile(
    r"\b(?:curl|wget)\b[^;&\n]*\|\s*(?:sudo\s+)?"
    r"(?:(?:/usr)?/bin/)?(?:env\s+)?(?:ba|da|z|a|k)?sh\b"
)
_GH_RELEASE_DOWNLOAD_RE = re.compile(r"\bgh\s+release\s+download\b([^|;&\n]*)")
_GH_RELEASE_DOWNLOAD_VALUE_FLAGS = frozenset(
    {
        "-A",
        "--archive",
        "-D",
        "--dir",
        "-O",
        "--output",
        "-p",
        "--pattern",
        "-R",
        "--repo",
    }
)

CPD_SKIP_DIRS = {"tests", "examples", "tools"}
PYTHON_TOKEN_RE = re.compile(
    r"#[^\n]*"
    r"|(?:[rRbBfFuU]{0,2}(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"|[+\-*/%&|^~<>!=]=?|//=?|\*\*=?|<<=?|>>=?|:=|->|[()\[\]{},.:;@]"
)
ROLLING_BASE = 1_000_000_007
ROLLING_MASK = (1 << 64) - 1


def _iter_tracked_files(
    root: pathlib.Path, roots: tuple[str, ...]
) -> list[pathlib.Path]:
    """Return tracked and non-ignored workspace files under roots via git ls-files."""
    if (root / ".git").exists():
        try:
            out = subprocess.check_output(
                [
                    "git",
                    "ls-files",
                    "-z",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                    "--",
                    *roots,
                ],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            paths = [
                root / item.decode("utf-8", errors="ignore")
                for item in out.split(b"\x00")
                if item
            ]
            return sorted(p for p in paths if p.is_file())
        except (OSError, subprocess.CalledProcessError):
            pass
    found: list[pathlib.Path] = []
    for sub in roots:
        base = root / sub
        if base.exists():
            found.extend(p for p in base.rglob("*") if p.is_file())
    return sorted(found)


def scan_privacy_and_local_paths(root: pathlib.Path) -> list[str]:
    """Fail if tracked files leak local paths or private server/user strings."""
    errors: list[str] = []
    candidates = list(
        _iter_tracked_files(root, ("src", "tests", "tools", ".github", "docs"))
    )
    candidates.extend(p for p in _iter_tracked_files(root, (".",)) if p.parent == root)
    candidates.extend(sorted(p for p in root.glob("*.md") if p.is_file()))
    seen: set[pathlib.Path] = set()
    for path in candidates:
        if path in seen or path.suffix.lower() in BINARY_MEDIA_SUFFIXES:
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in PRIVACY_PATTERNS:
                if pat in line:
                    if path.name == "with_ramdisk.sh" and pat == "/" + "Volumes/":
                        continue
                    errors.append(
                        f"privacy/local path leak: {rel}:{lineno}: "
                        f"[{pat}] {line.strip()}"
                    )
            for regex in PRIVACY_REGEXES:
                if regex.search(line):
                    errors.append(
                        f"privacy/local path leak: {rel}:{lineno}: "
                        f"[{regex.pattern}] {line.strip()}"
                    )
    return errors


def scan_bytecode_and_caches(root: pathlib.Path) -> list[str]:
    """Ensure zero __pycache__, .pytest_cache, .ruff_cache, .mypy_cache, or .pyc."""
    errors: list[str] = []
    for sub in ("src", "tests", "tools", ".github"):
        base = root / sub
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dp = pathlib.Path(dirpath)
            for dname in list(dirnames):
                if dname in CACHE_DIR_NAMES:
                    rel = (dp / dname).relative_to(root).as_posix()
                    errors.append(f"unexpected cache directory: {rel}")
                    dirnames.remove(dname)
            for fname in filenames:
                fpath = dp / fname
                if fpath.suffix.lower() in CACHE_FILE_SUFFIXES:
                    rel = fpath.relative_to(root).as_posix()
                    errors.append(f"unexpected bytecode artifact: {rel}")
    return errors


def check_lazy_imports_source(source: str, label: str) -> list[str]:
    """Check one lightweight entrypoint module for forbidden top-level heavy imports."""
    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_HEAVY_TOP_IMPORTS:
                    errors.append(
                        f"lazy-import violation: {label}:{stmt.lineno}: "
                        f"top-level 'import {alias.name}' must be lazy"
                    )
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".", 1)[0]
            if top in FORBIDDEN_HEAVY_TOP_IMPORTS:
                errors.append(
                    f"lazy-import violation: {label}:{stmt.lineno}: "
                    f"top-level 'from {stmt.module} import ...' must be lazy"
                )
    return errors


def scan_lazy_imports(root: pathlib.Path) -> list[str]:
    """Enforce lazy optional/heavy imports across lightweight package entrypoints."""
    errors: list[str] = []
    for rel in LIGHTWEIGHT_INIT_MODULES:
        path = root / rel
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        errors.extend(check_lazy_imports_source(source, rel))
    return errors


def scan_test_filename_issue_suffixes(root: pathlib.Path) -> list[str]:
    """Ensure tests/test_*.py filenames do not regress to _<issue>.py suffixes."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("tests",)):
        if TEST_ISSUE_SUFFIX_RE.match(path.name):
            rel = path.relative_to(root).as_posix()
            errors.append(
                f"test filename must not end with an issue-number suffix: "
                f"{path.name} ({rel})"
            )
    return errors


def scan_roadmap_stage_filenames(root: pathlib.Path) -> list[str]:
    """Ensure tracked files under src/, tests/, and tools/ avoid stage/phase labels."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("src", "tests", "tools")):
        if ROADMAP_STAGE_FILENAME_RE.search(path.name):
            rel = path.relative_to(root).as_posix()
            errors.append(
                "filename must use semantic domain naming instead of a roadmap "
                f"stage/phase label: {path.name} ({rel})"
            )
    return errors


def check_diff_added_line(path_str: str, lineno: str, line: str) -> str | None:
    """Validate one newly added PR-diff line against privacy and milestone rules."""
    if not path_str.endswith("with_ramdisk.sh"):
        for prefix in LOCAL_PATH_PREFIXES:
            if prefix in line:
                return (
                    f"local path leak in PR diff: {path_str}:{lineno}: {line.strip()}"
                )
    if path_str.startswith("tests/") and path_str.endswith(".py"):
        if PY_MILESTONE_TEST_RE.search(line):
            return (
                f"milestone test name in PR diff: {path_str}:{lineno}: {line.strip()}"
            )
    return None


def scan_pr_diff(root: pathlib.Path, base_ref: str) -> list[str]:
    """Scan added lines in git diff <base_ref>...HEAD for regressions."""
    diff = subprocess.check_output(
        ["git", "diff", "--unified=0", "--no-color", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    errors: list[str] = []
    current_file: str | None = None
    line_num = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            current_file = raw[6:]
            continue
        if raw.startswith("+++ "):
            current_file = None
            continue
        m = hunk_re.match(raw)
        if m:
            line_num = int(m.group(1))
            continue
        if raw.startswith("+") and current_file is not None:
            added = raw[1:]
            err = check_diff_added_line(current_file, str(line_num), added)
            if err:
                errors.append(err)
            line_num += 1
    return errors


def collect_oversized_file_advisories(
    root: pathlib.Path,
    base_ref: str,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> list[str]:
    """Check modified Python implementation files in PR diff for >threshold growth."""
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        return []
    advisories: list[str] = []
    for raw in diff.stdout.splitlines():
        rel = raw.strip()
        if not rel or not (rel.startswith("src/") and rel.endswith(".py")):
            continue
        cur_path = root / rel
        if not cur_path.is_file():
            continue
        current_lines = len(
            cur_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        )
        base_proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        base_lines = (
            len(base_proc.stdout.splitlines()) if base_proc.returncode == 0 else 0
        )
        if current_lines > threshold and current_lines > base_lines:
            advisories.append(
                f"oversized file grew beyond {threshold} lines: "
                f"{rel} ({base_lines} -> {current_lines} lines)"
            )
    return advisories


@dataclass(frozen=True)
class TokenizedFile:
    """Token stream and rolling-window digests for one source file."""

    rel_path: str
    lang: str
    line_count: int
    tokens: tuple[str, ...]
    lines: tuple[int, ...]
    window_hashes: tuple[int, ...]


@dataclass(frozen=True)
class CloneMatch:
    """One verified duplicated block pair exceeding line and token thresholds."""

    lang: str
    file_a: str
    start_a: int
    end_a: int
    file_b: str
    start_b: int
    end_b: int
    tok_start_b: int
    token_count: int


@dataclass(frozen=True)
class LangCpdSummary:
    """Per-language copy-paste duplication summary metrics."""

    label: str
    files: int
    lines: int
    tokens: int
    clones: int
    dup_lines: int
    dup_tokens: int

    @property
    def lines_pct(self) -> float:
        return 100.0 * self.dup_lines / max(self.lines, 1)

    @property
    def tokens_pct(self) -> float:
        return 100.0 * self.dup_tokens / max(self.tokens, 1)


def _collect_cpd_targets(root: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    """Collect tracked non-test Python implementation files for CPD."""
    targets: list[tuple[pathlib.Path, str, str]] = []
    for path in _iter_tracked_files(root, ("src",)):
        rel = path.relative_to(root)
        if set(rel.parts) & CPD_SKIP_DIRS:
            continue
        if rel.parts[0] == "src" and path.suffix == ".py":
            targets.append((path, rel.as_posix(), "python"))
    return targets


def _tokenize_and_hash_worker(task: tuple[str, str, str, int]) -> TokenizedFile:
    """Worker entrypoint: lex one source file and compute rolling W-token hashes."""
    abs_path, rel_path, lang, min_tokens = task
    text = pathlib.Path(abs_path).read_text(encoding="utf-8", errors="ignore")
    line_count = len(text.splitlines())

    newlines = [idx for idx, ch in enumerate(text) if ch == "\n"]
    toks: list[str] = []
    tok_lines: list[int] = []
    digests: list[int] = []
    for match in PYTHON_TOKEN_RE.finditer(text):
        lexeme = match.group(0)
        toks.append(lexeme)
        tok_lines.append(bisect_right(newlines, match.start()) + 1)
        raw = lexeme.encode("utf-8")
        digests.append(
            ((zlib.crc32(raw) & 0xFFFFFFFF) << 32) | (zlib.adler32(raw) & 0xFFFFFFFF)
        )

    window_hashes: list[int] = []
    if len(digests) >= min_tokens:
        pow_base = pow(ROLLING_BASE, min_tokens - 1, 1 << 64)
        rolling = 0
        for d in digests[:min_tokens]:
            rolling = (rolling * ROLLING_BASE + d) & ROLLING_MASK
        window_hashes.append(rolling)
        for idx in range(min_tokens, len(digests)):
            rolling = (
                (rolling - digests[idx - min_tokens] * pow_base) * ROLLING_BASE
                + digests[idx]
            ) & ROLLING_MASK
            window_hashes.append(rolling)

    return TokenizedFile(
        rel_path=rel_path,
        lang=lang,
        line_count=line_count,
        tokens=tuple(toks),
        lines=tuple(tok_lines),
        window_hashes=tuple(window_hashes),
    )


def _tokenize_parallel(
    tasks: list[tuple[str, str, str, int]],
    workers: int,
    t0: float,
) -> list[TokenizedFile]:
    """Run file tokenization across worker processes with sequential fallback."""
    if workers <= 1 or len(tasks) < 4:
        return [_tokenize_and_hash_worker(t) for t in tasks]
    try:
        results: list[TokenizedFile | None] = [None] * len(tasks)
        step = max(1, len(tasks) // 4)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(_tokenize_and_hash_worker, task): idx
                for idx, task in enumerate(tasks)
            }
            done_count = 0
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results[idx] = fut.result()
                done_count += 1
                if done_count % step == 0 or done_count == len(tasks):
                    print(
                        f"[cpd]   tokenized {done_count}/{len(tasks)} files "
                        f"({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )
        return [item for item in results if item is not None]
    except (OSError, PermissionError):
        return [_tokenize_and_hash_worker(t) for t in tasks]


def _find_language_clones(
    files: list[TokenizedFile],
    min_lines: int,
    min_tokens: int,
) -> list[CloneMatch]:
    """Find maximal verified clones among files of the same language."""
    index: dict[int, list[tuple[int, int]]] = {}
    for file_idx, tf in enumerate(files):
        for pos, hval in enumerate(tf.window_hashes):
            index.setdefault(hval, []).append((file_idx, pos))

    seen_spans: set[tuple[int, int, int, int, int]] = set()
    matches: list[CloneMatch] = []
    for postings in index.values():
        if len(postings) < 2 or len(postings) > 64:
            continue
        for i, (fa_idx, pa) in enumerate(postings):
            for fb_idx, pb in postings[i + 1 :]:
                if fa_idx == fb_idx and abs(pb - pa) < min_tokens:
                    continue
                if fa_idx > fb_idx or (fa_idx == fb_idx and pa > pb):
                    fa_i, pa_i, fb_i, pb_i = fb_idx, pb, fa_idx, pa
                else:
                    fa_i, pa_i, fb_i, pb_i = fa_idx, pa, fb_idx, pb
                t_a = files[fa_i]
                t_b = files[fb_i]
                if (
                    pa_i > 0
                    and pb_i > 0
                    and t_a.tokens[pa_i - 1] == t_b.tokens[pb_i - 1]
                ):
                    continue
                if (
                    t_a.tokens[pa_i : pa_i + min_tokens]
                    != t_b.tokens[pb_i : pb_i + min_tokens]
                ):
                    continue
                length = min_tokens
                max_len = min(len(t_a.tokens) - pa_i, len(t_b.tokens) - pb_i)
                if fa_i == fb_i:
                    max_len = min(max_len, pb_i - pa_i)
                while (
                    length < max_len
                    and t_a.tokens[pa_i + length] == t_b.tokens[pb_i + length]
                ):
                    length += 1
                span_key = (fa_i, pa_i, fb_i, pb_i, length)
                if span_key in seen_spans:
                    continue
                sa, ea = t_a.lines[pa_i], t_a.lines[pa_i + length - 1]
                sb, eb = t_b.lines[pb_i], t_b.lines[pb_i + length - 1]
                if (ea - sa + 1) < min_lines or (eb - sb + 1) < min_lines:
                    continue
                seen_spans.add(span_key)
                matches.append(
                    CloneMatch(
                        lang=t_a.lang,
                        file_a=t_a.rel_path,
                        start_a=sa,
                        end_a=ea,
                        file_b=t_b.rel_path,
                        start_b=sb,
                        end_b=eb,
                        tok_start_b=pb_i,
                        token_count=length,
                    )
                )
    return matches


def _count_duplication_coverage(
    matches: list[CloneMatch],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Count duplicated lines and tokens by marking each N-1 duplicate span."""
    covered_lines: dict[str, set[int]] = {}
    covered_tokens: dict[str, set[int]] = {}
    for m in matches:
        covered_lines.setdefault(m.file_b, set()).update(range(m.start_b, m.end_b + 1))
        covered_tokens.setdefault(m.file_b, set()).update(
            range(m.tok_start_b, m.tok_start_b + m.token_count)
        )
    return covered_lines, covered_tokens


def _format_cpd_console_table(row: LangCpdSummary) -> list[str]:
    """Render a 7-column Unicode summary table."""
    headers = (
        "Format",
        "Files analyzed",
        "Total lines",
        "Total tokens",
        "Clones found",
        "Duplicated lines",
        "Duplicated tokens",
    )
    table_row = (
        row.label,
        str(row.files),
        str(row.lines),
        str(row.tokens),
        str(row.clones),
        f"{row.dup_lines} ({row.lines_pct:.2f}%)",
        f"{row.dup_tokens} ({row.tokens_pct:.2f}%)",
    )
    widths = [max(len(headers[c]), len(table_row[c])) for c in range(7)]

    def _rule(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def _fmt(r: tuple[str, ...]) -> str:
        return "│" + "│".join(f" {r[c].ljust(widths[c])} " for c in range(7)) + "│"

    return [
        _rule("┌", "┬", "┐"),
        _fmt(headers),
        _rule("├", "┼", "┤"),
        _fmt(table_row),
        _rule("└", "┴", "┘"),
    ]


def _write_cpd_markdown_summary(
    summary_path: str,
    row: LangCpdSummary,
    top_matches: list[CloneMatch],
    *,
    total_clones: int,
    threshold: float,
    elapsed: float,
) -> None:
    """Append a Markdown summary table and structured duplicate report."""
    status = "PASS" if row.lines_pct <= threshold else "FAIL"
    lines = [
        (
            f"### Copy-Paste Duplication Guard ({status}: "
            f"{row.lines_pct:.2f}% <= {threshold:.2f}% in {elapsed:.3f}s)"
        ),
        "",
        (
            "| Format | Files analyzed | Total lines | Total tokens | "
            "Clones found | Duplicated lines | Duplicated tokens |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **{row.label}** | {row.files} | {row.lines} | {row.tokens} "
            f"| {row.clones} | {row.dup_lines} ({row.lines_pct:.2f}%) "
            f"| {row.dup_tokens} ({row.tokens_pct:.2f}%) |"
        ),
    ]
    if top_matches:
        lines.extend(
            [
                "",
                (
                    f"<details><summary>Duplicate clone report "
                    f"(top {len(top_matches)} of {total_clones})</summary>"
                ),
                "",
                "| # | Format | Lines | Tokens | Location A | Location B |",
                "| ---: | --- | ---: | ---: | --- | --- |",
            ]
        )
        for idx, m in enumerate(top_matches, 1):
            span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
            lines.append(
                f"| {idx} | {m.lang} | {span_lines} | {m.token_count} "
                f"| `{m.file_a}:{m.start_a}-{m.end_a}` "
                f"| `{m.file_b}:{m.start_b}-{m.end_b}` |"
            )
        lines.extend(["", "</details>", ""])
    with pathlib.Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_cpd(
    root: pathlib.Path,
    *,
    min_lines: int = 30,
    min_tokens: int = 120,
    threshold: float = 0.5,
    workers: int | None = None,
    summary_path: str | None = None,
) -> tuple[bool, list[str]]:
    """Run multiprocess rolling-hash copy-paste detection across src/."""
    t0 = time.perf_counter()
    targets = _collect_cpd_targets(root)
    n_workers = workers if workers and workers > 0 else min(os.cpu_count() or 2, 8)
    print(
        f"[cpd] Stage 1/3: tokenizing {len(targets)} python files "
        f"with {n_workers} worker(s)...",
        flush=True,
    )

    tasks = [(str(path), rel, lang, min_tokens) for path, rel, lang in targets]
    tokenized = _tokenize_parallel(tasks, n_workers, t0)

    print(
        f"[cpd] Stage 2/3: matching {min_tokens}-token windows "
        f"(min {min_lines} lines)...",
        flush=True,
    )
    matches = _find_language_clones(
        tokenized, min_lines=min_lines, min_tokens=min_tokens
    )
    cov_lines, cov_tokens = _count_duplication_coverage(matches)
    summary = LangCpdSummary(
        label="python",
        files=len(tokenized),
        lines=sum(tf.line_count for tf in tokenized),
        tokens=sum(len(tf.tokens) for tf in tokenized),
        clones=len(matches),
        dup_lines=sum(len(s) for s in cov_lines.values()),
        dup_tokens=sum(len(s) for s in cov_tokens.values()),
    )

    elapsed = time.perf_counter() - t0
    sorted_matches = sorted(
        matches, key=lambda m: (-m.token_count, m.file_a, m.start_a)
    )
    console_clones = sorted_matches[:20]
    summary_clones = sorted_matches[:25]

    print(
        f"[cpd] Stage 3/3: clone report (showing top "
        f"{len(console_clones)} of {summary.clones}):",
        flush=True,
    )
    for m in console_clones:
        span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
        print(f"Clone found ({m.lang}):", flush=True)
        print(
            f" - {m.file_a} [{m.start_a} - {m.end_a}] "
            f"({span_lines} lines, {m.token_count} tokens)",
            flush=True,
        )
        print(f"   {m.file_b} [{m.start_b} - {m.end_b}]", flush=True)
    if summary.clones > len(console_clones):
        omitted = summary.clones - len(console_clones)
        print(
            f"... ({omitted} additional smaller clones omitted)",
            flush=True,
        )

    for table_line in _format_cpd_console_table(summary):
        print(table_line, flush=True)
    print(f"Found {summary.clones} clones.", flush=True)
    print(
        f"Detection time:: {elapsed:.3f}s (threshold <= {threshold:.2f}%)",
        flush=True,
    )

    if summary_path:
        _write_cpd_markdown_summary(
            summary_path,
            summary,
            summary_clones,
            total_clones=summary.clones,
            threshold=threshold,
            elapsed=elapsed,
        )

    if summary.lines_pct > threshold:
        return False, [
            f"CPD duplication {summary.lines_pct:.2f}% exceeds "
            f"threshold {threshold:.2f}% "
            f"({summary.dup_lines}/{summary.lines} lines, "
            f"{summary.clones} clones)"
        ]
    return True, []


def _has_glob_char(pattern: str) -> bool:
    return any(ch in pattern for ch in WAIVER_GLOB_CHARS)


def _extract_ruff_per_file_ignores(
    data: dict[str, Any],
) -> dict[str, tuple[str, ...]]:
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return {}
    ruff = tool.get("ruff")
    if not isinstance(ruff, dict):
        return {}
    lint = ruff.get("lint")
    if not isinstance(lint, dict):
        return {}
    per_file = lint.get("per-file-ignores")
    if not isinstance(per_file, dict):
        return {}
    result: dict[str, tuple[str, ...]] = {}
    for key, val in per_file.items():
        if isinstance(key, str) and isinstance(val, list):
            result[key] = tuple(str(item) for item in val)
    return result


def _extract_mypy_ignored_modules(data: dict[str, Any]) -> frozenset[str]:
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return frozenset()
    mypy = tool.get("mypy")
    if not isinstance(mypy, dict):
        return frozenset()
    overrides = mypy.get("overrides")
    if not isinstance(overrides, list):
        return frozenset()
    modules: set[str] = set()
    for entry in overrides:
        if not isinstance(entry, dict) or entry.get("ignore_errors") is not True:
            continue
        raw_mod = entry.get("module")
        if isinstance(raw_mod, str):
            modules.add(raw_mod)
        elif isinstance(raw_mod, list):
            for item in raw_mod:
                if isinstance(item, str):
                    modules.add(item)
    return frozenset(modules)


def _is_covered_by_ruff_ignores(
    path: str,
    rule: str,
    ignores: dict[str, tuple[str, ...]],
) -> bool:
    if rule in ignores.get(path, ()):
        return True
    pure = pathlib.PurePosixPath(path)
    for pattern, rules in ignores.items():
        if rule not in rules or not _has_glob_char(pattern):
            continue
        if pattern.endswith("/**"):
            prefix = pattern[:-3].rstrip("/")
            if path == prefix or path.startswith(prefix + "/"):
                return True
        if pure.match(pattern):
            return True
    return False


def check_pyproject_waivers_text(
    current_text: str,
    base_text: str | None = None,
    *,
    base_label: str = "base",
) -> list[str]:
    """Validate Ruff per-file-ignores and Mypy overrides against waiver ratchets."""
    errors: list[str] = []
    current_data = _load_toml(current_text)
    current_ruff = _extract_ruff_per_file_ignores(current_data)
    current_mypy = _extract_mypy_ignored_modules(current_data)

    for pattern, rules in sorted(current_ruff.items()):
        if _has_glob_char(pattern):
            errors.append(
                "ruff waiver regression: directory-wide glob ignore is forbidden in "
                f"[tool.ruff.lint.per-file-ignores]: {pattern!r}"
            )
        for rule in rules:
            if rule in LOCKED_RUFF_RULES:
                errors.append(
                    f"ruff waiver regression: locked rule {rule} cannot be ignored in "
                    f"[tool.ruff.lint.per-file-ignores] ({pattern})"
                )

    for module in sorted(current_mypy):
        if _has_glob_char(module):
            errors.append(
                "mypy waiver regression: wildcard module override is forbidden in "
                f"[[tool.mypy.overrides]]: {module!r}"
            )
        elif module not in ALLOWED_LEGACY_MYPY_MODULES:
            errors.append(
                "mypy waiver regression: new module added to [[tool.mypy.overrides]] "
                f"ignore_errors: {module}"
            )

    if base_text is not None:
        base_data = _load_toml(base_text)
        base_mypy = _extract_mypy_ignored_modules(base_data)
        for module in sorted(current_mypy - base_mypy):
            errors.append(
                "mypy waiver ratchet regression: module added to "
                f"[[tool.mypy.overrides]] compared to {base_label}: {module}"
            )
        base_ruff = _extract_ruff_per_file_ignores(base_data)
        for pattern, rules in sorted(current_ruff.items()):
            if _has_glob_char(pattern):
                continue
            for rule in rules:
                if not _is_covered_by_ruff_ignores(pattern, rule, base_ruff):
                    errors.append(
                        "ruff waiver ratchet regression: new per-file ignore added "
                        f"compared to {base_label}: {pattern} ({rule})"
                    )

    return errors


def scan_pyproject_waivers(
    root: pathlib.Path, base_ref: str | None = None
) -> list[str]:
    """Fail if pyproject.toml expands Mypy overrides or Ruff glob ignores."""
    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.is_file():
        return []
    current_text = pyproject_path.read_text(encoding="utf-8")
    base_text: str | None = None
    if base_ref:
        base_proc = subprocess.run(
            ["git", "show", f"{base_ref}:pyproject.toml"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        if base_proc.returncode == 0:
            base_text = base_proc.stdout
    return check_pyproject_waivers_text(
        current_text, base_text, base_label=base_ref or "base"
    )


def _decode_js_string(raw: str) -> str:
    """Decode common escape sequences inside a single-quoted JS string literal."""
    return re.sub(
        r"\\(.)",
        lambda m: _JS_ESCAPE_MAP.get(m.group(1), "\\" + m.group(1)),
        raw,
    )


def extract_app_js_python_snippets(
    text: str, rel: str = "docs/app.js"
) -> list[tuple[str, int, str]]:
    """Extract Python snippets from STAGE_PRESETS cmd and CODE_SNIPPETS code blocks."""
    snippets: list[tuple[str, int, str]] = []
    for match in JS_CMD_RE.finditer(text):
        start_line = text.count("\n", 0, match.start()) + 1
        code = _decode_js_string(match.group(1))
        snippets.append((f"{rel}:L{start_line}", start_line, code))
    for match in JS_CODE_ARRAY_RE.finditer(text):
        start_line = text.count("\n", 0, match.start()) + 1
        lines = [
            _decode_js_string(elem.group(1))
            for elem in JS_SINGLE_QUOTED_RE.finditer(match.group(1))
        ]
        snippets.append((f"{rel}:L{start_line}", start_line, "\n".join(lines)))
    return snippets


def extract_markdown_python_snippets(
    text: str, rel: str = "README.md"
) -> list[tuple[str, int, str]]:
    """Extract fenced ```python / ```py code blocks from a Markdown document."""
    snippets: list[tuple[str, int, str]] = []
    for match in MD_PYTHON_BLOCK_RE.finditer(text):
        start_line = text.count("\n", 0, match.start(1)) + 1
        snippets.append((f"{rel}:L{start_line}", start_line, match.group(1)))
    return snippets


def extract_tutorial_html_python_snippets(
    text: str, rel: str
) -> list[tuple[str, int, str]]:
    """Extract Python code cells from rendered notebook HTML pages."""
    snippets: list[tuple[str, int, str]] = []
    for match in HTML_NB_CODE_RE.finditer(text):
        start_line = text.count("\n", 0, match.start(1)) + 1
        code = html.unescape(match.group(1))
        snippets.append((f"{rel}:L{start_line}", start_line, code))
    return snippets


def _call_func_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _keyword_value(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _expr_key(node: ast.expr) -> tuple[str, object]:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return ("num", float(node.value))
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = float(node.operand.value)
        return ("num", -val if isinstance(node.op, ast.USub) else val)
    return ("ast", ast.dump(node, include_attributes=False))


def _axes_expr_str(call: ast.Call) -> str | None:
    ax_kw = _keyword_value(call, "ax")
    if ax_kw is not None:
        return ast.unparse(ax_kw)
    if call.args:
        return ast.unparse(call.args[0])
    return None


def _is_geoaxes_snippet(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in ("projection", "transform"):
            return True
        if isinstance(node, ast.Attribute) and node.attr == "set_global":
            return True
        if isinstance(node, ast.Name) and node.id == "ccrs":
            return True
    return False


def _iter_ordered_calls(
    stmts: list[ast.stmt],
) -> list[tuple[ast.Call, str | None]]:
    """Collect AST Call nodes in source order with any simple assignment target."""
    collected: list[tuple[ast.Call, str | None]] = []

    def _visit_stmt(stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign):
            target_name = (
                stmt.targets[0].id
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                else None
            )
            if isinstance(stmt.value, ast.Call):
                collected.append((stmt.value, target_name))
            else:
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Call):
                        collected.append((sub, None))
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target_name = stmt.target.id if isinstance(stmt.target, ast.Name) else None
            if isinstance(stmt.value, ast.Call):
                collected.append((stmt.value, target_name))
            else:
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Call):
                        collected.append((sub, None))
        elif isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Call):
                collected.append((stmt.value, None))
            else:
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Call):
                        collected.append((sub, None))
        elif isinstance(
            stmt,
            (
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.If,
                ast.With,
                ast.AsyncWith,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            for child in stmt.body:
                _visit_stmt(child)
            for child in getattr(stmt, "orelse", ()):
                _visit_stmt(child)
        elif isinstance(stmt, ast.Try):
            for child in stmt.body:
                _visit_stmt(child)
            for handler in stmt.handlers:
                for child in handler.body:
                    _visit_stmt(child)
            for child in stmt.orelse:
                _visit_stmt(child)
            for child in stmt.finalbody:
                _visit_stmt(child)

    for stmt in stmts:
        _visit_stmt(stmt)
    return collected


def check_doc_python_snippet(source: str, label: str) -> list[str]:
    """Validate one documentation Python snippet for calibration and GeoAxes rules."""
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        return [f"docs guardrail: {label}: invalid Python syntax: {exc.msg}"]

    errors: list[str] = []
    cv_ref_by_var: dict[str, tuple[tuple[str, object], str]] = {}
    last_cv_ref: tuple[tuple[str, object], str] | None = None
    cv_lines_by_axes: dict[str, int] = {}
    set_global_lines_by_axes: dict[str, list[int]] = {}

    for call, target_name in _iter_ordered_calls(tree.body):
        fname = _call_func_name(call)
        if fname == "curly_vector":
            axes_str = _axes_expr_str(call)
            if axes_str is not None:
                cv_lines_by_axes.setdefault(axes_str, call.lineno)
            ref_node = _keyword_value(call, "ref_magnitude")
            if ref_node is not None:
                entry = (_expr_key(ref_node), ast.unparse(ref_node))
                last_cv_ref = entry
                if target_name is not None:
                    cv_ref_by_var[target_name] = entry
        elif fname == "curly_vector_key":
            matched_ref: tuple[tuple[str, object], str] | None = None
            for arg in call.args[:2]:
                if isinstance(arg, ast.Name) and arg.id in cv_ref_by_var:
                    matched_ref = cv_ref_by_var[arg.id]
                    break
            if matched_ref is None:
                for kw_name in ("cv", "quiver"):
                    kw_val = _keyword_value(call, kw_name)
                    if isinstance(kw_val, ast.Name) and kw_val.id in cv_ref_by_var:
                        matched_ref = cv_ref_by_var[kw_val.id]
                        break
            if matched_ref is None:
                matched_ref = last_cv_ref
            if matched_ref is not None:
                expected_key, expected_repr = matched_ref
                u_node = _keyword_value(call, "U")
                if u_node is None:
                    errors.append(
                        f"docs guardrail: {label}:{call.lineno}: "
                        f"curly_vector_key() omits U (expected U={expected_repr} "
                        "to match curly_vector ref_magnitude)"
                    )
                elif _expr_key(u_node) != expected_key:
                    errors.append(
                        f"docs guardrail: {label}:{call.lineno}: "
                        f"curly_vector_key() U={ast.unparse(u_node)} does not match "
                        f"curly_vector ref_magnitude={expected_repr}"
                    )
        elif isinstance(call.func, ast.Attribute) and call.func.attr == "set_global":
            axes_str = ast.unparse(call.func.value)
            set_global_lines_by_axes.setdefault(axes_str, []).append(call.lineno)

    if _is_geoaxes_snippet(tree):
        for axes_str, sg_lines in set_global_lines_by_axes.items():
            if axes_str in cv_lines_by_axes:
                cv_line = cv_lines_by_axes[axes_str]
                for sg_line in sg_lines:
                    if sg_line > cv_line:
                        errors.append(
                            f"docs guardrail: {label}:{sg_line}: "
                            f"{axes_str}.set_global() called after curly_vector() "
                            f"(line {cv_line}); call set_global() before curly_vector()"
                        )
    return errors


def scan_docs_guardrails(root: pathlib.Path) -> list[str]:
    """Validate Python quickstart snippets and tutorial HTML markup across docs."""
    errors: list[str] = []

    app_js = root / "docs" / "app.js"
    if app_js.is_file():
        text = app_js.read_text(encoding="utf-8")
        for label, _, code in extract_app_js_python_snippets(text, "docs/app.js"):
            errors.extend(check_doc_python_snippet(code, label))

    readme = root / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        for label, _, code in extract_markdown_python_snippets(text, "README.md"):
            errors.extend(check_doc_python_snippet(code, label))

    tutorials_dir = root / "docs" / "tutorials"
    if tutorials_dir.is_dir():
        for html_path in sorted(tutorials_dir.glob("*.html")):
            rel = html_path.relative_to(root).as_posix()
            text = html_path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if HTML_LEAKED_BLOCKQUOTE_RE.search(line):
                    errors.append(
                        f"docs guardrail: {rel}:{lineno}: "
                        "leaked raw blockquote markup '<p>&gt;' (use <blockquote>)"
                    )
            for label, _, code in extract_tutorial_html_python_snippets(text, rel):
                errors.extend(check_doc_python_snippet(code, label))

    return errors


def _strip_yaml_inline_comment(value: str) -> str:
    """Strip trailing unquoted YAML `# ...` comment and surrounding whitespace."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(value):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or value[idx - 1].isspace():
                return value[:idx].strip()
    return value.strip()


def check_workflow_job_timeouts_source(source: str, label: str) -> list[str]:
    """Require every runnable GitHub Actions job to set timeout-minutes in 1..60."""
    errors: list[str] = []
    in_jobs = False
    job_indent: int | None = None
    prop_indent: int | None = None
    block_indent: int | None = None

    cur_job_id: str | None = None
    cur_job_line = 0
    cur_has_uses = False
    cur_has_runs_on = False
    cur_timeout: tuple[int, str] | None = None

    def _flush_job() -> None:
        if cur_job_id is None:
            return
        if cur_has_uses and not cur_has_runs_on:
            return
        if cur_timeout is None:
            errors.append(
                f"{label}:{cur_job_line}: workflow job '{cur_job_id}' must declare "
                f"'timeout-minutes' (1..{MAX_WORKFLOW_JOB_TIMEOUT_MINUTES})"
            )
            return
        timeout_line, raw_val = cur_timeout
        if not _INT_LITERAL_RE.fullmatch(raw_val):
            errors.append(
                f"{label}:{timeout_line}: workflow job '{cur_job_id}' has invalid "
                f"timeout-minutes={raw_val!r} "
                f"(expected integer 1..{MAX_WORKFLOW_JOB_TIMEOUT_MINUTES})"
            )
            return
        minutes = int(raw_val)
        if minutes <= 0 or minutes > MAX_WORKFLOW_JOB_TIMEOUT_MINUTES:
            errors.append(
                f"{label}:{timeout_line}: workflow job '{cur_job_id}' has invalid "
                f"timeout-minutes={minutes} "
                f"(expected integer 1..{MAX_WORKFLOW_JOB_TIMEOUT_MINUTES})"
            )

    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if block_indent is not None:
            if indent > block_indent:
                continue
            block_indent = None

        if indent == 0:
            if stripped in ("---", "..."):
                continue
            match = _YAML_KEY_RE.match(stripped)
            key = (
                (match.group(1) or match.group(2) or match.group(3)) if match else None
            )
            if in_jobs:
                _flush_job()
                cur_job_id = None
                in_jobs = False
                job_indent = None
                prop_indent = None
            if key == "jobs":
                in_jobs = True
            continue

        if not in_jobs:
            continue

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            _flush_job()
            match = _YAML_KEY_RE.match(stripped)
            if match:
                cur_job_id = match.group(1) or match.group(2) or match.group(3)
                cur_job_line = lineno
                cur_has_uses = False
                cur_has_runs_on = False
                cur_timeout = None
                prop_indent = None
            else:
                cur_job_id = None
                prop_indent = None
            continue

        if cur_job_id is None or indent < job_indent:
            continue

        if prop_indent is None:
            prop_indent = indent

        if indent == prop_indent:
            match = _YAML_KEY_RE.match(stripped)
            if not match:
                continue
            key = match.group(1) or match.group(2) or match.group(3)
            raw_val = _strip_yaml_inline_comment(match.group(4) or "")
            if _YAML_BLOCK_SCALAR_RE.fullmatch(raw_val):
                block_indent = prop_indent
            if key == "uses":
                cur_has_uses = True
            elif key == "runs-on":
                cur_has_runs_on = True
            elif key == "timeout-minutes":
                cur_timeout = (lineno, raw_val)

    if in_jobs:
        _flush_job()
    return errors


def scan_workflow_job_timeouts(root: pathlib.Path) -> list[str]:
    """Fail if any runnable workflow job omits or misconfigures timeout-minutes."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.parent != workflows_dir or path.suffix.lower() not in {".yml", ".yaml"}:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_workflow_job_timeouts_source(text, rel))
    return errors


def check_workflow_checkout_persist_credentials_source(
    source: str, label: str
) -> list[str]:
    """Require every actions/checkout step to set persist-credentials: false."""
    errors: list[str] = []
    block_indent: int | None = None
    in_steps = False
    steps_indent: int | None = None
    step_item_indent: int | None = None
    step_prop_indent: int | None = None
    in_with = False
    with_indent: int | None = None
    with_key_indent: int | None = None

    cur_uses: tuple[int, str] | None = None
    cur_persist_credentials: tuple[int, str] | None = None

    def _flush_step() -> None:
        nonlocal cur_uses, cur_persist_credentials
        if cur_uses is not None:
            uses_line, ref = cur_uses
            action_name = ref.split("@", 1)[0].lower()
            if action_name == "actions/checkout":
                if cur_persist_credentials is None:
                    errors.append(
                        f"{label}:{uses_line}: actions/checkout step must set "
                        "'persist-credentials: false' under 'with:'"
                    )
                else:
                    pc_line, pc_val = cur_persist_credentials
                    if _unquote_yaml_scalar(pc_val).lower() != "false":
                        errors.append(
                            f"{label}:{pc_line}: actions/checkout step has "
                            f"persist-credentials={pc_val!r} (expected 'false')"
                        )
        cur_uses = None
        cur_persist_credentials = None

    def _reset_step_state() -> None:
        nonlocal step_prop_indent, in_with, with_indent, with_key_indent
        step_prop_indent = None
        in_with = False
        with_indent = None
        with_key_indent = None

    def _handle_step_property(lineno: int, prop_indent: int, text: str) -> None:
        nonlocal block_indent, cur_uses, in_with, with_indent, with_key_indent
        match = _YAML_KEY_RE.match(text)
        if not match:
            return
        key = match.group(1) or match.group(2) or match.group(3)
        raw_val = _strip_yaml_inline_comment(match.group(4) or "")
        if _YAML_BLOCK_SCALAR_RE.fullmatch(raw_val):
            block_indent = prop_indent
            return
        if key == "uses":
            cur_uses = (lineno, _unquote_yaml_scalar(raw_val))
        elif key == "with":
            in_with = True
            with_indent = prop_indent
            with_key_indent = None

    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if block_indent is not None:
            if indent > block_indent:
                continue
            block_indent = None

        is_list_item = stripped.startswith("- ") or stripped == "-"

        if in_steps and steps_indent is not None:
            if indent < steps_indent or (indent == steps_indent and not is_list_item):
                _flush_step()
                _reset_step_state()
                in_steps = False
                steps_indent = None
                step_item_indent = None

        if not in_steps:
            item = stripped[2:].lstrip(" ") if stripped.startswith("- ") else stripped
            match = _YAML_KEY_RE.match(item)
            if not match:
                continue
            key = match.group(1) or match.group(2) or match.group(3)
            raw_val = _strip_yaml_inline_comment(match.group(4) or "")
            if _YAML_BLOCK_SCALAR_RE.fullmatch(raw_val):
                block_indent = indent
                continue
            if key == "steps" and not raw_val:
                in_steps = True
                steps_indent = indent
                step_item_indent = None
            continue

        if step_item_indent is None:
            if is_list_item:
                step_item_indent = indent
            else:
                continue

        if indent == step_item_indent and is_list_item:
            _flush_step()
            _reset_step_state()
            if stripped.startswith("- "):
                item_text = stripped[2:].lstrip(" ")
                item_indent = indent + len(stripped) - len(item_text)
                step_prop_indent = item_indent
                _handle_step_property(lineno, item_indent, item_text)
            continue

        if indent <= step_item_indent:
            continue

        if in_with and with_indent is not None:
            if indent <= with_indent:
                in_with = False
                with_indent = None
                with_key_indent = None
            else:
                if with_key_indent is None:
                    with_key_indent = indent
                if indent == with_key_indent:
                    match = _YAML_KEY_RE.match(stripped)
                    if match:
                        key = match.group(1) or match.group(2) or match.group(3)
                        raw_val = _strip_yaml_inline_comment(match.group(4) or "")
                        if _YAML_BLOCK_SCALAR_RE.fullmatch(raw_val):
                            block_indent = indent
                        elif key == "persist-credentials":
                            cur_persist_credentials = (lineno, raw_val)
                continue

        if step_prop_indent is None:
            step_prop_indent = indent
        if indent == step_prop_indent:
            _handle_step_property(lineno, indent, stripped)

    if in_steps:
        _flush_step()
    return errors


def scan_workflow_checkout_persist_credentials(root: pathlib.Path) -> list[str]:
    """Fail if any workflow actions/checkout step omits persist-credentials: false."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.parent != workflows_dir or path.suffix.lower() not in {".yml", ".yaml"}:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_workflow_checkout_persist_credentials_source(text, rel))
    return errors


def _unquote_yaml_scalar(value: str) -> str:
    """Strip matching surrounding single or double quotes from a YAML scalar."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def check_workflow_action_pins_source(source: str, label: str) -> list[str]:
    """Require non-local GitHub Actions uses: refs to pin a 40-hex commit SHA."""
    errors: list[str] = []
    block_indent: int | None = None

    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if block_indent is not None:
            if indent > block_indent:
                continue
            block_indent = None

        item = stripped[2:].lstrip(" ") if stripped.startswith("- ") else stripped
        match = _YAML_KEY_RE.match(item)
        if not match:
            continue
        key = match.group(1) or match.group(2) or match.group(3)
        raw_val = _strip_yaml_inline_comment(match.group(4) or "")
        if _YAML_BLOCK_SCALAR_RE.fullmatch(raw_val):
            block_indent = indent
            continue
        if key != "uses":
            continue

        ref = _unquote_yaml_scalar(raw_val)
        if not ref or ref.startswith("./"):
            continue
        if ref.startswith("docker://"):
            if not WORKFLOW_DOCKER_DIGEST_RE.fullmatch(ref):
                errors.append(
                    f"{label}:{lineno}: unpinned container action reference {ref!r} "
                    "(pin to docker://<image>@sha256:<64-hex-digest>)"
                )
            continue
        if "@" not in ref or not WORKFLOW_COMMIT_SHA_RE.fullmatch(
            ref.rsplit("@", 1)[1]
        ):
            errors.append(
                f"{label}:{lineno}: unpinned GitHub Actions reference {ref!r} "
                "(pin to <owner>/<repo>@<40-hex-sha> # <version>)"
            )

    return errors


def scan_workflow_action_pins(root: pathlib.Path) -> list[str]:
    """Fail if any workflow uses: reference is not pinned to a 40-hex commit SHA."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.parent != workflows_dir or path.suffix.lower() not in {".yml", ".yaml"}:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_workflow_action_pins_source(text, rel))
    return errors


def _iter_logical_workflow_lines(source: str) -> list[tuple[int, str]]:
    """Join backslash-continued lines while preserving starting line numbers."""
    logical: list[tuple[int, str]] = []
    start_lineno: int | None = None
    parts: list[str] = []
    for lineno, raw_line in enumerate(source.splitlines(), 1):
        stripped = raw_line.strip()
        if not parts and (not stripped or stripped.startswith("#")):
            continue
        cleaned = _strip_yaml_inline_comment(raw_line)
        if not cleaned and not parts:
            continue
        if start_lineno is None:
            start_lineno = lineno
        if cleaned.endswith("\\"):
            parts.append(cleaned[:-1].rstrip())
            continue
        parts.append(cleaned)
        logical.append((start_lineno, " ".join(part for part in parts if part)))
        start_lineno = None
        parts = []
    if parts and start_lineno is not None:
        logical.append((start_lineno, " ".join(part for part in parts if part)))
    return logical


def _gh_release_download_has_pinned_tag(args_str: str) -> bool:
    """Return True if `gh release download` specifies a non-latest release tag."""
    try:
        tokens = shlex.split(args_str)
    except ValueError:
        tokens = args_str.split()
    positional: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            positional.extend(tokens[idx + 1 :])
            break
        if tok in _GH_RELEASE_DOWNLOAD_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        positional.append(tok)
        idx += 1
    return bool(positional) and all(tag.lower() != "latest" for tag in positional)


def check_workflow_supply_chain_source(source: str, label: str) -> list[str]:
    """Reject :latest container images, curl/wget | sh, and unpinned gh downloads."""
    errors: list[str] = []
    for lineno, line in _iter_logical_workflow_lines(source):
        for img_match in _MUTABLE_LATEST_IMAGE_RE.finditer(line):
            errors.append(
                f"{label}:{lineno}: mutable ':latest' container image reference "
                f"is forbidden ({img_match.group(0)}); pin by '@sha256:...' digest"
            )
        if _PIPE_TO_SHELL_RE.search(line):
            errors.append(
                f"{label}:{lineno}: piping curl/wget directly into a shell "
                "is forbidden; download a pinned artifact and verify SHA-256 first"
            )
        for gh_match in _GH_RELEASE_DOWNLOAD_RE.finditer(line):
            if not _gh_release_download_has_pinned_tag(gh_match.group(1)):
                errors.append(
                    f"{label}:{lineno}: unpinned 'gh release download' is forbidden; "
                    "specify an explicit release tag and verify checksums"
                )
    return errors


def scan_workflow_supply_chain(root: pathlib.Path) -> list[str]:
    """Fail if any workflow uses mutable :latest images or unverified downloads."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.parent != workflows_dir or path.suffix.lower() not in {".yml", ".yaml"}:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_workflow_supply_chain_source(text, rel))
    return errors


def run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
    """Run all non-CPD guardrail checks and return diagnostic messages."""
    errors: list[str] = []
    errors.extend(scan_privacy_and_local_paths(root))
    errors.extend(scan_bytecode_and_caches(root))
    errors.extend(scan_lazy_imports(root))
    errors.extend(scan_test_filename_issue_suffixes(root))
    errors.extend(scan_roadmap_stage_filenames(root))
    errors.extend(scan_pyproject_waivers(root, base_ref=base_ref))
    errors.extend(scan_docs_guardrails(root))
    errors.extend(scan_workflow_job_timeouts(root))
    errors.extend(scan_workflow_checkout_persist_credentials(root))
    errors.extend(scan_workflow_action_pins(root))
    errors.extend(scan_workflow_supply_chain(root))
    if base_ref:
        errors.extend(scan_pr_diff(root, base_ref))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=".",
        help="Repository root directory (defaults to current directory).",
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/main) to scan PR diff added lines.",
    )
    parser.add_argument(
        "--cpd",
        action="store_true",
        help="Run multiprocess copy-paste duplication check across src/.",
    )
    parser.add_argument(
        "--cpd-only",
        action="store_true",
        help="Run only the copy-paste duplication check.",
    )
    parser.add_argument(
        "--cpd-threshold",
        type=float,
        default=0.5,
        help="Maximum allowed duplicated-lines percentage (default: 0.5).",
    )
    parser.add_argument(
        "--cpd-min-lines",
        type=int,
        default=30,
        help="Minimum line span for a duplicated clone (default: 30).",
    )
    parser.add_argument(
        "--cpd-min-tokens",
        type=int,
        default=120,
        help="Minimum token length for a duplicated clone (default: 120).",
    )
    parser.add_argument(
        "--cpd-workers",
        type=int,
        default=None,
        help="Number of worker processes for CPD tokenization.",
    )
    parser.add_argument(
        "--cpd-summary",
        default=None,
        help="Optional Markdown file path to append the CPD summary.",
    )
    args = parser.parse_args(argv)
    root = pathlib.Path(args.root).resolve()

    errors: list[str] = []
    if not args.cpd_only:
        errors.extend(run_all(root, base_ref=args.base_ref))
        if args.base_ref:
            for adv in collect_oversized_file_advisories(root, args.base_ref):
                print(f"ADVISORY: {adv}", flush=True)

    if args.cpd or args.cpd_only:
        ok, cpd_errs = run_cpd(
            root,
            min_lines=args.cpd_min_lines,
            min_tokens=args.cpd_min_tokens,
            threshold=args.cpd_threshold,
            workers=args.cpd_workers,
            summary_path=args.cpd_summary,
        )
        if not ok:
            errors.extend(cpd_errs)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print("CI_GUARDRAILS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
