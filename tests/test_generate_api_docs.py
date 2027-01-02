"""Unit tests for the automated API reference generator (tools/generate_api_docs.py)."""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
from types import ModuleType
from typing import ForwardRef, Optional, Union

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GENERATOR_PATH = REPO_ROOT / "tools" / "generate_api_docs.py"
DOCS_API_PATH = REPO_ROOT / "docs" / "api.html"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("generate_api_docs", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_render_inline_markup_converts_rst_and_sphinx_roles_cleanly() -> None:
    gen = _load_generator()
    raw = (
        "Returned by :func:`curly_vector` and forwarded to :class:`CurlyVectorKey` "
        "or :meth:`matplotlib.figure.Figure.colorbar` in :mod:`skybornplot`. "
        'Use ``arrowstyle="->"`` with `.LineCollection` and ``x < y``.'
    )
    rendered = gen.render_inline_markup(raw)
    assert "``" not in rendered
    assert ":func:" not in rendered
    assert ":class:" not in rendered
    assert ":meth:" not in rendered
    assert ":mod:" not in rendered
    assert "`<code>" not in rendered
    assert "</code>`" not in rendered
    assert "<code>curly_vector</code>" in rendered
    assert "<code>CurlyVectorKey</code>" in rendered
    assert "<code>matplotlib.figure.Figure.colorbar</code>" in rendered
    assert "<code>skybornplot</code>" in rendered
    assert "<code>arrowstyle=&quot;-&gt;&quot;</code>" in rendered
    assert "<code>LineCollection</code>" in rendered
    assert "<code>x &lt; y</code>" in rendered
    assert rendered.count("<code>") == rendered.count("</code>")


def test_parse_docstring_handles_grouped_params_and_multi_item_returns() -> None:
    gen = _load_generator()
    doc = """
    Fill between two curves with a smooth relative gradient.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Target axes.
    x, y1, y2 : array-like
        Coordinates of the two bounding curves.

    Returns
    -------
    CurlyVectorPlotSet
        Container object with attributes

        - ``lines``: `.LineCollection` of the curved vector shafts.
        - ``arrows``: tuple of arrow-head artists added to the axes.
    """
    parsed = gen.parse_docstring(doc)
    assert parsed.summary == "Fill between two curves with a smooth relative gradient."
    assert [p.raw_name for p in parsed.params] == ["ax", "x, y1, y2"]
    assert parsed.params[1].member_names == ("x", "y1", "y2")
    returns_html = gen.render_returns_html(parsed.returns, None)
    assert "<li><code>lines</code>:" in returns_html
    assert "<li><code>arrows</code>:" in returns_html
    assert "`<code>" not in returns_html


def test_format_annotation_normalizes_union_and_forward_ref_across_versions() -> None:
    gen = _load_generator()
    assert (
        gen._format_annotation(Union[np.ndarray, ForwardRef("xr.DataArray")])
        == "ndarray | DataArray"
    )
    assert gen._format_annotation(Optional[int]) == "int | None"
    assert gen._format_annotation(int | None) == "int | None"
    assert gen._format_annotation(list[Union[int, str]]) == "list[int | str]"
    assert gen._format_annotation(tuple[Union[float, None], ...]) == (
        "tuple[float | None, ...]"
    )
    assert gen._format_default(object()) == "<unset>"
    assert "0x" not in gen._format_default(object())


def test_render_inline_markup_converts_rst_external_links_safely() -> None:
    gen = _load_generator()
    raw = (
        "Uses an `ECMWF formulation <https://dx.doi.org/10.5065/D6HX19NH>`__ and "
        "the `CF spec <http://cfconventions.org/>`_. "
        "Unsafe `click <javascript:alert(1)>`_ stays code."
    )
    rendered = gen.render_inline_markup(raw)
    assert (
        '<a class="api-ext-link" href="https://dx.doi.org/10.5065/D6HX19NH" '
        'target="_blank" rel="noopener noreferrer">ECMWF formulation</a>'
    ) in rendered
    assert (
        '<a class="api-ext-link" href="http://cfconventions.org/" '
        'target="_blank" rel="noopener noreferrer">CF spec</a>'
    ) in rendered
    assert "</code>__" not in rendered
    assert "javascript:alert(1)" in rendered
    assert 'href="javascript:' not in rendered


def test_format_default_renders_numpy_arrays_on_single_line() -> None:
    gen = _load_generator()
    small = np.array([1.0, 2.5, 3.0], dtype=np.float32)
    large = np.linspace(100000.0, 100.0, 21, dtype=np.float32)
    empty = np.array([], dtype=np.float64)

    small_s = gen._format_default(small)
    large_s = gen._format_default(large)
    empty_s = gen._format_default(empty)

    assert "\n" not in small_s
    assert "\n" not in large_s
    assert "\n" not in empty_s
    assert small_s == "array([1, 2.5, 3], dtype=float32)"
    assert large_s == "array([100000, 95005, ..., 100], shape=(21,), dtype=float32)"
    assert empty_s == "array([], shape=(0,), dtype=float64)"


def test_checked_in_api_html_matches_generator_and_passes_validation() -> None:
    gen = _load_generator()
    assert gen.main(["--check"]) == 0

    html_text = DOCS_API_PATH.read_text(encoding="utf-8")
    assert gen.validate_api_html(html_text) == []
    assert "<td>—</td>" not in html_text

    # Verify every <details class="api-entry"> has a unique api-... id & permalink
    entry_tags = re.findall(r'<details\b[^>]*\bclass="api-entry"[^>]*>', html_text)
    assert len(entry_tags) >= 87
    entry_ids = [
        m.group(1)
        for tag in entry_tags
        if (m := re.search(r'\bid="(api-[a-z0-9-]+)"', tag)) is not None
    ]
    assert len(entry_ids) == len(entry_tags)
    assert len(set(entry_ids)) == len(entry_ids)
    assert "api-interp-hybrid-to-pressure" in entry_ids
    assert 'data-permalink-id="api-interp-hybrid-to-pressure"' in html_text

    # Verify interp_hybrid_to_pressure renders clickable link & single-line default
    ihp_match = re.search(
        r'<details id="api-interp-hybrid-to-pressure".*?</details>',
        html_text,
        re.S,
    )
    assert ihp_match is not None
    ihp_html = ihp_match.group(0)
    assert (
        '<a class="api-ext-link" href="https://dx.doi.org/10.5065/D6HX19NH"' in ihp_html
    )
    assert "shape=(21,), dtype=float32" in ihp_html

    # Verify #gridfill card documents all 7 unified symbols + 3 legacy symbols
    gf_match = re.search(
        r'<div class="api-card" id="gridfill">.*?</div>\s*</div>\s*</div>',
        html_text,
        re.S,
    )
    assert gf_match is not None
    gf_card = gf_match.group(0)
    gf_names = re.findall(r'<span class="api-entry__name">([^<]+)</span>', gf_card)
    for expected in (
        "gridfill.gridfill",
        "gridfill.gridfill_vector",
        "GridFillPlan",
        "GridFillInfo",
        "SphericalPlan",
        "ReducedPlan",
        "gridfill.xarray.gridfill",
        "gridfill.fill",
        "gridfill.xarray.fill",
        "gridfill.xarray.fill_multiple",
    ):
        assert expected in gf_names, f"Missing {expected} in #gridfill card: {gf_names}"

    # Verify plotting section requirements explicitly
    plot_match = re.search(r'<section id="plot".*?</section>', html_text, re.S)
    assert plot_match is not None
    plot_section = plot_match.group(0)

    assert "(*args, **kwargs)" not in plot_section
    assert "result._skyborn_contour_arrows" in plot_section
    assert "_skyborn_arrow_contour_artists" not in plot_section
    assert "See signature above." not in plot_section

    # Verify gradient_fill_between and add_centered_axes have no duplicate param rows
    for fn_name, expected_group in (
        ("gradient_fill_between", "x, y1, y2"),
        ("add_centered_axes", "ax1, ax2"),
    ):
        entry_match = re.search(
            rf'<span class="api-entry__name">{fn_name}</span>.*?</details>',
            plot_section,
            re.S,
        )
        assert entry_match is not None
        entry_html = entry_match.group(0)
        param_names = re.findall(
            r'<td class="param-name"><code>([^<]+)</code></td>', entry_html
        )
        assert expected_group in param_names
        for member in expected_group.split(", "):
            assert member not in param_names

    # Verify curly_vector returns include both lines and arrows
    cv_match = re.search(
        r'<span class="api-entry__name">curly_vector</span>.*?</details>',
        plot_section,
        re.S,
    )
    assert cv_match is not None
    assert "<code>lines</code>" in cv_match.group(0)
    assert "<code>arrows</code>" in cv_match.group(0)

    # Verify createFigure has a real description and parameter descriptions
    cf_match = re.search(
        r'<span class="api-entry__name">createFigure</span>.*?</details>',
        plot_section,
        re.S,
    )
    assert cf_match is not None
    assert '<p class="api-entry__desc"></p>' not in cf_match.group(0)
    assert "Width and height of the figure in inches." in cf_match.group(0)


@pytest.mark.parametrize(
    ("bad_snippet", "expected_substr"),
    [
        ("curly_vector(*args, **kwargs)", "(*args, **kwargs)"),
        ("Use ``density=1`` here.", "double-backtick"),
        ("Returned by :func:`curly_vector`.", "Sphinx role"),
        ("Broken `<code>tag</code>`.", "malformed or nested <code>"),
        ("result._skyborn_arrow_contour_artists", "_skyborn_arrow_contour_artists"),
        ('<p class="api-entry__desc"></p>', "empty <p class='api-entry__desc'>"),
        ("See signature above.", "See signature above."),
        ("<tr><td><code>x</code></td><td>int</td><td>—</td></tr>", "blank parameter"),
        (
            "See <code>ECMWF formulation &lt;https://example.com&gt;</code>__.",
            "leaked rST external link",
        ),
        (
            "default: array([100000., 92500.,\n  100.], dtype=float32)",
            "multi-line NumPy array repr",
        ),
        ('<details class="api-entry">no id</details>', "missing a deterministic"),
        (
            '<details id="api-sample" class="api-entry">dup</details>',
            "duplicate API entry id",
        ),
    ],
)
def test_validate_api_html_catches_regressions(
    bad_snippet: str, expected_substr: str
) -> None:
    gen = _load_generator()
    baseline = (
        '<input id="api-filter" /><button id="api-expand-toggle"></button>'
        '<div id="api-filter-status"></div>'
        '<details id="api-sample" class="api-entry">'
        "result._skyborn_contour_arrows</details>"
    )
    errors = gen.validate_api_html(baseline + bad_snippet)
    assert any(expected_substr in err for err in errors), errors


def test_optional_extras_detected_and_rendered_in_api_html() -> None:
    gen = _load_generator()
    from skyborn.calc import granger_causality, mann_kendall_xarray
    from skyborn.calc.calculations import calculate_theta_se
    from skyborn.calc.ventilation import absolute_vorticity_850
    from skyborn.interp import NearestRegridder, triple_to_grid

    assert gen._detect_optional_extras(granger_causality) == ("causality",)
    assert gen._detect_optional_extras(mann_kendall_xarray) == ("dask",)
    assert gen._detect_optional_extras(triple_to_grid) == ("dask",)
    assert gen._detect_optional_extras(NearestRegridder) == ("regrid",)
    assert gen._detect_optional_extras(calculate_theta_se) == ("meteo",)
    assert gen._detect_optional_extras(absolute_vorticity_850) == ("meteo",)

    html_text = DOCS_API_PATH.read_text(encoding="utf-8")
    for extra in ("meteo", "causality", "dask", "regrid"):
        assert f"EXTRA: [{extra}]" in html_text
        assert f"pip install &quot;skyborn[{extra}]&quot;" in html_text
