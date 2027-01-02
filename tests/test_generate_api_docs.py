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


def test_checked_in_api_html_matches_generator_and_passes_validation() -> None:
    gen = _load_generator()
    assert gen.main(["--check"]) == 0

    html_text = DOCS_API_PATH.read_text(encoding="utf-8")
    assert gen.validate_api_html(html_text) == []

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
    ],
)
def test_validate_api_html_catches_regressions(
    bad_snippet: str, expected_substr: str
) -> None:
    gen = _load_generator()
    baseline = (
        '<input id="api-filter" /><button id="api-expand-toggle"></button>'
        '<details class="api-entry">result._skyborn_contour_arrows</details>'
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
