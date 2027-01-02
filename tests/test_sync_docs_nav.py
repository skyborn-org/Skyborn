"""Tests for tools/sync_docs_nav.py navigation manifest synchronization and validation."""

from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "tools" / "sync_docs_nav.py"


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("sync_docs_nav", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["sync_docs_nav"] = module
    spec.loader.exec_module(module)
    return module


def _copy_docs_fixture(tmp_path: pathlib.Path) -> pathlib.Path:
    docs_dst = tmp_path / "docs"
    docs_dst.mkdir()
    shutil.copy2(
        REPO_ROOT / "docs" / "nav-manifest.json", docs_dst / "nav-manifest.json"
    )
    shutil.copy2(REPO_ROOT / "docs" / "app.js", docs_dst / "app.js")
    for html_file in (REPO_ROOT / "docs").glob("*.html"):
        shutil.copy2(html_file, docs_dst / html_file.name)
    tut_dst = docs_dst / "tutorials"
    tut_dst.mkdir()
    for html_file in (REPO_ROOT / "docs" / "tutorials").glob("*.html"):
        shutil.copy2(html_file, tut_dst / html_file.name)
    return docs_dst


def test_repo_docs_nav_check_passes():
    mod = _load_sync_module()
    docs_dir = REPO_ROOT / "docs"
    rc, changed, errors = mod.run_sync(
        docs_dir,
        docs_dir / "nav-manifest.json",
        check=True,
    )
    assert rc == 0
    assert changed == []
    assert errors == []


def test_check_fails_when_topbar_order_drifts(tmp_path: pathlib.Path):
    mod = _load_sync_module()
    docs_dir = _copy_docs_fixture(tmp_path)
    api_html = docs_dir / "api.html"
    text = api_html.read_text(encoding="utf-8")
    drifted = text.replace(
        '<a href="api.html" class="nav-link hud-label is-active" aria-current="page" data-i18n="nav.api">API REFERENCE</a>\n'
        '          <a href="tutorials.html" class="nav-link hud-label" data-i18n="nav.tutorials">TUTORIALS</a>',
        '<a href="tutorials.html" class="nav-link hud-label" data-i18n="nav.tutorials">TUTORIALS</a>\n'
        '          <a href="api.html" class="nav-link hud-label is-active" aria-current="page" data-i18n="nav.api">API REFERENCE</a>',
    )
    assert drifted != text
    api_html.write_text(drifted, encoding="utf-8")

    rc, changed, errors = mod.run_sync(
        docs_dir,
        docs_dir / "nav-manifest.json",
        check=True,
    )
    assert rc == 1
    assert "api.html" in changed
    assert any("docs/api.html" in err for err in errors)


def test_check_fails_when_footer_label_drifts(tmp_path: pathlib.Path):
    mod = _load_sync_module()
    docs_dir = _copy_docs_fixture(tmp_path)
    tut_html = docs_dir / "tutorials" / "spharm_tutorial.html"
    text = tut_html.read_text(encoding="utf-8")
    drifted = text.replace(
        '<a href="../api.html" data-i18n="foot.api">API REFERENCE</a>',
        '<a href="../api.html" data-i18n="foot.api">API</a>',
    )
    assert drifted != text
    tut_html.write_text(drifted, encoding="utf-8")

    rc, changed, errors = mod.run_sync(
        docs_dir,
        docs_dir / "nav-manifest.json",
        check=True,
    )
    assert rc == 1
    assert "tutorials/spharm_tutorial.html" in changed
    assert any("docs/tutorials/spharm_tutorial.html" in err for err in errors)


def test_check_fails_when_app_js_i18n_diverges(tmp_path: pathlib.Path):
    mod = _load_sync_module()
    docs_dir = _copy_docs_fixture(tmp_path)
    app_js = docs_dir / "app.js"
    text = app_js.read_text(encoding="utf-8")
    drifted = text.replace("'foot.tut': '教程图库',", "'foot.tut': '教程中心',", 1)
    assert drifted != text
    app_js.write_text(drifted, encoding="utf-8")

    rc, _changed, errors = mod.run_sync(
        docs_dir,
        docs_dir / "nav-manifest.json",
        check=True,
    )
    assert rc == 1
    assert any("foot.tut" in err for err in errors)


def test_sync_populates_new_tutorial_page_with_relative_paths(tmp_path: pathlib.Path):
    mod = _load_sync_module()
    docs_dir = _copy_docs_fixture(tmp_path)
    new_tut = docs_dir / "tutorials" / "new_example_tutorial.html"
    new_tut.write_text(
        """<!DOCTYPE html>
<html lang="en">
<body>
  <header class="topbar">
    <nav class="topbar-nav" aria-label="Primary navigation">
      <!-- NAV:TOPBAR:START -->
      <!-- NAV:TOPBAR:END -->
    </nav>
  </header>
  <footer class="site-footer">
    <div class="footer-links hud-label">
      <!-- NAV:FOOTER:START -->
      <!-- NAV:FOOTER:END -->
      <a href="#nb-top" data-i18n="foot.top">TOP ↑</a>
    </div>
  </footer>
</body>
</html>
""",
        encoding="utf-8",
    )

    rc, changed, errors = mod.run_sync(
        docs_dir,
        docs_dir / "nav-manifest.json",
        check=False,
    )
    assert rc == 0
    assert errors == []
    assert "tutorials/new_example_tutorial.html" in changed

    rendered = new_tut.read_text(encoding="utf-8")
    assert (
        'href="../index.html" class="nav-link hud-label" data-i18n="nav.home"'
        in rendered
    )
    assert (
        'href="../tutorials.html" class="nav-link hud-label is-active" '
        'aria-current="page" data-i18n="nav.tutorials"' in rendered
    )
    assert 'href="../changelog.html" data-i18n="foot.chg">CHANGELOG</a>' in rendered
    assert '<a href="#nb-top" data-i18n="foot.top">TOP ↑</a>' in rendered

    rc_check, changed_check, errors_check = mod.run_sync(
        docs_dir,
        docs_dir / "nav-manifest.json",
        check=True,
    )
    assert rc_check == 0
    assert changed_check == []
    assert errors_check == []
