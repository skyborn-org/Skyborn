# Skyborn Agent & Contributor Guidelines

## Local Verification Commands

Run commands with `-B` (or `PYTHONDONTWRITEBYTECODE=1`) to avoid leaving `__pycache__` or `.pytest_cache` directories inside `src/`, `tests/`, or `tools/`.

### Static Documentation Integrity Check

Before pushing documentation or GitHub Pages workflow changes, run the same static docs validation gate used by `.github/workflows/docs-pages.yml` and `.github/workflows/test-coverage.yml`:

```bash
python -B tools/check_docs_integrity.py
```

This verifies that all 19 required static docs files exist, that every local `href` and `src` reference in `docs/*.html` and `docs/tutorials/*.html` resolves to an existing file, and that no forbidden inverse-Laplacian references appear in static docs assets. You can also pass an alternate docs root directory path for isolated testing:

```bash
python -B tools/check_docs_integrity.py /path/to/docs
```

### CI Guardrails & Code Quality

```bash
python3 -B tools/check_ci_guardrails.py
ruff check --no-cache src tests tools
python -B -m pytest -o addopts= -p no:cacheprovider tests/test_check_docs_integrity.py -q
```
