# Repository Guidelines

## Packaging & Pure-Python Wheel Verification

`skyborn` builds a pure-Python `py3-none-any` wheel using `hatchling`. Always run Python with `-B` (or `PYTHONDONTWRITEBYTECODE=1`) to avoid leaving `__pycache__` or `.pyc` artifacts in the repository.

### Build wheel and source distribution locally

```bash
python -B -m pip install --upgrade pip build
python -B -m build --outdir dist
```

### Verify pure-Python wheel installation without compiling

Run the following in an isolated virtual environment (or clean Python environment) to verify that the built wheel installs without dependencies or bytecode compilation and exposes the expected `skyborn.__version__`:

```bash
WHEEL=$(python -B -c "import glob; print(glob.glob('dist/skyborn-*-py3-none-any.whl')[0])")
python -B -m pip install --no-deps --no-compile "$WHEEL"
python -B -c "import skyborn; print('skyborn pure wheel import passed:', skyborn.__version__)"
```

To match CI's version parity check in `.github/workflows/build-wheels.yml`, set `EXPECTED_VERSION` to the version defined in `src/skyborn/__init__.py`:

```bash
EXPECTED_VERSION=$(python -B -c "import ast, pathlib; tree = ast.parse(pathlib.Path('src/skyborn/__init__.py').read_text(encoding='utf-8')); print(next(ast.literal_eval(s.value) for s in tree.body if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__version__' for t in s.targets)))")
python -B -c "import os, skyborn; assert skyborn.__version__ == os.environ['EXPECTED_VERSION']; print('skyborn pure wheel import passed:', skyborn.__version__)"
```

Clean up `dist/` before committing.

## CI Guardrails

Before pushing changes, run the repository CI guardrails check without creating bytecode or cache artifacts:

```bash
python3 -B tools/check_ci_guardrails.py
```

When validating a pull request branch against `main`, include `--base-ref origin/main`:

```bash
python3 -B tools/check_ci_guardrails.py --base-ref origin/main
```

### Workflow Job Timeouts

- Every runnable GitHub Actions job under `.github/workflows/*.yml` and `.github/workflows/*.yaml` must declare an explicit positive integer `timeout-minutes` value of `60` or less.
- Reusable workflow caller jobs that declare `uses:` without `runs-on:` are exempt because GitHub Actions forbids `timeout-minutes` on caller jobs.
- Keep `src/`, `tests/`, and `tools/` free of `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, and `.mypy_cache/`.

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
