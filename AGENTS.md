# Skyborn Contributor and Agent Guide

This guide documents the exact local verification commands that match
`.github/workflows/stable-ci.yml`, `.github/workflows/pre-commit-ci.yml`, and
`.github/workflows/build-wheels.yml`.
Run all Python commands with `-B` (or `PYTHONDONTWRITEBYTECODE=1`) and
cache-disabled flags so zero bytecode or cache artifacts (`__pycache__`,
`*.pyc`, `.pytest_cache`, `.ruff_cache`, `.mypy_cache`) are left in the tree.

## Local Verification Commands

### 1. Ruff Lint (matches `stable-ci.yml`)

```bash
ruff check --no-cache src tests tools
```

### 2. Static Type Checking with Mypy (Python 3.10 and 3.12)

```bash
python -B -m mypy --config-file pyproject.toml --python-version 3.10 --no-incremental --cache-dir /dev/null src/skyborn tools
python -B -m mypy --config-file pyproject.toml --python-version 3.12 --no-incremental --cache-dir /dev/null src/skyborn tools
```

### 3. CI Guardrails (privacy, zero-bytecode, lazy-import, waiver ratchet, PR diff)

```bash
python3 -B tools/check_ci_guardrails.py
```

When validating a pull request branch against `origin/main`:

```bash
python3 -B tools/check_ci_guardrails.py --base-ref origin/main
```

### 4. Copy-Paste Duplication (CPD) Check

```bash
python3 -B tools/check_ci_guardrails.py --cpd --cpd-threshold 0.5
```

### 5. Unit Test Suite (matches `stable-ci.yml`)

```bash
python -B -m pytest -o addopts= -p no:cacheprovider -q
```

### 6. Pre-commit Hooks (full local parity)

```bash
pre-commit run --all-files
```

## Guardrail Policies

- **Zero bytecode and cache artifacts**: Always pass `-B`, `--no-cache`,
  `-p no:cacheprovider`, and `--no-incremental --cache-dir /dev/null`.
- **Ruff waiver ratchet**: Directory-wide glob ignores (such as `"src/**"` or
  `"tests/**"`) and ignores for high-signal defect rules (`E721`, `E722`,
  `E741`, `F401`, `F541`, `F811`, `F841`) are forbidden in
  `[tool.ruff.lint.per-file-ignores]`. All new files must pass every Ruff rule.
- **Mypy waiver ratchet**: Do not add new modules to `[[tool.mypy.overrides]]`
  with `ignore_errors = true`. When fixing type errors in a legacy module,
  remove it from `[[tool.mypy.overrides]]` so the ratchet locks in the gain.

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
