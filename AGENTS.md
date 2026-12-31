# Skyborn Agent & Local Development Instructions

## Environment Setup

Install Skyborn in editable mode with the pinned CI constraints so local test runs match GitHub Actions:

```bash
python -B -m pip install --upgrade pip hatchling
python -B -m pip install --no-compile -c requirements/constraints-ci.txt -e .
python -B -m pip install --no-compile -c requirements/constraints-ci.txt -r requirements/dev.txt pytest-xdist "coverage[toml]"
```

Always keep `PYTHONDONTWRITEBYTECODE=1` or pass `-B` to Python commands and `-p no:cacheprovider` to `pytest` so no `__pycache__`, `*.pyc`, or `.pytest_cache` artifacts are written under `src/`, `tests/`, `tools/`, or `.github/`.

## Local Test Commands

### Unit tests (zero-bytecode CI parity)

```bash
python -B -m pytest -o addopts= -p no:cacheprovider -q
```

Verify that no bytecode or cache artifacts were created:

```bash
find src tests tools -name "__pycache__" -o -name "*.pyc" -o -name ".pytest_cache"
```

### Test suite with coverage

```bash
python -B -m pytest tests/ -p no:cacheprovider \
  --cov=src/skyborn \
  --cov-report=xml \
  --cov-report=html \
  --cov-report=term-missing \
  --cov-fail-under=15 \
  -v --tb=short
```

Remove generated coverage artifacts (`coverage.xml`, `htmlcov/`, `.coverage`) before committing if not needed.

## Lint, Typecheck, and CI Guardrails

### Ruff

```bash
ruff check --no-cache src tests tools
```

### Mypy (Python 3.10 and 3.12 targets)

```bash
python -B -m mypy --config-file pyproject.toml --python-version 3.10 --no-incremental --cache-dir /dev/null src/skyborn tools
python -B -m mypy --config-file pyproject.toml --python-version 3.12 --no-incremental --cache-dir /dev/null src/skyborn tools
```

### CI Guardrails & Copy-Paste Duplication (CPD)

```bash
python3 -B tools/check_ci_guardrails.py
python3 -B tools/check_ci_guardrails.py --base-ref origin/main
python3 -B tools/check_ci_guardrails.py --cpd --cpd-threshold 0.5
```

### GitHub Actions workflow lint

```bash
actionlint
```
