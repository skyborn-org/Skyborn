# Repository Guidelines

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
