## Description

<!-- What problem does this solve? Link to an issue if applicable (e.g. Closes #42) -->

## Type of change

- [ ] Bug fix (non-breaking fix for an existing issue)
- [ ] New feature (non-breaking additive change)
- [ ] Performance improvement
- [ ] Documentation update
- [ ] Refactor (no functional change)
- [ ] Tests only

## Checklist

- [ ] Tests pass locally with the coverage gate: `python -m pytest -q -n 4 --cov`
- [ ] Linting is clean: `python -m ruff check src/ tests/ scripts/ benchmarks/ studies/validation/`
- [ ] Types are clean: `python -m mypy`
- [ ] New code has tests — or explain why not: <!-- your explanation here -->
- [ ] A defect fix starts with a test that failed before the fix
- [ ] ADR created or updated in `docs/adr/` if an architectural decision was made
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] `config/default.yaml` regenerated if a `SimConfig` field or default changed:
      `python -m nv_maser config --defaults --output config/default.yaml`
- [ ] Docker image still builds: `docker build .` (CI builds and probes it)

## Notes for reviewer

<!-- Anything the reviewer should pay particular attention to, or that guided design decisions -->
