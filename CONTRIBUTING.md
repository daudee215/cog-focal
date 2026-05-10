# Contributing to cog-focal

Bug reports, feature requests, and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/daudee215/cog-focal.git
cd cog-focal
uv venv && uv pip install -e ".[dev]"
pre-commit install
```

## Running tests

```bash
pytest -v                          # unit + integration
pytest tests/benchmark/ --benchmark-only  # benchmarks
```

## Code style

`ruff check .` and `mypy --strict src/` must pass. Run `pre-commit run --all-files`
before opening a PR.

## Opening a PR

- One logical change per PR.
- Include tests for any new kernel.
- Update ROADMAP.md if the feature belongs to a future milestone.
