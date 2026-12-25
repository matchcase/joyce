# Contributing to Joyce

Thanks for your interest in improving Joyce! This is a research project, so
contributions of all sizes (bug fixes, docs, dataset/transform improvements,
or experiments) are welcome.

## Development setup

Joyce uses [uv](https://docs.astral.sh/uv/) for dependency management. The
project targets **CUDA 13** (see the note in `pyproject.toml` for running on a
different CUDA version, CPU, or macOS).

```bash
git clone https://github.com/matchcase/joyce.git
cd joyce
uv sync
```

## Before you open a pull request

Run the test suite and the linter, both of which CI-equivalent checks expect to
pass:

```bash
uv run pytest
uv run ruff check joyce/ scripts/ tests/
```

- Keep changes focused; one logical change per pull request.
- Match the surrounding code style (ruff config lives in `pyproject.toml`).
- Add or update tests for behavior changes.
- Update `README.md` / `docs/` and `CHANGELOG.md` when user-facing behavior
  changes.

## Reporting bugs and requesting features

Open an issue at https://github.com/matchcase/joyce/issues with enough detail to
reproduce (command, environment, expected vs actual). For security issues, see
[SECURITY.md](SECURITY.md) instead of filing a public issue.
