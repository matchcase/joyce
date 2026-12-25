# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Weights-download step in the Quickstart so a fresh clone runs end-to-end.
- Configurable DeepSeek endpoint via `DEEPSEEK_BASE_URL`.
- Reproducible data transform: per-conversation seeded RNG (`seed` on
  `transform_all`, default 42).
- `CONTRIBUTING.md`, `SECURITY.md`, and this changelog.

### Changed
- `scripts/train.py` defaults now match `joyce/train/run.py`
  (`batch_size=1`, `grad_accum=16`) for 8GB VRAM.
- Single shared `transformers` #43032 patch (`joyce/_transformers_patch.py`)
  used by both training and inference.
- `plot_training.py` derives the dataset pie chart from `SOURCE_LIMITS` and
  computes the masking breakdown from the real tokenized dataset.
- `smoke_data_pipeline.py` samples a small fixed number per source instead of
  full production limits.

### Fixed
- `fetch_all` no longer aborts the whole run when a single source fails.
- `check_tokenizer.py` verifies all 10 special tokens.
- `chat.sh` uses `python` (not `python3`) to match the uv venv.
- README token count and training-config accuracy.

## [0.1.0]

Initial release: continuous stream-of-consciousness language model.

### Added
- QLoRA fine-tuning of Qwen3.5-4B-Base with custom loss masking.
- Stream inference harness with async generation, idle decay, and cancellable
  interrupts.
- Ten special tokens mapped to native control-token slots (no embedding resize).
- Tool registry with built-in tools and harness-injected tool definitions.
- Data pipeline: dataset fetching, DeepSeek monologue transform, validation.
- Full-screen TUI with entropy visualization and session recording/replay.

[Unreleased]: https://github.com/matchcase/joyce/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/matchcase/joyce/releases/tag/v0.1.0
