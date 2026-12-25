#!/usr/bin/env bash
# Launch Joyce TUI chat with 4-bit quantization (8GB VRAM)
# Suppress Triton JIT warnings (CPython 3.12 vs glibc _POSIX_C_SOURCE mismatch)
export CFLAGS="-Wno-macro-redefined"
exec uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit "$@"
