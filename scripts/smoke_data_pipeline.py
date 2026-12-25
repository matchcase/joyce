"""End-to-end smoke test of the data pipeline.

Pulls a sample from each dataset (OASST2, WildChat, Capybara, ToolACE) and
runs the DeepSeek transform against /tmp output. Useful for verifying API
keys and pipeline plumbing without touching production paths.

Usage: uv run python scripts/smoke_data_pipeline.py
Output: /tmp/joyce_smoke/output.jsonl
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from joyce.data.fetch import fetch_capybara, fetch_oasst2, fetch_toolace, fetch_wildchat
from joyce.data.transform import transform_all

# Small per-source sample: this is a plumbing/credentials smoke test, not a
# production run -- transform_all hits the paid DeepSeek API per conversation.
SMOKE_N = 5
OUTPUT_DIR = Path("/tmp/joyce_smoke")
INPUT_FILE = OUTPUT_DIR / "input.jsonl"
OUTPUT_FILE = OUTPUT_DIR / "output.jsonl"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_samples: list[dict] = []
    for name, fn in [
        ("oasst2", fetch_oasst2),
        ("wildchat", fetch_wildchat),
        ("capybara", fetch_capybara),
        ("toolace", fetch_toolace),
    ]:
        try:
            all_samples.extend(fn(SMOKE_N))
        except Exception as e:
            print(f"  SKIP {name}: {e}")

    print(f"\nTotal samples: {len(all_samples)}")

    with open(INPUT_FILE, "w") as f:
        for s in all_samples:
            f.write(json.dumps(s) + "\n")

    OUTPUT_FILE.unlink(missing_ok=True)

    print("\nTransforming...")
    count = asyncio.run(transform_all(INPUT_FILE, OUTPUT_FILE))
    print(f"\nDone: {count}/{len(all_samples)} succeeded")


if __name__ == "__main__":
    main()
