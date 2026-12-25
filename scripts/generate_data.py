"""CLI entrypoint: run the full data pipeline (fetch → transform → validate)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from joyce.data.fetch import fetch_all
from joyce.data.transform import transform_all
from joyce.data.validate import validate_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Joyce training data")
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip fetching source datasets (use existing raw data)",
    )
    parser.add_argument(
        "--skip-transform",
        action="store_true",
        help="Skip DeepSeek transformation (use existing processed data)",
    )
    parser.add_argument(
        "--remove-invalid",
        action="store_true",
        help="Remove invalid examples from processed JSONL after validation",
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=Path("data/raw/conversations.jsonl"),
    )
    parser.add_argument(
        "--processed-path",
        type=Path,
        default=Path("data/processed/stream_examples.jsonl"),
    )
    args = parser.parse_args()

    # Step 1: Fetch
    if not args.skip_fetch:
        print("=" * 60)
        print("Step 1: Fetching source datasets")
        print("=" * 60)
        fetch_all(output_path=args.raw_path)
    else:
        print("Skipping fetch (--skip-fetch)")

    # Step 2: Transform
    if not args.skip_transform:
        print("\n" + "=" * 60)
        print("Step 2: Transforming to stream format via DeepSeek")
        print("=" * 60)
        asyncio.run(transform_all(
            input_path=args.raw_path,
            output_path=args.processed_path,
        ))
    else:
        print("Skipping transform (--skip-transform)")

    # Step 3: Validate
    print("\n" + "=" * 60)
    print("Step 3: Validating generated examples")
    print("=" * 60)
    validate_all(
        input_path=args.processed_path,
        remove_invalid=args.remove_invalid,
    )


if __name__ == "__main__":
    main()
