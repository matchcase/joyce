"""CLI entrypoint: interactive inference with trained Joyce model."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from joyce.inference.harness import GenerationConfig, StreamHarness


def main() -> None:
    parser = argparse.ArgumentParser(description="Joyce stream-of-consciousness chat")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to trained model or adapter directory",
    )
    parser.add_argument(
        "--seed",
        default="I am Joyce. I think before I speak, and I always have something on my mind.",
        help="Seed thought to start the stream",
    )
    parser.add_argument(
        "--max-think",
        type=int,
        default=1024,
        help="Force <say> after N thinking tokens without speaking",
    )
    parser.add_argument(
        "--max-say",
        type=int,
        default=512,
        help="Max say tokens before forced close",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--4bit",
        action="store_true",
        dest="load_4bit",
        help="Load model in 4-bit quantization (for 8GB VRAM GPUs)",
    )
    parser.add_argument(
        "--adaptive-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scale idle delay by input complexity (default: on)",
    )
    parser.add_argument(
        "--record",
        type=str,
        default=None,
        help="Record session to JSONL file (replay with scripts/replay.py)",
    )
    parser.add_argument(
        "--examples",
        type=str,
        nargs="*",
        default=None,
        help="Paths to text files containing few-shot example streams",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        parser.error(f"Model path does not exist: {model_path}")

    examples: list[str] = []
    if args.examples:
        for p in args.examples:
            ep = Path(p)
            if not ep.exists():
                parser.error(f"Example file not found: {ep}")
            examples.append(ep.read_text())

    config = GenerationConfig(
        max_think_tokens=args.max_think,
        max_say_tokens=args.max_say,
        temperature=args.temperature,
        top_p=args.top_p,
        adaptive_idle=args.adaptive_idle,
    )

    harness = StreamHarness(
        model_path=args.model,
        seed=args.seed,
        config=config,
        load_in_4bit=args.load_4bit,
        examples=examples,
    )

    if args.record:
        harness.start_recording(args.record)
    try:
        asyncio.run(harness.chat_loop())
    finally:
        harness.stop_recording()


if __name__ == "__main__":
    main()
