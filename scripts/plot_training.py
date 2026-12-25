"""Plot training curves from train_log.json.

Generates publication-quality figures:
  - Loss curves (train + eval) over steps
  - Learning rate schedule
  - Dataset composition pie chart
  - Token masking breakdown

Usage:
    uv run python scripts/plot_training.py [--log outputs/joyce-v1/train_log.json]
                                           [--out figures/]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from joyce.data.fetch import SOURCE_LIMITS

FIGURE_DIR = Path("figures")
DEFAULT_LOG = Path("outputs/joyce-v1/train_log.json")
DEFAULT_TOKENIZED = Path("data/tokenized")

# Pretty display names for the lowercase SOURCE_LIMITS keys.
SOURCE_LABELS = {
    "oasst2": "OASST2",
    "wildchat": "WildChat",
    "capybara": "Capybara",
    "toolace": "ToolACE",
}


def setup_style() -> None:
    """Set publication-quality plot defaults."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
    })


def plot_loss_curves(log: list[dict], out_dir: Path) -> None:
    """Plot train loss and eval loss over training steps."""
    train_steps = [e["step"] for e in log if "loss" in e]
    train_loss = [e["loss"] for e in log if "loss" in e]
    eval_steps = [e["step"] for e in log if "eval_loss" in e]
    eval_loss = [e["eval_loss"] for e in log if "eval_loss" in e]

    if not train_steps:
        print("No training loss entries found in log.")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(train_steps, train_loss, label="Train loss", linewidth=1.5, alpha=0.85)
    if eval_steps:
        ax.plot(eval_steps, eval_loss, label="Eval loss", linewidth=2,
                marker="o", markersize=6, zorder=5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curve")
    ax.legend()

    path = out_dir / "loss_curve.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def plot_lr_schedule(log: list[dict], out_dir: Path) -> None:
    """Plot learning rate schedule over steps."""
    steps = [e["step"] for e in log if "learning_rate" in e]
    lrs = [e["learning_rate"] for e in log if "learning_rate" in e]

    if not steps:
        print("No learning rate entries found in log.")
        return

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(steps, lrs, linewidth=1.5, color=sns.color_palette()[1])
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule (Cosine)")
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))

    path = out_dir / "lr_schedule.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def plot_dataset_composition(out_dir: Path) -> None:
    """Pie chart of dataset source distribution (from SOURCE_LIMITS)."""
    sources = {SOURCE_LABELS.get(k, k): v for k, v in SOURCE_LIMITS.items()}

    fig, ax = plt.subplots(figsize=(5, 5))
    colors = sns.color_palette("muted", len(sources))
    wedges, texts, autotexts = ax.pie(
        sources.values(),
        labels=sources.keys(),
        autopct="%1.0f%%",
        colors=colors,
        startangle=90,
        textprops={"fontsize": 11},
    )
    for t in autotexts:
        t.set_fontsize(10)
    ax.set_title("Training Data Sources")

    path = out_dir / "dataset_composition.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def compute_masked_pct(tokenized_path: Path) -> float | None:
    """Fraction of label tokens masked to -100, read from the tokenized dataset."""
    if not tokenized_path.exists():
        return None
    from datasets import load_from_disk

    ds = load_from_disk(str(tokenized_path))
    masked = 0
    total = 0
    for labels in ds["labels"]:
        total += len(labels)
        masked += sum(1 for lab in labels if lab == -100)
    if total == 0:
        return None
    return 100.0 * masked / total


def plot_masking_breakdown(out_dir: Path, masked_pct: float) -> None:
    """Bar chart of token masking vs trainable tokens."""
    trainable_pct = 100.0 - masked_pct

    fig, ax = plt.subplots(figsize=(6, 3.5))
    colors = sns.color_palette("muted", 2)
    bars = ax.bar(
        ["Trainable\n(thinking + speech)", "Masked\n(user + tool response + tools)"],
        [trainable_pct, masked_pct],
        color=colors,
        width=0.5,
    )
    for bar, pct in zip(bars, [trainable_pct, masked_pct], strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{pct:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("% of real tokens")
    ax.set_title("Label Masking Breakdown")
    ax.set_ylim(0, 100)

    path = out_dir / "masking_breakdown.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Joyce training curves")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG,
                        help="Path to train_log.json")
    parser.add_argument("--out", type=Path, default=FIGURE_DIR,
                        help="Output directory for figures")
    parser.add_argument("--tokenized", type=Path, default=DEFAULT_TOKENIZED,
                        help="Tokenized dataset dir, for the masking breakdown")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    setup_style()

    # Dataset composition is static (from SOURCE_LIMITS)
    plot_dataset_composition(args.out)

    # Masking breakdown is computed from the real tokenized dataset
    masked_pct = compute_masked_pct(args.tokenized)
    if masked_pct is not None:
        plot_masking_breakdown(args.out, masked_pct)
    else:
        print(f"Tokenized dataset {args.tokenized} not found, "
              "skipping masking breakdown.")

    # Generate loss/LR plots if log exists
    if args.log.exists():
        with open(args.log) as f:
            log = json.load(f)
        plot_loss_curves(log, args.out)
        plot_lr_schedule(log, args.out)
    else:
        print(f"Log file {args.log} not found, skipping loss/LR plots.")
        print("Run training first, then re-run this script.")


if __name__ == "__main__":
    main()
