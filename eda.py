import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_utils import (
    CLASS_NAMES,
    compute_dataset_summary,
    load_fer2013,
    split_dataset,
)


def save_class_distribution_plot(summary: dict, output_path: Path) -> None:
    """Save a grouped bar chart of FER-2013 class counts across official splits."""
    per_split = summary["per_split_class_counts"]
    splits = ["Training", "PublicTest", "PrivateTest"]
    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    plt.figure(figsize=(11, 5))
    for idx, split_name in enumerate(splits):
        counts = [per_split[split_name][cls] for cls in CLASS_NAMES]
        plt.bar(x + (idx - 1) * width, counts, width, label=split_name)

    plt.xticks(x, [c.title() for c in CLASS_NAMES])
    plt.ylabel("Image count")
    plt.title("FER-2013 Class Distribution Across Official Splits")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_sample_grid(
    x_train: np.ndarray,
    y_train: np.ndarray,
    output_path: Path,
    samples_per_class: int = 5,
    seed: int = 42,
) -> None:
    """Save a 7xN grid of sample 48x48 grayscale faces from the Training split."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(
        len(CLASS_NAMES),
        samples_per_class,
        figsize=(samples_per_class * 2.0, len(CLASS_NAMES) * 1.9),
        squeeze=False,
    )

    for row_idx, class_name in enumerate(CLASS_NAMES):
        indices = np.where(y_train == row_idx)[0]
        chosen = rng.choice(
            indices,
            size=min(samples_per_class, len(indices)),
            replace=False,
        ) if len(indices) > 0 else []

        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(chosen):
                ax.imshow(x_train[chosen[col_idx]].squeeze(), cmap="gray", vmin=0.0, vmax=1.0)
            if col_idx == 0:
                ax.set_title(f"{class_name.title()} (n={len(indices)})", loc="left", fontsize=9)

    fig.suptitle("FER-2013 Training Split Sample Faces (48x48 Grayscale)", fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect FER-2013 dataset statistics and generate EDA plots."
    )
    parser.add_argument("--csv", default="data/fer2013.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--samples-per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images, labels, splits = load_fer2013(args.csv)
    summary = compute_dataset_summary(labels, splits)
    parts = split_dataset(images, labels, splits)
    x_train, y_train = parts["train"]

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_class_distribution_plot(summary, output / "eda_class_distribution.png")
    save_sample_grid(
        x_train,
        y_train,
        output / "eda_sample_grid.png",
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
