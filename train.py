import argparse
import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight

from src.data_utils import CLASS_NAMES, load_fer2013, split_dataset
from src.model import build_model


def compute_balanced_weights(y_train: np.ndarray) -> dict[int, float]:
    """Compute inverse-frequency class weights to counter FER-2013 class imbalance."""
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def save_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save a labeled PrivateTest confusion matrix heatmap."""
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("FER-2013 PrivateTest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_training_curves(history_dict: dict, output_path: Path) -> None:
    """Save training vs validation accuracy and loss curves."""
    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history_dict.get("accuracy", []), marker="o", label="Train Accuracy")
    if "val_accuracy" in history_dict:
        axes[0].plot(epochs, history_dict["val_accuracy"], marker="s", label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_dict.get("loss", []), marker="o", label="Train Loss")
    if "val_loss" in history_dict:
        axes[1].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


def save_per_class_metrics(report_dict: dict, output_path: Path) -> None:
    """Save grouped bar chart of per-class precision, recall, and F1-score."""
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    precision_vals = [report_dict[name]["precision"] for name in CLASS_NAMES]
    recall_vals = [report_dict[name]["recall"] for name in CLASS_NAMES]
    f1_vals = [report_dict[name]["f1-score"] for name in CLASS_NAMES]

    plt.figure(figsize=(11, 5))
    plt.bar(x - width, precision_vals, width, label="Precision")
    plt.bar(x, recall_vals, width, label="Recall")
    plt.bar(x + width, f1_vals, width, label="F1-score")
    plt.xticks(x, [c.title() for c in CLASS_NAMES])
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("FER-2013 Per-Class Evaluation Metrics (PrivateTest)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def build_metrics_payload(
    y_test: np.ndarray,
    pred: np.ndarray,
    cm: np.ndarray,
    report_dict: dict,
    args: argparse.Namespace,
    train_samples: int,
    val_samples: int,
    epochs_completed: int,
) -> dict:
    """Assemble structured metrics and environment provenance for reproducibility."""
    gpus = [gpu.name for gpu in tf.config.list_physical_devices("GPU")]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(report_dict[name]["precision"]),
                "recall": float(report_dict[name]["recall"]),
                "f1_score": float(report_dict[name]["f1-score"]),
                "support": int(report_dict[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
        "train_samples": int(train_samples),
        "val_samples": int(val_samples),
        "test_samples": int(len(y_test)),
        "epochs_requested": int(args.epochs),
        "epochs_completed": int(epochs_completed),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "augment": bool(args.augment),
        "class_weight": bool(args.class_weight),
        "seed": int(args.seed),
        "class_names": CLASS_NAMES,
        "environment": {
            "python_version": platform.python_version(),
            "tensorflow_version": tf.__version__,
            "platform": platform.platform(),
            "gpus": gpus,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a CNN for FER-2013 expression classification."
    )
    parser.add_argument("--csv", default="data/fer2013.csv")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable training-time horizontal flip, rotation, and zoom augmentation.",
    )
    parser.add_argument(
        "--class-weight",
        action="store_true",
        help="Apply balanced class weights during training to counter class imbalance.",
    )
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    images, labels, split_names = load_fer2013(args.csv)
    data = split_dataset(images, labels, split_names)
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    x_test, y_test = data["test"]

    class_weight = compute_balanced_weights(y_train) if args.class_weight else None

    model = build_model(learning_rate=args.lr, use_augmentation=args.augment)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "fer2013_cnn.keras")

    probs = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    pred = probs.argmax(axis=1)

    report_text = classification_report(
        y_test, pred, target_names=CLASS_NAMES, zero_division=0
    )
    report_dict = classification_report(
        y_test, pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, pred, labels=list(range(len(CLASS_NAMES))))

    history_serializable = {
        key: [float(v) for v in values] for key, values in history.history.items()
    }
    metrics = build_metrics_payload(
        y_test=y_test,
        pred=pred,
        cm=cm,
        report_dict=report_dict,
        args=args,
        train_samples=len(y_train),
        val_samples=len(y_val),
        epochs_completed=len(history_serializable["loss"]),
    )

    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "training_history.json").write_text(
        json.dumps(history_serializable, indent=2), encoding="utf-8"
    )
    (output / "classification_report.txt").write_text(report_text, encoding="utf-8")

    save_confusion_matrix(cm, output / "confusion_matrix.png")
    save_training_curves(history_serializable, output / "training_curves.png")
    save_per_class_metrics(report_dict, output / "per_class_metrics.png")

    print(json.dumps(metrics, indent=2))
    print("\nClassification report:\n", report_text)


if __name__ == "__main__":
    main()
