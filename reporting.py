import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_training_artifacts(history, output_dir):
    if not history:
        raise ValueError("Training history is empty.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(
        epochs,
        [row["validation_loss"] for row in history],
        label="Validation",
    )
    axes[0].set_title("Loss by epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary cross-entropy loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for metric, label in (
        ("validation_accuracy", "Accuracy"),
        ("validation_precision", "Precision"),
        ("validation_recall", "Recall"),
        ("validation_f1", "F1"),
    ):
        axes[1].plot(epochs, [row[metric] for row in history], label=label)
    axes[1].set_title("Validation metrics by epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(figure)
    return history_path, output_dir / "training_curves.png"


def _roc_curve(targets, probabilities):
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    positives = int(np.sum(targets == 1))
    negatives = int(np.sum(targets == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("ROC/AUC requires both classes in the evaluated split.")

    thresholds = np.concatenate(([np.inf], np.unique(probabilities)[::-1]))
    false_positive_rates = []
    true_positive_rates = []
    for threshold in thresholds:
        predicted_positive = probabilities >= threshold
        true_positive = np.sum(predicted_positive & (targets == 1))
        false_positive = np.sum(predicted_positive & (targets == 0))
        true_positive_rates.append(true_positive / positives)
        false_positive_rates.append(false_positive / negatives)

    auc = sum(
        (false_positive_rates[index + 1] - false_positive_rates[index])
        * (true_positive_rates[index + 1] + true_positive_rates[index])
        / 2
        for index in range(len(false_positive_rates) - 1)
    )
    return false_positive_rates, true_positive_rates, auc


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def save_test_artifacts(metrics, model_type, threshold, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    false_positive_rates, true_positive_rates, roc_auc = _roc_curve(
        metrics["targets"], metrics["probabilities"]
    )
    true_negative, false_positive = metrics["confusion_matrix"][0]
    false_negative, true_positive = metrics["confusion_matrix"][1]
    class_metrics = [
        {
            "class": "No Fire (0)",
            "support": true_negative + false_positive,
            "precision": _ratio(true_negative, true_negative + false_negative),
            "recall": _ratio(true_negative, true_negative + false_positive),
            "f1_score": 0.0,
        },
        {
            "class": "Fire (1)",
            "support": false_negative + true_positive,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
        },
    ]
    for row in class_metrics:
        row["f1_score"] = _ratio(
            2 * row["precision"] * row["recall"],
            row["precision"] + row["recall"],
        )

    summary = {
        "model": model_type,
        "test_examples": metrics["num_examples"],
        "threshold": threshold,
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": roc_auc,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }

    metrics_path = output_dir / "test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    class_metrics_path = output_dir / "test_class_metrics.csv"
    with class_metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(class_metrics[0]))
        writer.writeheader()
        writer.writerows(class_metrics)

    markdown_path = output_dir / "test_results.md"
    markdown_path.write_text(
        "\n".join(
            (
                f"# {model_type.upper()} Test Results",
                "",
                f"- Test examples: {metrics['num_examples']}",
                "- Positive class: Fire (1)",
                f"- Decision threshold: {threshold:.2f}",
                "",
                "| Metric | Value |",
                "|:--|--:|",
                f"| Loss | {metrics['loss']:.4f} |",
                f"| Accuracy | {metrics['accuracy']:.2%} |",
                f"| Precision | {metrics['precision']:.2%} |",
                f"| Recall | {metrics['recall']:.2%} |",
                f"| F1-score | {metrics['f1_score']:.4f} |",
                f"| ROC AUC | {roc_auc:.4f} |",
                "",
                "| Class | Support | Precision | Recall | F1-score |",
                "|:--|--:|--:|--:|--:|",
                *[
                    f"| {row['class']} | {row['support']} | "
                    f"{row['precision']:.2%} | {row['recall']:.2%} | "
                    f"{row['f1_score']:.4f} |"
                    for row in class_metrics
                ],
                "",
                "| Actual / Predicted | No Fire (0) | Fire (1) |",
                "|:--|--:|--:|",
                f"| No Fire (0) | {true_negative} | {false_positive} |",
                f"| Fire (1) | {false_negative} | {true_positive} |",
                "",
            )
        ),
        encoding="utf-8",
    )

    figure, axis = plt.subplots(figsize=(6, 5))
    matrix = np.asarray(metrics["confusion_matrix"])
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["No Fire (0)", "Fire (1)"])
    axis.set_yticks([0, 1], labels=["No Fire (0)", "Fire (1)"])
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    axis.set_title(f"{model_type.upper()} Confusion Matrix")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
            )
    figure.colorbar(image, ax=axis, label="Number of images")
    figure.tight_layout()
    confusion_path = output_dir / "confusion_matrix.png"
    figure.savefig(confusion_path, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(
        false_positive_rates,
        true_positive_rates,
        label=f"ROC (AUC = {roc_auc:.3f})",
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(f"{model_type.upper()} ROC Curve")
    axis.legend(loc="lower right")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    roc_path = output_dir / "roc_curve.png"
    figure.savefig(roc_path, dpi=180)
    plt.close(figure)

    return {
        "metrics_csv": metrics_path,
        "class_metrics_csv": class_metrics_path,
        "markdown": markdown_path,
        "confusion_matrix": confusion_path,
        "roc_curve": roc_path,
        "roc_auc": roc_auc,
    }
