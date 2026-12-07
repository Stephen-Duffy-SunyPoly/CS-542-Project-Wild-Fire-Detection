import argparse
from pathlib import Path

import torch
from torch import nn

import dataLoad
from model_utils import create_model, evaluate_model
from reporting import save_test_artifacts


ROOT = Path(__file__).resolve().parent
DEFAULT_BATCH_SIZES = {"rgb": 16, "thermal": 4}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved wildfire image classifier on the test split."
    )
    parser.add_argument(
        "--model",
        choices=("rgb", "thermal"),
        default="rgb",
        help="Input modality to evaluate (default: rgb).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint path (defaults to <model>_model.pth in the project folder).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Evaluation batch size (defaults based on the selected modality).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for predicting Fire (default: 0.5).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Directory for test tables and figures (defaults to results/<model>).",
    )
    args = parser.parse_args()

    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between zero and one.")
    return args


def main():
    args = parse_args()
    batch_size = args.batch_size or DEFAULT_BATCH_SIZES[args.model]
    results_dir = args.results_dir or ROOT / "results" / args.model
    checkpoint_path = args.checkpoint or ROOT / f"{args.model}_model.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            f"Train a model first with `python train_model.py --model {args.model}`."
        )

    if args.model == "rgb":
        _, _, test_loader = dataLoad.createRGBDataLoaders(
            batch_size=batch_size
        )
    else:
        _, _, test_loader = dataLoad.createThermalDataLoaders(
            batch_size=batch_size
        )

    model = create_model(args.model, pretrained=False)
    state_dict = torch.load(
        checkpoint_path,
        map_location=dataLoad.device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)

    metrics = evaluate_model(
        model,
        test_loader,
        nn.BCELoss(),
        threshold=args.threshold,
    )
    artifacts = save_test_artifacts(metrics, args.model, args.threshold, results_dir)
    print(f"Model: {args.model}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Test examples: {metrics['num_examples']}")
    print("Positive class: Fire (1)")
    print(f"Threshold: {args.threshold:.2f}")
    print(f"Test loss: {metrics['loss']:.4f}")
    for metric in ("accuracy", "precision", "recall", "f1_score"):
        value = metrics[metric]
        print(f"Test {metric.replace('_', ' ')}: {value:.4f} ({value:.2%})")
    print(f"Test ROC AUC: {artifacts['roc_auc']:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    for row in metrics["confusion_matrix"]:
        print(row)
    print(f"Saved metrics table to {artifacts['metrics_csv']}")
    print(f"Saved class metrics table to {artifacts['class_metrics_csv']}")
    print(f"Saved Markdown results table to {artifacts['markdown']}")
    print(f"Saved confusion matrix to {artifacts['confusion_matrix']}")
    print(f"Saved ROC curve to {artifacts['roc_curve']}")


if __name__ == "__main__":
    main()
