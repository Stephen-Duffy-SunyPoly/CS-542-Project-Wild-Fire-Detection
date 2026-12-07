import argparse
from pathlib import Path

import torch
from torch import nn

import dataLoad
from model_utils import create_model, evaluate_model
from reporting import save_training_artifacts


ROOT = Path(__file__).resolve().parent
DEFAULT_EPOCHS = {"rgb": 5, "thermal": 100}
DEFAULT_BATCH_SIZES = {"rgb": 16, "thermal": 4}


def train_one_epoch(model, dataloader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    total_examples = 0

    for images, labels in dataloader:
        images = images.to(dataLoad.device)
        labels = labels.to(dataLoad.device)

        optimizer.zero_grad()
        predictions = model(images)
        loss = loss_fn(predictions, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.numel()
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    if total_examples == 0:
        raise ValueError("Cannot train with an empty data loader.")
    return total_loss / total_examples


def parse_args():
    parser = argparse.ArgumentParser(description="Train a wildfire image classifier.")
    parser.add_argument(
        "--model",
        choices=("rgb", "thermal"),
        default="rgb",
        help="Input modality to train (default: rgb).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Number of training epochs (defaults to the model's configured value).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size (defaults to the model's configured value).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001,
        help="Adam learning rate (default: 0.0001).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Checkpoint path (defaults to <model>_model.pth in the project folder).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Directory for training history and figures (defaults to results/<model>).",
    )
    args = parser.parse_args()

    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be greater than zero.")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be greater than zero.")
    return args


def main():
    args = parse_args()
    epochs = args.epochs or DEFAULT_EPOCHS[args.model]
    batch_size = args.batch_size or DEFAULT_BATCH_SIZES[args.model]
    output_path = args.output or ROOT / f"{args.model}_model.pth"
    results_dir = args.results_dir or ROOT / "results" / args.model

    torch.manual_seed(dataLoad.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(dataLoad.SEED)

    if args.model == "rgb":
        train_loader, validation_loader, _ = dataLoad.createRGBDataLoaders(
            batch_size=batch_size
        )
    else:
        train_loader, validation_loader, _ = dataLoad.createThermalDataLoaders(
            batch_size=batch_size
        )

    model = create_model(args.model, pretrained=True)
    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )

    print(f"Training {args.model} model on {dataLoad.device}.")
    print(f"Train examples: {len(train_loader.dataset)}")
    print(f"Validation examples: {len(validation_loader.dataset)}")

    history = []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        validation = evaluate_model(model, validation_loader, loss_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_precision": validation["precision"],
                "validation_recall": validation["recall"],
                "validation_f1": validation["f1_score"],
            }
        )
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"validation loss: {validation['loss']:.4f} | "
            f"validation accuracy: {validation['accuracy']:.4f} | "
            f"validation precision: {validation['precision']:.4f} | "
            f"validation recall: {validation['recall']:.4f} | "
            f"validation F1: {validation['f1_score']:.4f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved checkpoint to {output_path}")
    history_path, figure_path = save_training_artifacts(history, results_dir)
    print(f"Saved training history to {history_path}")
    print(f"Saved training figure to {figure_path}")


if __name__ == "__main__":
    main()
