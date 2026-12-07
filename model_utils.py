import torch

from dataLoad import device
from imageModel import ImageModel
from thermalModel import ThermalModel


def create_model(model_type, pretrained=True):
    if model_type == "rgb":
        return ImageModel(pretrained=pretrained).to(device)
    if model_type == "thermal":
        return ThermalModel().to(device)
    raise ValueError(f"Unsupported model type: {model_type}")


def evaluate_model(model, dataloader, loss_fn, threshold=0.5):
    model.eval()
    total_loss = 0.0
    total_examples = 0
    probabilities = []
    targets = []

    with torch.inference_mode():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            batch_size = labels.numel()

            total_loss += loss_fn(output, labels).item() * batch_size
            total_examples += batch_size
            probabilities.append(output.reshape(-1).cpu())
            targets.append(labels.reshape(-1).cpu().to(torch.int64))

    if total_examples == 0:
        raise ValueError("Cannot evaluate an empty data loader.")

    probabilities = torch.cat(probabilities)
    targets = torch.cat(targets)
    predictions = (probabilities >= threshold).to(torch.int64)

    true_positive = int(((predictions == 1) & (targets == 1)).sum().item())
    true_negative = int(((predictions == 0) & (targets == 0)).sum().item())
    false_positive = int(((predictions == 1) & (targets == 0)).sum().item())
    false_negative = int(((predictions == 0) & (targets == 1)).sum().item())

    accuracy = (true_positive + true_negative) / total_examples
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator if precision_denominator else 0.0
    )
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    f1_denominator = precision + recall
    f1_score = 2 * precision * recall / f1_denominator if f1_denominator else 0.0

    return {
        "loss": total_loss / total_examples,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "confusion_matrix": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
        "num_examples": total_examples,
        "probabilities": probabilities.tolist(),
        "targets": targets.tolist(),
    }
