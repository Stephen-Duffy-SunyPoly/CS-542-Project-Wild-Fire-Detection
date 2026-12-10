# Script 1

from thermalModel import ThermalModel
from imageModel import ImageModel
import dataLoad
import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryConfusionMatrix,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
)

# MS Copilot was used to assist in creating this function
def load_images(model_type):
    root = Path("data")
    if (root / "CVSubset").is_dir():
        root /= "CVSubset"

    images = []
    labels = []
    for class_name, label in (("No Fire", 0), ("Fire", 1)):
        class_path = root / class_name
        if model_type == "rgb":
            directory = class_path / "RGB" / "Corrected FOV"
            files = sorted(directory.glob("*.JPG"), key=lambda path: path.stem)
            if not files:
                files = sorted(directory.glob("*.jpg"), key=lambda path: path.stem)
        else:
            directory = class_path / "Thermal" / "Celsius TIFF"
            files = sorted(directory.glob("*.tif"), key=lambda path: path.stem)
            if not files:
                files = sorted(directory.glob("*.tiff"), key=lambda path: path.stem)

        if not files:
            raise FileNotFoundError("No images found in " + str(directory))

        for path in files:
            if model_type == "rgb":
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Could not read image: " + str(path))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
                image /= 255.0
                image -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
                image /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
            else:
                image = np.asarray(tifffile.imread(path), dtype=np.float32)
                if image.ndim == 3 and image.shape[-1] == 1:
                    image = image[:, :, 0]
                if image.ndim != 2:
                    raise ValueError("Expected a grayscale thermal image: " + str(path))
            images.append(image)
            labels.append(label)

    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.float32)

# MS Copilot was used to assist in generating this function
def trainValTestSplit(data, labels):
    rng = np.random.default_rng(seed=67)
    split_indices = [[], [], []]

    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        train_end = int(len(indices) * 0.70)
        validation_end = train_end + int((len(indices) - train_end) / 3)
        split_indices[0].extend(indices[:train_end])
        split_indices[1].extend(indices[train_end:validation_end])
        split_indices[2].extend(indices[validation_end:])

    splits = []
    for indices in split_indices:
        indices = np.asarray(indices, dtype=np.int64)
        splits.extend((data[indices], labels[indices]))
    return tuple(splits)

# MS Copilot was used to assist in generating this function
def load_data(model_type):
    images, labels = load_images(model_type)
    train_data, train_labels, val_data, val_labels, test_data, test_labels = (
        trainValTestSplit(images, labels)
    )
    dataset_type = (
        dataLoad.GenericRGBDataset
        if model_type == "rgb"
        else dataLoad.GenericThermalDataset
    )
    batch_size = 16 if model_type == "rgb" else 4
    loaders = (
        DataLoader(
            dataset_type(train_data, train_labels),
            batch_size=batch_size,
            shuffle=True,
        ),
        DataLoader(
            dataset_type(val_data, val_labels),
            batch_size=batch_size,
            shuffle=False,
        ),
        DataLoader(
            dataset_type(test_data, test_labels),
            batch_size=batch_size,
            shuffle=False,
        ),
    )
    if model_type == "rgb":
        (
            dataLoad.rgb_train_data_loader,
            dataLoad.rgb_validation_data_loader,
            dataLoad.rgb_test_data_loader,
        ) = loaders
    else:
        (
            dataLoad.thermal_train_data_loader,
            dataLoad.thermal_validation_data_loader,
            dataLoad.thermal_test_data_loader,
        ) = loaders


def test_function(model, dataloader, loss_fn):
    model.eval()
    total_loss = 0.0
    total = 0
    predictions = []
    labels = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(dataLoad.device)
            y = y.to(dataLoad.device)
            y_pred = model(x)
            total_loss += loss_fn(y_pred, y).item() * y.size(0)
            total += y.size(0)
            predictions.append(y_pred)
            labels.append(y)

    if total == 0:
        raise ValueError("Cannot evaluate an empty data loader")

    scores = torch.cat(predictions)
    labels = torch.cat(labels).int()
    predicted = (scores >= 0.5).int()
    device = dataLoad.device
    accuracy = BinaryAccuracy().to(device)(predicted, labels)
    precision = BinaryPrecision().to(device)(predicted, labels)
    recall = BinaryRecall().to(device)(predicted, labels)
    f1_score = BinaryF1Score().to(device)(predicted, labels)
    confusion_matrix = BinaryConfusionMatrix().to(device)(predicted, labels)
    roc = BinaryAUROC().to(device)(scores, labels)

    return total_loss / total, accuracy, precision, recall, f1_score, confusion_matrix, roc


def model_training_function_single_pass(model, dataloader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    total = 0

    for x, y in dataloader:
        x = x.to(dataLoad.device)
        y = y.to(dataLoad.device)
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total += y.size(0)

    return total_loss / total


class ModelTrainer:
    def __init__(self, model, data_loader, name, lr=0.0001, epochs=35):
        self.model = model
        self.epochs = epochs
        self.learning_rate = lr
        self.loss_fn = nn.BCELoss()
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.learning_rate,
        )
        self.data_loader = data_loader
        self.name = name

    def train(self, validation_data_loader=None):
        for epoch in range(self.epochs):
            loss = model_training_function_single_pass(
                self.model, self.data_loader, self.loss_fn, self.optimizer
            )
            print("epoch ", epoch + 1, " loss: ", loss)
            if validation_data_loader is not None:
                val = test_function(self.model, validation_data_loader, self.loss_fn)
                print(
                    "validation accuracy: ",
                    val[1].item(),
                    "validation precision: ",
                    val[2].item(),
                    "validation recall: ",
                    val[3].item(),
                    "validation F1: ",
                    val[4].item(),
                )
            if epoch == 0:
                checkpoint = self.name + "_model_t_0.pth"
                torch.save(self.model.state_dict(), checkpoint)
                print("saved: " + checkpoint)


def load_thermal_model():
    return ThermalModel().to(dataLoad.device)


def load_Image_model():
    return ImageModel().to(dataLoad.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("rgb", "thermal"), default="rgb")
    model_type = parser.parse_args().model
    torch.manual_seed(67)

    load_data(model_type)
    if model_type == "thermal":
        model = load_thermal_model()
        train_loader = dataLoad.thermal_train_data_loader
        validation_loader = dataLoad.thermal_validation_data_loader
        test_loader = dataLoad.thermal_test_data_loader
        name = "thermal"
    else:
        model = load_Image_model()
        train_loader = dataLoad.rgb_train_data_loader
        validation_loader = dataLoad.rgb_validation_data_loader
        test_loader = dataLoad.rgb_test_data_loader
        name = "image"

    trainer = ModelTrainer(model, train_loader, name, 0.0001, 35)
    trainer.train(validation_data_loader=validation_loader)
    torch.save(model.state_dict(), name + "_model.pth")
    print("done, saved " + name + "_model.pth")

    for split_name, loader in (
        ("train", train_loader),
        ("validation", validation_loader),
        ("test", test_loader),
    ):
        loss, accuracy, precision, recall, f1, confusion, roc = test_function(
            model, loader, nn.BCELoss()
        )
        print(
            split_name,
            "loss:", loss,
            "accuracy:", accuracy.item(),
            "Fire precision:", precision.item(),
            "Fire recall:", recall.item(),
            "Fire F1:", f1.item(),
            "ROC AUC:", roc.item(),
        )
        print("confusion matrix [[TN, FP], [FN, TP]]:")
        print(confusion)
