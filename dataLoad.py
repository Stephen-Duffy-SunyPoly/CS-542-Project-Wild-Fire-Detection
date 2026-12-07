from pathlib import Path

import cv2
import numpy as np
import torch
import tifffile
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SEED = 67

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = torch.device("xpu")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def _dataset_root():
    candidates = (DATA_DIR, DATA_DIR / "CVSubset")
    for candidate in candidates:
        if (candidate / "Fire").is_dir() and (candidate / "No Fire").is_dir():
            return candidate

    expected = " or ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not find Fire and No Fire folders under {expected}."
    )


def _image_files(class_name, modality, variant):
    folder = _dataset_root() / class_name / modality / variant
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {folder}")

    files = sorted(path for path in folder.iterdir() if path.is_file())
    if not files:
        raise FileNotFoundError(f"No image files found in {folder}")
    return files


def _load_rgb_files(files):
    images = []
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read RGB image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(image)
    return np.stack(images)


def _load_thermal_files(files):
    images = []
    for path in files:
        image = np.asarray(tifffile.imread(path), dtype=np.float32)
        if image.ndim != 2:
            raise ValueError(
                f"Expected a single-channel thermal TIFF, got shape {image.shape} "
                f"for {path}"
            )
        images.append(image)
    return np.stack(images)


def _load_images(modality):
    if modality == "rgb":
        variant = "Corrected FOV"
        load_images = _load_rgb_files
        folder_modality = "RGB"
    elif modality == "thermal":
        variant = "Celsius TIFF"
        load_images = _load_thermal_files
        folder_modality = "Thermal"
    else:
        raise ValueError(f"Unsupported image modality: {modality}")

    fire_files = _image_files("Fire", folder_modality, variant)
    no_fire_files = _image_files("No Fire", folder_modality, variant)

    fire_images = load_images(fire_files)
    no_fire_images = load_images(no_fire_files)
    if fire_images.shape[1:] != no_fire_images.shape[1:]:
        raise ValueError(
            f"{modality} Fire and No Fire images have different shapes: "
            f"{fire_images.shape[1:]} and {no_fire_images.shape[1:]}"
        )

    images = np.concatenate((fire_images, no_fire_images), axis=0)
    labels = np.concatenate(
        (
            np.ones(len(fire_images), dtype=np.float32),
            np.zeros(len(no_fire_images), dtype=np.float32),
        )
    )
    return images, labels


def loadRGBImages():
    return _load_images("rgb")


def loadThermalImages():
    return _load_images("thermal")


def trainValTestSplit(data, labels):
    if len(data) != len(labels):
        raise ValueError("The number of images must match the number of labels.")
    if len(data) == 0:
        raise ValueError("Cannot split an empty dataset.")

    rng = np.random.default_rng(seed=SEED)
    split_indices = [[], [], []]
    for class_label in (0.0, 1.0):
        class_indices = np.flatnonzero(labels == class_label)
        if class_indices.size == 0:
            raise ValueError(f"Dataset contains no examples for label {class_label}.")

        rng.shuffle(class_indices)
        train_end = int(class_indices.size * 0.7)
        validation_end = train_end + int(class_indices.size * 0.1)
        split_indices[0].extend(class_indices[:train_end])
        split_indices[1].extend(class_indices[train_end:validation_end])
        split_indices[2].extend(class_indices[validation_end:])

    indices = [np.asarray(index_list, dtype=np.int64) for index_list in split_indices]
    return (
        data[indices[0]],
        labels[indices[0]],
        data[indices[1]],
        labels[indices[1]],
        data[indices[2]],
        labels[indices[2]],
    )


class GenericThermalDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index]).unsqueeze(0)
        label = torch.tensor([self.labels[index]], dtype=torch.float32)
        return image, label


class GenericRGBDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index]).permute(2, 0, 1)
        image = image.to(torch.float32).div_(255.0)
        image = (image - self.mean) / self.std
        label = torch.tensor([self.labels[index]], dtype=torch.float32)
        return image, label


def _create_data_loaders(modality, batch_size):
    images, labels = _load_images(modality)
    train_data, train_labels, val_data, val_labels, test_data, test_labels = (
        trainValTestSplit(images, labels)
    )

    dataset_type = GenericRGBDataset if modality == "rgb" else GenericThermalDataset
    train_dataset = dataset_type(train_data, train_labels)
    val_dataset = dataset_type(val_data, val_labels)
    test_dataset = dataset_type(test_data, test_labels)

    generator = torch.Generator().manual_seed(SEED)
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
        DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
    )


def createRGBDataLoaders(batch_size=16):
    return _create_data_loaders("rgb", batch_size)


def createThermalDataLoaders(batch_size=4):
    return _create_data_loaders("thermal", batch_size)


thermal_train_data_loader = None
thermal_validation_data_loader = None
thermal_test_data_loader = None
rgb_train_data_loader = None
rgb_validation_data_loader = None
rgb_test_data_loader = None


def loadThermalData(batch_size=4):
    global thermal_train_data_loader, thermal_validation_data_loader
    global thermal_test_data_loader
    (
        thermal_train_data_loader,
        thermal_validation_data_loader,
        thermal_test_data_loader,
    ) = createThermalDataLoaders(batch_size)


def loadRGBData(batch_size=16):
    global rgb_train_data_loader, rgb_validation_data_loader, rgb_test_data_loader
    rgb_train_data_loader, rgb_validation_data_loader, rgb_test_data_loader = (
        createRGBDataLoaders(batch_size)
    )
