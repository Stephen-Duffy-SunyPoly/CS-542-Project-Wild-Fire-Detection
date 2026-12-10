# CS 542 Wildfire Image Classification

**Authors**: Josh Baldwin, Stephen Duffy, Jared Winkens

This project trains convolutional neural networks to classify UAV images as
**Fire** or **No Fire** using RGB or radiometric thermal images from the
[FLAME 3 dataset](https://ieee-dataport.org/open-access/flame-3-radiometric-thermal-uav-imagery-wildfire-management).

## Requirements and setup

- Python 3.12
- PyTorch and TorchVision, installed for your operating system and hardware
- NumPy, OpenCV, tifffile, imagecodecs, and torchmetrics

Create and activate a virtual environment from the project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a compatible PyTorch and TorchVision build using the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/).
Then install the remaining project dependencies:

```bash
python -m pip install numpy opencv-contrib-python tifffile imagecodecs torchmetrics
```

## Dataset setup

Download and extract the [FLAME 3](https://ieee-dataport.org/open-access/flame-3-radiometric-thermal-uav-imagery-wildfire-management) computer-vision subset.
Organize the data in the following structure:

```text
data/
├── Fire/
│   ├── RGB/
│   │   └── Corrected FOV/
│   └── Thermal/
│       └── Celsius TIFF/
└── No Fire/
    ├── RGB/
    │   └── Corrected FOV/
    └── Thermal/
        └── Celsius TIFF/
```

## Run Script 1

From the project directory, run:

```bash
python train_model_script_1.py --model rgb
```

For thermal model, run:

```bash
python train_model_script_1.py --model thermal
```

## Run Script 2

For RGB model, run:

```bash
python train_model_script_2.py
```

*Script 2 selects the model through a setting inside the script. To train the thermal
model instead, change `to_train = "image"` to `to_train = "thermal"` in
`train_model_script_2.py` before running it.*


## Model architecture diagrams

![RGB model architecture](image%20model.png)

![Thermal model architecture](thermal%20model.png)
