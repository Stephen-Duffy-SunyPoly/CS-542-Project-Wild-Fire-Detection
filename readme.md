# CS 542 Project Wild Fire Detection
Using the data set: https://ieee-dataport.org/open-access/flame-3-radiometric-thermal-uav-imagery-wildfire-management

## Setup
python version: 3.12  
libraries: 
- torch
- torchvision
- matplotlib
- numpy
- tifffile
- imagecodecs
- opencv-contrib-python

Place the extracted data set into the data folder

## Training and evaluation

The scripts accept either the RGB or thermal modality. By default, data in
`data/CVSubset/` is detected automatically; the scripts also support `Fire/`
and `No Fire/` folders placed directly under `data/`.

Train the default RGB model and evaluate its saved checkpoint on the held-out
test split:

```powershell
python train_model.py --model rgb
python test_model.py --model rgb
```

For thermal imagery, use:

```powershell
python train_model.py --model thermal
python test_model.py --model thermal
```

The training script saves `image_model.pth` or `thermal_model.pth` in the
project folder. It also writes `training_history.csv` and
`training_curves.png` under `results/<model>/`. Testing writes overall and
per-class metrics CSV tables, a Markdown results table, a confusion-matrix
image, and a ROC curve image in the same results directory. For available options, run
`python train_model.py --help` or `python test_model.py --help`.


# Model Architecture
<img src="image%20model.png" alt="Thermal model architecture">
<img src="thermal%20model.png" alt="Thermal model architecture">