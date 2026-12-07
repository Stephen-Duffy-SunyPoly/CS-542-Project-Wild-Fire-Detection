# 3. Data

## 3.1 Dataset and labels

This project uses the computer-vision subset of FLAME 3, a UAV-collected dataset of visible-spectrum and radiometric thermal imagery for wildfire research [2], [3]. The local subset contains images from a prescribed burn and is organized into **Fire** and **No Fire** classes. Each example includes paired image forms: raw RGB, corrected-field-of-view RGB, raw thermal, and radiometric thermal TIFF. The project’s loader uses the corrected-field-of-view RGB images for the RGB model and the Celsius TIFF images for the thermal model; it does not combine the two modalities into one input.

The checked-in subset contains 622 Fire examples and 116 No Fire examples, for 738 paired examples in total. Thus, about 84% of the examples are labeled Fire and 16% No Fire. The loader assigns Fire the label 1 and No Fire the label 0. This imbalance is important when interpreting model performance: a high accuracy alone may not indicate reliable recognition of the less frequent No Fire class, so class-specific metrics and the confusion matrix should also be considered.

## 3.2 Loading and preprocessing

For RGB input, the loader reads corrected-FOV JPEG images with OpenCV, converts the channel order from BGR to RGB, scales pixel values to the range 0–1, and applies the ImageNet channel means and standard deviations used with pretrained ResNet weights. Images are converted to the channel-first format expected by PyTorch.

For thermal input, the loader reads the Celsius TIFF images with `tifffile` and adds a single channel dimension when converting each image into a tensor. The loader does not apply additional scaling or normalization to the thermal values. In both modalities, the class label is stored as a floating-point value for binary classification.

## 3.3 Data split

The code assigns examples to training, validation, and test sets using a seeded, class-stratified random split with approximate proportions of 70%, 10%, and 20%, respectively (seed 67). The split is at the image level, not grouped by flight, location, or burn, so related images from the same prescribed burn may appear in more than one split. Test performance should therefore be interpreted as performance on held-out images from this subset, not evidence of generalization to different fires, locations, or UAV conditions.

For the checked-in subset, the stratified split yields 516 training examples (435 Fire, 81 No Fire), 73 validation examples (62 Fire, 11 No Fire), and 149 test examples (125 Fire, 24 No Fire). The same seed and sorted class-specific file lists are used for each modality, so RGB and thermal evaluation uses the same paired examples.

The loader supports either the checked-in `data/CVSubset/Fire` and `data/CVSubset/No Fire` layout or class folders placed directly under `data/`.