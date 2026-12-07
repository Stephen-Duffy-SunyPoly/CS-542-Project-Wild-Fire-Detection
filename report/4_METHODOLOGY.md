# 4. Methodology

## 4.1 Experimental approach

The project treats wildfire recognition as supervised, binary image classification. Separate models are defined for RGB and thermal imagery, with the same Fire (1) and No Fire (0) labels. The default experiment trains the RGB model; thermal training can be selected with the `--model thermal` command-line option. The two models are not fused. The data split and image preprocessing are described in Section 3.

## 4.2 Model architectures

The RGB classifier uses pretrained ResNet-50 weights as a fixed feature extractor. ResNet introduced shortcut connections that support the training of deep image-recognition networks [4]. In this project, the model uses the initial ResNet layers through its first residual stage, with their parameters frozen. A new trainable convolutional stack further processes the features, followed by fully connected layers with ReLU activations and dropout. A final sigmoid unit produces a score for the binary classification.

The thermal classifier is a custom CNN designed for one-channel input. It applies six convolutional layers with ReLU activations, interspersed with three average-pooling layers, then flattens the result and passes it through two hidden fully connected layers and a final sigmoid output. This provides a separate model path for temperature imagery rather than reusing the RGB network’s three-channel input pipeline.

**Figure 1. RGB model architecture.** The pretrained ResNet-50 stem and first residual stage are frozen; subsequent convolutional and fully connected layers are trained for fire classification.

![RGB model architecture: frozen ResNet-50 feature extractor followed by trainable convolutional and fully connected layers](figures/rgb_model_architecture.svg)

**Figure 2. Thermal model architecture.** The one-channel input is processed by a trainable CNN with average pooling and a fully connected classification head.

![Thermal model architecture: convolutional blocks with average pooling followed by a fully connected classification head](figures/thermal_model_architecture.svg)

## 4.3 Training procedure

Both models use binary cross-entropy loss and the Adam optimizer. The optimizer is configured to update only parameters marked as trainable, so the frozen pretrained ResNet layers are not changed during RGB training. Each training batch follows the usual gradient-based update: clear previous gradients, compute predictions and loss, backpropagate the loss, and update the trainable parameters.

The default RGB configuration uses a learning rate of 0.0001, batch size 16, and five epochs. If thermal training is selected, the script uses a learning rate of 0.0001, batch size 4, and 100 epochs to limit memory use for the larger single-channel network. The training histories analyzed in Section 5 contain 35 epochs for each model, so the run length was overridden from the script defaults. The saved history records the epoch-level losses and validation metrics, but not command-line overrides to batch size or learning rate.

## 4.4 Evaluation

During training, the script evaluates the validation split after each epoch and saves the epoch history as a CSV table and loss/metric plots. After training, the final model state is saved; the script does not retain or automatically select the best validation checkpoint. The separate `test_model.py` script loads that saved final checkpoint and evaluates it on the held-out test split without using test results to update model weights. Predictions are converted to binary labels using a 0.5 threshold. It reports accuracy, precision, recall, F1-score, binary cross-entropy loss, and a confusion matrix. It also saves overall and per-class metric tables, a confusion-matrix figure, and an ROC curve with AUC. Together, these measures show overall correctness and the balance between missed fire examples and false alarms; Section 5 reports test-set results separately from validation performance.

The evaluation function aggregates predictions and labels across the full split, and computes loss weighted by the number of examples in each batch. Validation and test loaders do not shuffle examples.