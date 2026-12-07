# 5. Results

## 5.1 Test-set performance

Both models were evaluated at a 0.50 decision threshold on the same 149-image test split: 125 Fire images and 24 No Fire images. Table 1 summarizes their overall results.

| Model | Test loss | Accuracy | Precision (Fire) | Recall (Fire) | F1-score (Fire) | ROC AUC |
|:--|--:|--:|--:|--:|--:|--:|
| RGB | 0.0698 | 97.32% | 100.00% | 96.80% | 0.9837 | 1.000 |
| Thermal | 0.1090 | 99.33% | 100.00% | 99.20% | 0.9960 | 0.999 |

The confusion matrices show that neither model falsely classified a No Fire example as Fire. The RGB model correctly classified all 24 No Fire images and 121 of 125 Fire images, missing four Fire examples. The thermal model correctly classified all 24 No Fire images and 124 of 125 Fire images, missing one Fire example. Accordingly, Fire recall was 96.80% for RGB and 99.20% for thermal. No Fire precision was 85.71% for RGB and 96.00% for thermal, while No Fire recall was 100% for both. The lower No Fire precision reflects Fire images incorrectly predicted as No Fire.

Thermal accuracy was 2.01 percentage points higher on this test split, corresponding to three fewer classification errors. This is a descriptive result from a small test set, not evidence that thermal imagery will generally outperform RGB. Both models made zero false-positive Fire predictions among only 24 No Fire examples. The ROC AUC values indicate that both models ranked the classes very well; the RGB model’s AUC was 1.000 even though four Fire scores fell below the fixed 0.50 classification threshold. Test loss was lower for RGB (0.0698) than thermal (0.1090), so the threshold-based metrics and probability-sensitive loss do not give exactly the same comparison.

## 5.2 Training behavior

The saved training histories contain 35 epochs for each model. For RGB, validation loss decreased from 0.6172 in the first epoch to 0.0466 in the final epoch, with a minimum of 0.0433 at epoch 31. Validation accuracy and F1-score reached 100% at epoch 25, then fluctuated slightly; at epoch 35 they were 98.63% and 0.9919, respectively. During the first 19 epochs, validation accuracy remained at 84.93%, equal to the Fire-class share of the validation split. The matching precision and 100% recall indicate the model initially predicted every validation image as Fire before learning to classify No Fire images.

The thermal training loss fell from 0.1427 to approximately zero by epoch 35, while validation loss rose from its minimum of 0.1132 at epoch 1 to 1.2895 at epoch 35. Validation F1 peaked at approximately 0.975 around epochs 2–3 and ended at 0.9667. This growing gap between training and validation loss is a strong sign of overfitting. Although the final thermal checkpoint scored highly on the test split, it is the last-epoch checkpoint rather than the best-validation-loss checkpoint, so its test score should be interpreted alongside this validation trend.

## 5.3 Figures and interpretation

The RGB training curves show steadily improving loss and validation performance:

![RGB training and validation curves](../results/rgb/training_curves.png)

The thermal training curves show near-zero training loss alongside increasing validation loss:

![Thermal training and validation curves](../results/thermal/training_curves.png)

The per-class tables and confusion matrices are useful for seeing the small number and type of errors:

| Model | True negatives | False positives | False negatives | True positives |
|:--|--:|--:|--:|--:|
| RGB | 24 | 0 | 4 | 121 |
| Thermal | 24 | 0 | 1 | 124 |

![RGB confusion matrix](../results/rgb/confusion_matrix.png)

![Thermal confusion matrix](../results/thermal/confusion_matrix.png)

ROC plots are available for [RGB](../results/rgb/roc_curve.png) and
[thermal](../results/thermal/roc_curve.png).

These results apply to the held-out images from this FLAME 3 subset. Because the split is image-level and the subset comes from a prescribed burn, related images may occur in multiple splits. The scores should not be treated as evidence of performance on new fires, locations, cameras, or operating conditions. A stronger follow-up would select checkpoints and any decision threshold using validation data, evaluate once on the test set, and test generalization on a separate burn or dataset.