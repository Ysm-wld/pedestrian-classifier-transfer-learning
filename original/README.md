# The course version (2024)

`course_notebook.ipynb` is the notebook submitted for the Deep Learning course, kept with its
original outputs. Only local file paths were replaced with `data\...`; nothing else was changed.

It reported three test accuracies:

| Model in the notebook | Reported test accuracy |
|---|---|
| Small CNN trained from scratch | 68.74 % |
| Random forest on features of an *untrained* CNN | 69.08 % |
| VGG16 transfer learning | 91.76 % |

The rebuild in this repository re-runs the comparison properly. The issues it fixes are listed in
the main README under "What changed from the course version". The most important one: the
notebook passed the **test** set to Keras as `validation_data`, and `EarlyStopping` kept the
weights from the epoch with the lowest test loss, so the test set chose the model it was then
scored on. The "Validation Accuracy" and "Test Accuracy" lines it prints are therefore the same
number, and the official validation split was never used.

## Attribution

The data loading (XML parsing, cropping, resizing, label encoding) and the untrained-CNN +
random-forest pipeline in this notebook were adapted from the Kaggle notebook
[midoyossif/pedesterian-detection](https://www.kaggle.com/code/midoyossif/pedesterian-detection),
released under the Apache License 2.0.
