# Pedestrian Classifier: Transfer Learning vs. Training from Scratch

**A computer-vision study that teaches a model to tell real people from things that only look
like people (statues, mannequins, scarecrows, robots), and measures which modelling approach
does it best.** Five approaches are compared under one controlled protocol, from classical
hand-crafted features to fine-tuned deep networks. All five share the same data, splits,
augmentation and training budget, and each trained network is run with three seeds.

[![CI](https://github.com/Ysm-wld/pedestrian-classifier-transfer-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Ysm-wld/pedestrian-classifier-transfer-learning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.20%20%2F%203-orange)
![License](https://img.shields.io/badge/license-MIT-green)

## At a glance

| | |
|---|---|
| **Best model** | VGG16 fine-tuned: **92.0 % ± 0.4** test accuracy over 3 seeds |
| **Best speed/accuracy trade-off** | MobileNetV2 fine-tuned: **89.9 % ± 1.8**, 5× faster and 6.6× smaller; not significantly worse than VGG16 (McNemar p = 0.66) |
| **What transfer learning is worth** | +19 points over a CNN trained from scratch (73.0 %) and +21 over HOG features (71.4 %) |
| **What is still hard** | About 1 look-alike in 9 is still called a person (11.3 % false-pedestrian rate) |
| **Course result, re-checked** | The original 91.76 % holds up under a clean protocol (see [below](#the-course-version-and-what-changed)) |
| **My role** | Solo project: the original course model, and this rebuild into a reproducible study |

### Skills demonstrated

- **Deep learning and computer vision:** CNNs, transfer learning and fine-tuning (VGG16,
  MobileNetV2), data augmentation, classical HOG features with SVMs. TensorFlow/Keras 3 and
  scikit-learn.
- **Experimental design:** fixed train/validation/test splits with no test-set tuning, matched
  training budgets, multiple seeds, and a controlled re-run that checks whether the original
  protocol inflated its score.
- **Statistics:** bootstrap confidence intervals, paired McNemar significance tests, and error
  rates chosen for the real-world cost (false pedestrians and missed people).
- **Deployment awareness:** CPU latency and parameter counts measured next to accuracy, to
  compare server-sized and edge-sized models.
- **ML engineering:** an installable Python package with a CLI and resumable experiment runs,
  plus unit tests, linting and GitHub Actions CI. Results are regenerated from saved predictions.

---

## Overview

### The problem

Pedestrian detectors in cars, robots and CCTV are trained to fire on anything shaped like a
person. That makes them fire on things that only *look* like people: shop mannequins, statues,
scarecrows, humanoid robots, cardboard cut-outs. Each one is a **false positive**. A car that
brakes for a statue, or a security system that alerts on a mannequin, quickly loses its users'
trust.

The [PnPLO dataset](https://www.kaggle.com/datasets/karthika95/pedestrian-detection)
(Karthika & Saravanan, 2020) was built for exactly this problem. It has street, shop and museum
photos with a box around every *person* and every *person-like object*. In this project, each box
is cut out of its photo as one image ("crop"), and the task is to label each crop **person** or
**look-alike**.

### The question

How much does each family of methods help on this task?

- **Hand-crafted features** describe shape with a fixed formula, and a simple classifier learns
  from those numbers.
- A **CNN trained from scratch** learns its own features, but only from these ~2,000 crops.
- **Transfer learning** starts from a network already trained on 1.2 million ImageNet photos. It
  can be used two ways: frozen, as a ready-made feature extractor, or **fine-tuned**, by
  re-training its top layers on this task.

Accuracy is not the whole answer either. For a detector the costly mistake is calling a
look-alike a person, so the study reports that rate separately. It also reports speed and model
size, which decide what can run on a robot or a car.

### The approach

The five models, from simplest to most powerful:

| Model | Idea in one line | What is learned here |
|---|---|---|
| **HOG + linear SVM** | The classic pedestrian detector (Dalal & Triggs, 2005): histograms of edge directions describe shape, and a linear SVM separates the two classes | 8 k weights |
| **Small CNN** | The course project's network: two convolution blocks and two dense layers, trained from scratch | all 9.4 M weights |
| **VGG16 features + logistic regression** | Run each crop through ImageNet-trained VGG16 with every weight frozen, then fit logistic regression on its 512-number summary | 513 weights |
| **MobileNetV2 fine-tuned** | A small network designed for phones; its last two blocks and a new output layer are retrained | 1.2 M of 2.3 M |
| **VGG16 fine-tuned** | The course project's transfer model: VGG16 with its last convolution block and a regularised dense head retrained | 7.2 M of 14.8 M |

The protocol is the same for every model:

1. **Official splits.** Train 2,066 crops (944 photos), validation 333 (160), test 595 (235).
   Crops from one photo never appear in two splits.
2. **Validation-only decisions.** Early stopping and the SVM and logistic-regression `C` are
   chosen on the validation split. The test split is scored once per run.
3. **Identical augmentation** for every trained network: flips, small rotations, zoom, shifts,
   brightness and contrast. The networks contain it as layers, so it runs only during training.
4. **Same budget.** Batch 32, Adam, at most 20 epochs, early stopping with patience 5. Each
   trained network uses seeds 0, 1 and 2.
5. **Statistics, not single numbers.** Results are reported as mean ± standard deviation over
   seeds, with 95 % bootstrap confidence intervals and paired McNemar tests. McNemar compares two
   models on the crops where exactly one of them is right.

### What it found

- **Transfer learning is the single biggest factor.** The same VGG16 that scores 88.7 % with
  every weight frozen reaches 92.0 % once its top block is fine-tuned (p = 0.002). Either one is
  far ahead of anything that learns only from this data. The small CNN reaches 73.0 % and HOG
  reaches 71.4 %. With ~2,000 training crops, borrowed ImageNet knowledge matters more than any
  architecture choice.
- **A small network does nearly as well.** MobileNetV2 is statistically tied with VGG16: on the
  46 test crops where they disagree, each is right about half the time. It needs 14 ms per crop
  on a laptop CPU against 74 ms, and has 2.3 M parameters against 14.8 M. It is also less stable:
  across seeds it ranges from 88.4 % to 91.9 %, VGG16 only from 91.6 % to 92.3 %.
- **Look-alikes remain the weak spot.** Every model misses fewer real people than it accepts
  look-alikes. VGG16 calls 11.3 % of look-alikes "person" but misses only 5.2 % of people.
  Looking through its mistakes, most are mannequins wearing real clothes, life-size statues, and
  crops too small or blurred to judge. Many of these would be hard even for a person.

---

## Results

All numbers are on the 595-crop test set and come from [`results/`](results/), which
`pnplo analyze` writes.

| Model | Test accuracy (mean ± sd) | Range over seeds | Look-alikes called "person" | People missed | CPU latency / crop | Parameters (trained) | Training time |
|---|---|---|---|---|---|---|---|
| HOG + linear SVM | 71.4 % | (deterministic) | 32.0 % | 25.6 % | 4 ms | 8.1 k | 0.4 min |
| Small CNN (from scratch) | 73.0 % ± 0.8 | 72.3–73.8 % | 29.1 % | 25.1 % | 5 ms | 9.4 M (9.4 M) | 3 min |
| VGG16 features + logistic regression | 88.7 % | (deterministic) | 15.5 % | 7.6 % | 72 ms | 14.7 M (513) | 2 min |
| MobileNetV2 fine-tuned | 89.9 % ± 1.8 | 88.4–91.9 % | 15.6 % | 5.3 % | 14 ms | 2.3 M (1.2 M) | 4 min |
| **VGG16 fine-tuned** | **92.0 % ± 0.4** | 91.6–92.3 % | **11.3 %** | **5.2 %** | 74 ms | 14.8 M (7.2 M) | 29 min |

<sub>Error rates are means over seeds. Latency is the median single-crop time on an Intel Core i7-1255U
laptop CPU (no GPU), TensorFlow 2.20. "Look-alikes called person" = false positives ÷ all
look-alikes. "People missed" = false negatives ÷ all people.</sub>

![Test accuracy and false-pedestrian rate per model](results/accuracy.png)

<sub>Here the three seeds of each network are combined by averaging their probabilities, so the bars
sit slightly above the per-seed means in the table. The error bars are 95 % bootstrap intervals
over test crops.</sub>

**Are the differences real?** McNemar tests on the seed-averaged predictions
([`results/mcnemar.csv`](results/mcnemar.csv)):

| Comparison | Crops only the first gets right | Crops only the second gets right | p-value |
|---|---|---|---|
| VGG16 fine-tuned vs MobileNetV2 fine-tuned | 25 | 21 | 0.66, no detectable difference |
| VGG16 fine-tuned vs VGG16 frozen + logistic regression | 47 | 21 | 0.002 |
| MobileNetV2 fine-tuned vs VGG16 frozen + logistic regression | 46 | 24 | 0.012 |
| Small CNN vs HOG + SVM | 117 | 88 | 0.050, borderline |
| VGG16 frozen + logistic regression vs small CNN | 108 | 34 | < 10⁻⁹ |

![Accuracy against CPU latency](results/accuracy_vs_latency.png)

![Training curves, seed 0](results/training_curves.png)

<sub>Loss per epoch for seed 0. The dashed line marks the epoch whose weights were kept. The last
panel is the course protocol, in which the *test* split is monitored (next section).</sub>

---

## The course version and what changed

This began as a Deep Learning course project (2024). The submitted notebook is kept unchanged
in [`original/`](original/). It reported:

| Model | Reported test accuracy |
|---|---|
| Small CNN from scratch | 68.74 % |
| Random forest on features of an untrained CNN | 69.08 % |
| VGG16 transfer learning | 91.76 % |

An audit of that notebook found problems that made the comparison unreliable. The rebuild fixes
each one:

| In the course notebook | In this repository |
|---|---|
| The **test** split was passed to Keras as validation data, so early stopping chose the weights with the lowest *test* loss. The official validation split was never used. | Early stopping watches the validation split. The test split is scored once. |
| Only VGG16 was trained with augmentation, so its advantage over the CNN was partly augmentation. | Every network gets the same augmentation as layers inside the model. |
| The "CNN features" behind the random forest came from an **untrained** CNN (random weights), with 10 trees of depth 2. | Replaced by two meaningful baselines: HOG + SVM, and frozen ImageNet VGG16 features. |
| One run, no seeds, no uncertainty. | Three seeds per network, bootstrap CIs, McNemar tests. |
| Label encoders fit separately per split, a printed "validation loss" that was the training loss, brightness applied after VGG preprocessing. | One fixed label mapping (person = 1). Metrics are computed from saved predictions. Preprocessing is part of each model. |

**Did stopping on the test set inflate the 91.76 %?** To check, VGG16 was trained again with
the original protocol, using the same three seeds ([`results/leak.csv`](results/leak.csv)).

| Seed | Early stopping on validation (honest) | Early stopping on test (course protocol) |
|---|---|---|
| 0 | 91.6 % | 91.6 % |
| 1 | 92.1 % | 90.8 % |
| 2 | 92.3 % | 92.3 % |

On this dataset the leak did not inflate the score. For two seeds both protocols kept the same
epoch, and for the third, stopping on test loss chose a slightly *worse* epoch for accuracy. The
course's VGG16 number (91.76 %) agrees with the honest one (92.0 % ± 0.4). The protocol was still
invalid, and the rebuild is what shows that the result holds anyway.

---

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12. A GPU is optional: the whole
study ran on a laptop CPU in about 3.5 hours, most of it VGG16.

```bash
git clone https://github.com/Ysm-wld/pedestrian-classifier-transfer-learning
cd pedestrian-classifier-transfer-learning
uv sync --extra download

# 1. Data: needs a Kaggle API token in ~/.kaggle/kaggle.json (Kaggle → Settings → API)
uv run pnplo download                         # → data/Train, data/Val, data/Test

# 2. Study: resumable, and finished runs are skipped
uv run pnplo study --data-dir data            # all models, 3 seeds, plus the course-protocol runs
uv run pnplo study --data-dir data --only hog_svm vgg16_linear_probe   # quick baselines (~3 min)

# 3. Tables and figures → results/
uv run pnplo analyze

# Tests and lint
uv run pytest -q && uv run ruff check .
```

Each run writes `runs/<run>/result.json` with its metrics, training history, latency and
parameter counts. It also writes `test_proba.npy` with per-crop probabilities, so all the
analysis can be recomputed without retraining.

## Repository layout

```
src/pnplo/
  data.py         VOC-XML parsing, box clipping, crop extraction, cached splits
  models.py       small CNN, VGG16 and MobileNetV2 fine-tuning, shared augmentation layers
  experiment.py   one run = one model × seed × protocol; HOG+SVM and linear-probe baselines
  metrics.py      accuracy, false-pedestrian / miss rates, bootstrap CIs, McNemar test
  study.py        the full, resumable study
  analyze.py      runs/ → results/ (tables, significance tests, figures)
  download.py     dataset download from Kaggle
  cli.py          `pnplo download`, `pnplo study`, `pnplo analyze`
tests/                     parsing, cropping, metrics and model-wiring tests (CI on every push)
original/                  the 2024 course notebook, as submitted
results/                   every number and figure in this README
```

## Limitations

- **One dataset, small test set.** 595 test crops give confidence intervals about ±2 points wide.
  Differences smaller than that are not meaningful, which is why the significance tests matter.
- **Classification only.** The crops come from ground-truth boxes. A full detector would also
  have to find the boxes, and would see many more background regions.
- **Limited tuning.** Hyper-parameters follow the course project and are shared across models.
  Each model could probably gain a little from its own tuning, but none was given that advantage.
- **CPU latency only,** measured on one laptop. The ranking would hold on a GPU but the gaps would
  shrink.

## Data and credits

- **Dataset.** PnPLO, by C. Karthika and A. Saravanan, "Addressing False Positives in Pedestrian
  Detection", *Electronic Systems and Intelligent Computing* (ESIC 2020), Springer LNEE 686,
  [doi:10.1007/978-981-15-7031-5_103](https://doi.org/10.1007/978-981-15-7031-5_103). It is
  distributed through [Kaggle](https://www.kaggle.com/datasets/karthika95/pedestrian-detection)
  with no stated licence, so the images are **not** included here. `pnplo download` fetches
  them from Kaggle.
- **Course notebook.** Its data loading and its untrained-CNN + random-forest pipeline were
  adapted from the Kaggle notebook
  [midoyossif/pedesterian-detection](https://www.kaggle.com/code/midoyossif/pedesterian-detection)
  (Apache 2.0). The code in `src/` is a new implementation.
- **Methods.** HOG: Dalal & Triggs, CVPR 2005. VGG16: Simonyan & Zisserman, ICLR 2015.
  MobileNetV2: Sandler et al., CVPR 2018. McNemar's test: McNemar, *Psychometrika* 1947.

## Author

**Yasmin Walid.** Designed and ran the original course project (Deep Learning, AAST, 2024) and
this rebuild as a controlled study.

Released under the [MIT License](LICENSE).
