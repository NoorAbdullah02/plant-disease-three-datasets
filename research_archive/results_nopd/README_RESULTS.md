# Results package — PlantVillage, Plant Pathology 2020, BRACOL

Everything needed to write the paper. PlantDoc is not used anywhere in this package.
All numbers come from the run logs in `logs/`; nothing is rounded by hand.

```
README.md                  this file (every number, ready to quote)
results_notebook.ipynb     all results with figures, outputs included
csv/                       one table per experiment
tables/                    the same tables as ready-to-paste LaTeX
figures/                   PDF (for the paper) and PNG (for slides)
logs/                      one JSON line per training run
scripts/                   the experiment scripts that produced them
```

## Datasets and splits

| Dataset | Conditions | Classes | Train | Val | Test |
|---|---|---|---|---|---|
| PlantVillage (color) | laboratory, plain background | 38 | 9,229 | 1,629 | 10,858 |
| Plant Pathology 2020 | apple orchard photographs | 3 | 1,177 | 208 | 345 |
| BRACOL | coffee leaves, smartphone | 5 | 913 | 159 | 268 |

Stratified per class, split seed 42. No test image is used for training or for choosing the
epoch. PlantVillage uses 20 % of the dataset for training unless stated otherwise; its test
set is 20 % of the whole dataset and is fixed across every experiment
(split fingerprint `ec52714e60`).

Plant Pathology 2020: the 1,730 labelled single-disease images (healthy 516, rust 622,
scab 592); the 91 multi-disease images are excluded. BRACOL: the archive published on
Mendeley is truncated (its SHA-256 matches the published one but it ends inside a file), so
1,402 of 1,747 leaf images were recovered; after removing 62 multi-stress images and one
unreadable file, 1,342 remain (268 test, 913 train, 159 validation; two images fall outside
the rounded per-class subsets).

## Training protocol

224x224 input, AdamW (weight decay 0.05), batch 64, learning rate 3e-4 (1e-4 for ConvNeXt-T),
one warm-up epoch then cosine decay, 15 epochs, bfloat16, best epoch chosen on validation
macro-F1, three seeds (0, 1, 2). Augmentation: horizontal flip, rotation +-15 degrees, colour
jitter +-20 %. Hardware: one NVIDIA RTX 5070; PyTorch 2.13, timm 1.0.29.

---

## 1. Architectures on PlantVillage

Macro-F1 and accuracy in percent, mean +- std over three seeds (`csv/architectures_pv_and_pp2020.csv`).

| Model | Pre-training | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---|---|---|---|
| ResNet-18 | IN-1k | 98.58 +- 0.05 | 98.21 | 97.91 | 98.03 +- 0.05 |
| ResNet-50 | IN-1k | 98.87 +- 0.00 | 98.56 | 98.30 | 98.41 +- 0.04 |
| MobileNetV3-L | IN-1k | 98.51 +- 0.21 | 97.95 | 97.86 | 97.88 +- 0.39 |
| EfficientNet-B0 | IN-1k | 98.89 +- 0.06 | 98.60 | 98.38 | 98.47 +- 0.11 |
| **ConvNeXt-T** | IN-12k -> 1k | **99.33 +- 0.05** | 99.01 | 98.96 | **98.97 +- 0.04** |
| ViT-S/16 | IN-21k -> 1k | 99.23 +- 0.16 | 99.04 | 98.69 | 98.85 +- 0.19 |

* ConvNeXt-T misclassifies 69 of 10,858 test images (seed 0). Bootstrap 95 % CI of its
  macro-F1: 98.75-99.24, against 97.72-98.39 for ResNet-18.
* Exact McNemar test against ConvNeXt-T: p < 0.001 for all four ImageNet-1k models,
  p = 0.054 for ViT-S/16 (`csv/mcnemar_tests.csv`).
* Efficiency (`csv/efficiency.csv`): MobileNetV3-L has the fewest operations (0.22 GMACs) and
  the highest batched throughput (11,655 img/s), ResNet-18 the lowest single-image latency
  (0.86 ms), EfficientNet-B0 the highest (2.32 ms).
* Stratified 5-fold cross-validation: ResNet-18 97.98 +- 0.33 macro-F1, EfficientNet-B0
  98.51 +- 0.37 (`csv/cross_validation.csv`).
* Hardest class: corn gray leaf spot, F1 91.8; all 13 of its errors are predicted as northern
  leaf blight (`csv/per_class_plantvillage.csv`).

## 2. Zero-shot transfer to orchard photographs

The same models, no fine-tuning, on Plant Pathology 2020 (chance accuracy 33.3 %).

| Model | PlantVillage F1 | PP2020 accuracy | PP2020 macro-F1 |
|---|---|---|---|
| ConvNeXt-T | 98.97 | 67.53 +- 5.29 | **66.88 +- 6.27** |
| ViT-S/16 | 98.85 | 66.92 +- 5.59 | 65.92 +- 6.44 |
| MobileNetV3-L | 97.88 | 60.89 +- 6.35 | 60.69 +- 6.28 |
| ResNet-50 | 98.41 | 59.60 +- 11.33 | 57.88 +- 12.74 |
| ResNet-18 | 98.03 | 58.92 +- 2.53 | 57.60 +- 3.26 |
| EfficientNet-B0 | 98.47 | 53.29 +- 2.84 | 52.15 +- 3.00 |

* Every model loses 32-46 macro-F1 points when moving from the laboratory test set to orchard
  photographs, although the orchard task has only three classes.
* Seed variance rises from at most 0.4 points in the laboratory to 12.7 points here.
* If predictions are not restricted to the three classes present, accuracy falls to
  15.2-41.3 % (`csv` of the main study, `cross_dataset_unrestricted_38`).

## 3. Ablation study, two architectures

Ten settings, each changing one component of the baseline A0; three seeds; 15 epochs
(`csv/ablation_two_architectures.csv`). Macro-F1 in percent.

| ID | Setting | R18 PV | R18 PV-segm | R18 PP2020 | CvX PV | CvX PV-segm | CvX PP2020 |
|---|---|---|---|---|---|---|---|
| A0 | Baseline | 98.03 | 77.89 | 57.60 | 99.02 | 90.59 | 67.65 |
| A1 | No ImageNet pre-training | 90.72 | 8.88 | 30.33 | 71.23 | 4.20 | 24.76 |
| A2 | Frozen backbone (linear probe) | 81.47 | 60.47 | 18.31 | 96.13 | 86.47 | 59.75 |
| A3 | No augmentation | 97.62 | 81.37 | 55.80 | 98.91 | 82.71 | 71.81 |
| A4 | Horizontal flip only | 98.14 | 76.33 | 55.99 | 99.09 | 88.03 | 58.78 |
| A5 | Flip + rotation | 98.06 | 74.89 | 54.30 | 99.02 | 90.44 | 66.09 |
| A6 | Strong augmentation | 97.31 | 84.29 | 59.51 | 98.87 | 91.38 | 69.93 |
| A7 | Trained on segmented images | 79.57 | 97.26 | 45.84 | 95.48 | 98.46 | 50.04 |
| A8 | Input resolution 128 px | 96.69 | 70.69 | 59.16 | 98.89 | 85.98 | 64.56 |
| A9 | Label smoothing 0.1 | 97.99 | 79.50 | 65.19 | 99.18 | 88.33 | 63.52 |

Three findings:

1. **Pre-training dominates, and more so for the stronger backbone.** Removing ImageNet
   pre-training costs 7.31 points for ResNet-18 but 27.79 points for ConvNeXt-T.
2. **A strong backbone barely needs adaptation.** Freezing the backbone costs 16.56 points
   for ResNet-18 but only 2.89 for ConvNeXt-T; the frozen ConvNeXt-T is also the best
   ablation setting on orchard images among the ConvNeXt runs except A3 and A6.
3. **Background dependence is architecture-dependent.** Tested on the same leaves with the
   background removed, the colour-trained baseline falls to 77.89 (ResNet-18) but only to
   90.59 (ConvNeXt-T). Training on segmented images (A7) costs 18.46 points for ResNet-18 on
   the original images, 3.54 for ConvNeXt-T.
4. **Augmentation matters little in the laboratory**: A3-A6 lie within 0.9 points (ResNet-18)
   and 0.2 points (ConvNeXt-T) of each other.

**Longer schedule** (`csv/ablation_long_schedule.csv`): training A0 and A1 for 30 instead of
15 epochs gives 98.26 and 95.65 macro-F1, so the cost of removing pre-training falls from
7.31 to 2.61 points. Best epochs of the 30-epoch A1 runs: 27, 29, 24, i.e. it was still
improving at the end of the 15-epoch budget.

## 4. How much laboratory data is useful

`csv/training_set_size.csv`, macro-F1 in percent.

| Model | Data | N | PlantVillage | Plant Path. 2020 |
|---|---|---|---|---|
| ResNet-18 | 5 % | 2,311 | 90.12 | 44.96 |
| ResNet-18 | 20 % | 9,229 | 98.03 | 57.60 |
| ResNet-18 | 80 % | 36,929 | 99.52 | 56.35 |
| EfficientNet-B0 | 5 % | 2,311 | 94.05 | 45.74 |
| EfficientNet-B0 | 20 % | 9,229 | 98.47 | 52.15 |
| EfficientNet-B0 | 80 % | 36,929 | 99.69 | 55.91 |

In-domain macro-F1 grows steadily with more laboratory data; on orchard photographs it rises
until about 10-20 % of the data and then stops (52-58 %, within the seed variance).

## 5. Fine-tuning on the target dataset

`csv/finetune_pp2020.csv`, `csv/finetune_bracol_coffee.csv`. Macro-F1, three seeds.

**Plant Pathology 2020** (345 test images)

| Initialisation | 117 img | 293 img | 588 img | 1,177 img |
|---|---|---|---|---|
| ResNet-18, ImageNet | 73.81 | 92.67 | 96.14 | 97.42 |
| ResNet-18, PlantVillage | **92.40** | 94.41 | 96.69 | 97.42 |
| ConvNeXt-T, ImageNet | 76.79 | 95.73 | 97.11 | 97.43 |
| ConvNeXt-T, PlantVillage | **91.83** | 96.31 | 97.60 | **97.79** |

Zero-shot (no target images): ResNet-18 60.43, ConvNeXt-T 66.57.
Best accuracy with all images: 97.97 (ResNet-18), 98.55 / 99.13 for ConvNeXt-T seeds.

**BRACOL coffee** (268 test images)

| Initialisation | 90 img | 227 img | 455 img | 913 img |
|---|---|---|---|---|
| ResNet-18, ImageNet | 22.85 | 39.92 | 64.43 | 85.94 |
| ResNet-18, PlantVillage | **33.82** | **69.78** | **84.62** | 88.24 |
| ConvNeXt-T, ImageNet | 51.91 | 83.19 | 89.37 | 88.83 |
| ConvNeXt-T, PlantVillage | **78.08** | 86.31 | 88.09 | **89.75** |

Accuracy with all 913 images: 90.67 (ResNet-18), **92.16** (ConvNeXt-T, PlantVillage
initialisation). Best single run: 91.41 macro-F1 / 93.28 accuracy.

Pattern on both datasets: PlantVillage pre-training is worth a lot while target data are
scarce (+18.6 and +15.0 points at about a hundred images on Plant Pathology 2020; +11.0 and
+26.2 on coffee) and makes no difference once the full training split is available.

A note for the text: sequential fine-tuning costs laboratory accuracy. After fine-tuning on
all of Plant Pathology 2020, PlantVillage macro-F1 falls from 98.6 to 30.1 (ResNet-18) and
from 99.0 to 3.2 (ConvNeXt-T), because only three of the 38 classes are seen during
fine-tuning. Section 6 avoids this.

## 6. One model for all three datasets

A single ConvNeXt-Small (ImageNet-12k, 288 px, 25 epochs, strong augmentation, label
smoothing, flip test-time augmentation, ensemble of three seeds) trained on the three
training splits at once. The label spaces are merged: 38 PlantVillage classes + 5 coffee
classes = 43 outputs; Plant Pathology 2020 reuses three of the apple classes. Each test set
is scored with a masked arg-max over the classes it contains
(`csv/joint_all_three_datasets.csv`, `tables/joint_all_three_datasets.tex`).

| Test set | Images | Macro-F1 | Accuracy |
|---|---|---|---|
| PlantVillage | 10,858 | **99.33** | **99.57** |
| Plant Pathology 2020 | 345 | **98.80** | **98.84** |
| BRACOL coffee | 268 | **91.55** | **93.66** |

Per seed: PlantVillage 99.24 / 99.17 / 99.25, Plant Pathology 2020 98.22 / 99.09 / 98.50,
BRACOL 93.07 / 91.73 / 91.51 (macro-F1).

Two points worth making in the text:

* joint training removes the forgetting seen with sequential fine-tuning: PlantVillage stays
  at 99.33 instead of dropping to 30.1 (ResNet-18) or 3.2 (ConvNeXt-T);
* one network covers a laboratory benchmark, an orchard dataset and a different crop at
  93-99 % accuracy, so a single deployed model is realistic.

## Files you will want while writing

| Need | File |
|---|---|
| LaTeX tables, ready to paste | `tables/*.tex` |
| Figures for the paper | `figures/*.pdf` |
| Figures for slides | `figures/*.png` |
| Any number, raw | `csv/*.csv`, `logs/*.jsonl` |
| Everything with outputs | `results_notebook.ipynb` |
