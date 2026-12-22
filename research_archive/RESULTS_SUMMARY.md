# Plant disease recognition — results summary

Hardware: one NVIDIA RTX 5070 (12 GB). 248 training runs in total.
Datasets: PlantVillage (lab, 54,305 images, 38 classes), PlantDoc (field/web, 2,922),
Plant Pathology 2020 (apple orchard, 1,730), BRACOL (coffee leaves, 1,340 usable).

---

## 1. Best model (one model, three domains)

ConvNeXt-Small (ImageNet-12k pretrained), 288 px, trained jointly on the training splits of
all three datasets, 25 epochs, strong augmentation, flip test-time augmentation,
ensemble of three seeds. Scores are macro-F1 (%) on held-out test sets that were never
trained on.

| Test set | Images | Macro-F1 | Accuracy |
|---|---|---|---|
| PlantVillage (lab) | 10,858 | **99.28** | 99.55 |
| Plant Pathology 2020 (orchard) | 345 | **99.10** | 99.13 |
| PlantDoc (field / web) | 252 | **70.77** | 71.43 |

Per seed: PlantVillage 99.09 / 99.18 / 99.13, Plant Pathology 2020 97.90 / 98.49 / 99.10,
PlantDoc 67.42 / 70.96 / 69.35.

These are **in-domain** results: the model was trained on the training split of each
dataset and tested on its held-out test split. They are not cross-dataset results.

---

## 2. Cross-dataset generalization (the main scientific result)

Models trained on PlantVillage only, then tested on field datasets **without ever seeing
them**. This is the number that says whether a laboratory benchmark predicts field
behaviour. Mean +- std over three seeds, macro-F1 (%).

| Model | PlantVillage | PlantDoc | Plant Pathology 2020 |
|---|---|---|---|
| ConvNeXt-T | 98.97 +- 0.04 | 29.96 +- 1.78 | 66.88 +- 6.27 |
| ViT-S/16 | 98.85 +- 0.19 | 28.28 +- 0.86 | 65.92 +- 6.44 |
| EfficientNet-B0 | 98.47 +- 0.11 | 17.63 +- 0.43 | 52.15 +- 3.00 |
| ResNet-50 | 98.41 +- 0.04 | 22.75 +- 0.38 | 57.88 +- 12.74 |
| ResNet-18 | 98.03 +- 0.05 | 18.94 +- 0.13 | 57.60 +- 3.26 |
| MobileNetV3-L | 97.88 +- 0.39 | 17.21 +- 0.48 | 60.69 +- 6.28 |

Every model loses 69-81 points on PlantDoc and 32-46 points on Plant Pathology 2020.
The spread between models grows from 1.1 points in the laboratory to 12.8 (PlantDoc) and
14.7 (Plant Pathology 2020) points, and the laboratory ranking predicts the field ranking
only partly (Spearman rho = 0.83 for PlantDoc, 0.49 for Plant Pathology 2020).

---

## 3. How much field data closes the gap

Fine-tuning on part of each field dataset, tested on its held-out test split (macro-F1, %).

| Dataset | Model | No field data | 10 % of field data | All field data |
|---|---|---|---|---|
| PlantDoc | ResNet-18 | 26.7 | 42.0 (222 img) | 61.9 (2,269 img) |
| PlantDoc | ConvNeXt-T | 36.1 | 56.1 (222 img) | 68.4 (2,269 img) |
| Plant Pathology 2020 | ResNet-18 | 60.4 | 92.4 (117 img) | 97.4 (1,177 img) |
| Plant Pathology 2020 | ConvNeXt-T | 66.6 | 91.8 (117 img) | 97.8 (1,177 img) |

* A few hundred labelled field images are worth more than tens of thousands of extra
  laboratory images: raising PlantVillage training data from 9,229 to 36,929 images changed
  PlantDoc macro-F1 by less than one point.
* PlantVillage pre-training helps where field data are scarce (+29.8 points for ResNet-18 at
  222 PlantDoc images) and makes no difference once the full field split is available.
* Sequential fine-tuning costs laboratory accuracy (PlantVillage macro-F1 drops to 58.7 % for
  ResNet-18). Joint training (Section 1) avoids this: 99.28 % on PlantVillage is retained.

---

## 3b. Transfer to a new crop: coffee (BRACOL)

BRACOL has five coffee biotic stresses, none of which exists in PlantVillage, so only
transfer can be measured here (the PlantVillage backbone keeps its features, the head is
new). Test set: 268 images (20 % per class, never trained on), three seeds.

| Model | Initialisation | Coffee training images | Macro-F1 | Accuracy |
|---|---|---|---|---|
| ConvNeXt-T | PlantVillage backbone | 913 | **89.75 +- 1.45** | **92.16 +- 0.99** |
| ConvNeXt-T | ImageNet | 913 | 88.83 +- 1.42 | 91.54 +- 1.20 |
| ResNet-18 | PlantVillage backbone | 913 | 88.24 +- 0.63 | 90.67 +- 0.65 |
| ResNet-18 | ImageNet | 913 | 85.94 +- 2.06 | 89.80 +- 1.41 |

Best single run: 91.41 macro-F1 / 93.28 accuracy (ConvNeXt-T, PlantVillage backbone, seed 2).

The familiar pattern repeats on a crop PlantVillage does not contain: with 227 coffee images
the PlantVillage backbone is worth +29.9 points over ImageNet initialisation for ResNet-18,
and with all 913 images the two are equal.

Two data notes, both verifiable: the archive published on Mendeley is truncated (its SHA-256
matches the published one, but it ends inside a file), so 1,402 of 1,747 leaf images were
recovered; and the sixth label value, which marks leaves with several stresses at once, is
excluded exactly like the multi-disease images of Plant Pathology 2020.

---

## 4. Other experiments

* **Ablation (ResNet-18, ten settings x three seeds).** ImageNet pre-training is worth 7.3
  points and full fine-tuning 16.6 points; augmentation choices move in-domain macro-F1 by
  less than 0.9 points.
* **Background dependence.** A model trained on colour images scores 98.0 % on the colour
  test set but 77.9 +- 18.7 % on the same leaves with the background removed, so part of what
  it learns is tied to acquisition conditions.
* **Training-set size (5-80 %).** In-domain macro-F1 rises 90.1 -> 99.5 %, while PlantDoc
  stays at 18.7-19.2 %.
* **Cross-validation.** Stratified 5-fold: 97.98 +- 0.33 % (ResNet-18) and 98.51 +- 0.37 %
  (EfficientNet-B0), matching the fixed test split.
* **Statistics.** Exact McNemar tests, 95 % bootstrap confidence intervals and Spearman rank
  correlations are reported in the paper.

---

## 5. Honest notes (please read before presenting)

1. **Cross-dataset vs in-domain.** 99.28 / 99.10 / 70.77 (Section 1) come from a model that
   was trained on those datasets. The cross-dataset numbers are the ones in Section 2
   (29.96 on PlantDoc, 66.88 on Plant Pathology 2020). Mixing the two up would be the first
   thing a reviewer or examiner would catch.
2. **PlantDoc stays near 70 %, and that is a property of the dataset.** A stronger backbone,
   higher resolution, joint training, strong augmentation, test-time augmentation and a
   three-seed ensemble together moved it from 68.4 to 70.8. The same pipeline, unchanged,
   reaches 92.2 % on coffee and 99.1 % on orchard images. PlantDoc has 28 classes and only
   2,269 training images (about 80 per class), web-scraped photographs with cluttered
   backgrounds, and label errors (see 3). Reporting it is what makes the comparison
   credible: a paper that showed only the datasets where the method scores 99 % would be
   selective reporting, and is the first thing a reviewer looks for.
3. **PlantDoc label problems found in this work.** Six images of its test split are
   byte-identical to images in its training split, and five of those six carry a *different*
   label in the two splits. Thirteen test images (5.2 %) are exact or near duplicates.
   All field results are reported with and without them (difference <= 0.8 points).
4. **Pre-training is not matched across architectures.** ConvNeXt-T and ViT-S/16 use
   ImageNet-12k/21k weights, the other four ImageNet-1k only, so architecture and
   pre-training data cannot be fully separated in Section 2.

---

## Files in this archive

```
00_START_HERE.md            this file
paper/main.pdf              6-page IEEE conference paper (author block empty)
paper/main.tex, references.bib, figures/
notebook/plant_disease_local_all.ipynb      main study, 88 runs, all outputs saved
notebook/field_experiments_results.ipynb    the three later experiments, all outputs saved
figures/                    the key figures as PNG for slides
results/                    CSV tables for every experiment
logs/                       one JSON line per training run (200 runs)
scripts/                    the field fine-tuning, coffee-transfer and joint-training experiments
```

Both notebooks open with their outputs already in place, so they can be read without
running anything. `field_experiments_results.ipynb` also re-runs in a few seconds
(it only reads the saved logs) if you want to see it execute.
