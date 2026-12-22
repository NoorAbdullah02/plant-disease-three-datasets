# Plant disease recognition across three datasets

A controlled study of how well laboratory-trained leaf disease classifiers work on
photographs taken outside the laboratory, and how much target-domain data closes the gap.
230 training runs on a single NVIDIA RTX 5070.

## Result

One ConvNeXt-Small trained on the training splits of all three datasets at once
(43 classes = 38 PlantVillage + 5 coffee), evaluated on three held-out test sets:

| Test set | Images | Macro-F1 | Accuracy |
|---|---|---|---|
| PlantVillage (laboratory) | 10,858 | **99.33** | **99.57** |
| Plant Pathology 2020 (orchard) | 345 | **98.80** | **98.84** |
| BRACOL (coffee) | 268 | **91.55** | **93.66** |

Other findings:

* Six ImageNet-pretrained backbones all reach 97.9-99.0 macro-F1 on PlantVillage, but only
  52-67 on orchard photographs without fine-tuning.
* About a hundred labelled target images recover most of that gap: Plant Pathology 2020 goes
  from 60.4 to 92.4 macro-F1 with 117 images.
* PlantVillage pre-training helps while target data are scarce (+11 to +19 points) and makes
  no difference once the full target split is available.
* In the ablation, pre-training and full fine-tuning dominate; augmentation changes
  laboratory scores by less than one point. Dependence on the image background is
  architecture-dependent: with the background removed, ResNet-18 falls to 77.9 but
  ConvNeXt-T only to 90.6.

## Start here

| File | What it is |
|---|---|
| [`PlantDisease_Complete.ipynb`](PlantDisease_Complete.ipynb) | the whole study: data, protocol, every experiment and result, outputs included |
| [`README_RESULTS.md`](README_RESULTS.md) | the same numbers in text form, grouped by experiment |

## Repository layout

```
PlantDisease_Complete.ipynb   complete notebook (read it on GitHub, outputs are saved)
README_RESULTS.md             every number, grouped by experiment
csv/                          one table per experiment
tables/                       the same tables as LaTeX, ready to paste into a paper
figures/                      PDF (for papers) and PNG (for slides)
logs/                         one JSON line per training run (230 runs)
scripts/                      the experiment scripts
experiment_setup.json         seeds, learning rates, split fingerprint, library versions
requirements.txt              Python packages
```

## Datasets

| Dataset | Conditions | Classes | Train | Val | Test |
|---|---|---|---|---|---|
| PlantVillage (color) | laboratory, plain background | 38 | 9,229 | 1,629 | 10,858 |
| Plant Pathology 2020 | apple orchard | 3 | 1,177 | 208 | 345 |
| BRACOL | coffee leaves, smartphone | 5 | 913 | 159 | 268 |

Splits are stratified per class with seed 42 and identical in every experiment; no test image
is used for training or for selecting the epoch. The datasets are public and are not included
here. Set `DATA_ROOT` at the top of the notebook and of each script to where they live.

## Reproducing

```bash
pip install -r requirements.txt

python scripts/experiment_field_pp2020.py     # fine-tuning on Plant Pathology 2020  (~25 min)
python scripts/experiment_bracol.py           # fine-tuning on BRACOL coffee         (~6 min)
python scripts/experiment_ablation_ext.py     # ablation on ConvNeXt-T + 30 epochs   (~2.5 h)
python scripts/experiment_joint_all.py        # one model for all three datasets     (~70 min)

python scripts/build_nopd_results.py          # rebuilds csv/ and figures/
python scripts/build_nopd_tables.py           # rebuilds tables/
```

Each script appends to its log in `logs/` and skips runs that are already recorded, so it can
be stopped and restarted.

## Notes on the data

* Plant Pathology 2020 has no public test labels, so 20 % of the labelled images per class is
  held out as a test set (seed 42). The 91 multi-disease images are excluded.
* The BRACOL archive published on Mendeley is truncated: its SHA-256 matches the published
  value, but the file ends inside an image. 1,402 of 1,747 leaves could be recovered; after
  removing 62 multi-stress images and one unreadable file, 1,342 remain.
* ConvNeXt-T and ViT-S/16 use timm weights pretrained on ImageNet-12k/21k, the other four
  backbones on ImageNet-1k only, so architecture and pre-training data are not fully
  separable in the architecture comparison.

## Environment

Python 3.12, PyTorch 2.13 (CUDA 12.2), timm 1.0.30, scikit-learn 1.9, pandas 2.3,
numpy 2.5, matplotlib 3.11; one NVIDIA RTX 5070 (12 GB).
