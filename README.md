# Plant disease recognition across three datasets

How well do leaf disease classifiers trained in the laboratory work on photographs taken
outside it, and how much target-domain data closes the gap? 230 training runs on a single
NVIDIA RTX 5070, with every run log, table and figure included.

## Result

One ConvNeXt-Small trained on the training splits of all three datasets at once
(43 classes = 38 PlantVillage + 5 coffee), evaluated on three held-out test sets:

| Test set | Images | Macro-F1 | Accuracy |
|---|---|---|---|
| PlantVillage (laboratory) | 10,858 | **99.33** | **99.57** |
| Plant Pathology 2020 (orchard) | 345 | **98.80** | **98.84** |
| BRACOL (coffee) | 268 | **91.55** | **93.66** |

Other findings:

* Six ImageNet-pretrained backbones all reach 97.9–99.0 macro-F1 on PlantVillage, but only
  52–67 on orchard photographs without fine-tuning.
* About a hundred labelled target images recover most of that gap: Plant Pathology 2020 goes
  from 60.4 to 92.4 macro-F1 with 117 images.
* PlantVillage pre-training helps while target data are scarce (+11 to +19 points) and makes
  no difference once the full target split is available.
* In the ablation, pre-training and full fine-tuning dominate; augmentation changes
  laboratory scores by less than one point. Dependence on the image background is
  architecture-dependent: with the background removed ResNet-18 falls to 77.9, ConvNeXt-T
  only to 90.6.
* Half of the gap usually attributed to pre-training is a budget effect: training for 30
  instead of 15 epochs shrinks it from 7.31 to 2.61 points.

## Start here

| File | What it is |
|---|---|
| [`PlantDisease_Complete.ipynb`](PlantDisease_Complete.ipynb) | the whole study — data, protocol, every experiment and result, outputs saved so it reads on GitHub without running |
| [`README_RESULTS.md`](README_RESULTS.md) | the same numbers in text form, grouped by experiment |

## Datasets

None of the image data is included here. All three datasets are public:

| Dataset | Download | Reference |
|---|---|---|
| **PlantVillage** (color + segmented) | [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) · [GitHub mirror](https://github.com/spMohanty/PlantVillage-Dataset) | Hughes & Salathé, [arXiv:1511.08060](https://arxiv.org/abs/1511.08060) |
| **Plant Pathology 2020** | [Kaggle competition](https://www.kaggle.com/c/plant-pathology-2020-fgvc7) | Thapa et al., *Applications in Plant Sciences* 8(9):e11390, [doi:10.1002/aps3.11390](https://doi.org/10.1002/aps3.11390) |
| **BRACOL** (coffee leaves) | [Mendeley Data](https://data.mendeley.com/datasets/yy2k5y8mxg/1) ([doi:10.17632/yy2k5y8mxg.1](https://doi.org/10.17632/yy2k5y8mxg.1)) | Esgario, Krohling & Ventura, *Computers and Electronics in Agriculture* 169:105162, [doi:10.1016/j.compag.2019.105162](https://doi.org/10.1016/j.compag.2019.105162) |

Expected layout (set `PLANT_DATA_ROOT` to this folder, default `/Research/Plant`):

```
$PLANT_DATA_ROOT/
  archive(1)/plantvillage dataset/color/        38 class folders
  archive(1)/plantvillage dataset/segmented/    the same leaves without background
  plant-pathology-2020-fgvc7/                   train.csv and images/
  bracol/coffee-datasets/coffee-datasets/leaf/  dataset.csv and images/
```

### Splits

| Dataset | Conditions | Classes | Train | Val | Test |
|---|---|---|---|---|---|
| PlantVillage | laboratory, plain background | 38 | 9,229 | 1,629 | 10,858 |
| Plant Pathology 2020 | apple orchard | 3 | 1,177 | 208 | 345 |
| BRACOL | coffee leaves, smartphone | 5 | 913 | 159 | 268 |

Stratified per class with seed 42 and identical in every experiment; no test image is used
for training or for selecting the epoch. PlantVillage uses 20 % of the dataset for training
unless a run says otherwise, and its test set (20 % of the whole dataset) is fixed
everywhere — split fingerprint `ec52714e60`.

Notes on the data:

* Plant Pathology 2020 has no public test labels, so the test set is our own 20 % per class.
  The 91 multi-disease images are excluded.
* The BRACOL archive published on Mendeley is truncated: its SHA-256 matches the published
  value, but the file ends inside an image. 1,402 of 1,747 leaves could be recovered; after
  removing 62 multi-stress images and one unreadable file, 1,342 remain.
* ConvNeXt-T and ViT-S/16 use timm weights pretrained on ImageNet-12k/21k, the other four on
  ImageNet-1k only, so architecture and pre-training data are not fully separable in the
  architecture comparison.

## Repository layout

```
PlantDisease_Complete.ipynb   complete notebook, outputs included
README_RESULTS.md             every number, grouped by experiment
scripts/
  common.py                   data loading, the fixed splits, training, evaluation
  experiment_pp2020.py        fine-tuning on Plant Pathology 2020        (54 runs)
  experiment_bracol.py        transfer to coffee leaves                  (48 runs)
  experiment_ablation_ext.py  ablation on ConvNeXt-T + 30-epoch schedule (36 runs)
  experiment_joint_all.py     one model for all three datasets            (4 runs)
  build_results.py            rebuilds csv/ and figures/ from logs/
  build_tables.py             rebuilds tables/ (LaTeX)
logs/                         one JSON line per run (230 runs)
csv/                          aggregated tables
tables/                       the same tables as LaTeX
figures/                      PDF (papers) and PNG (slides)
experiment_setup.json         seeds, learning rates, split fingerprint, versions
```

## Clone and use

Clone the repository and enter its folder:

```bash
git clone https://github.com/NoorAbdullah02/plant-disease-three-datasets.git
cd plant-disease-three-datasets
```

Create and activate a virtual environment, then install the dependencies (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the three datasets from the links above and arrange them using the **Expected layout** shown in the Datasets section. Set `PLANT_DATA_ROOT` to the directory containing those dataset folders. For example:

```bash
export PLANT_DATA_ROOT="$HOME/Research/Plant"
```

To read the complete study, open `PlantDisease_Complete.ipynb` in Jupyter or VS Code. The notebook includes saved outputs, so you can review the results without downloading the image datasets or running training. To run experiments, use the scripts below; training requires the datasets and a supported PyTorch device.

## Run experiments

```bash
export PLANT_DATA_ROOT=/path/to/datasets

python scripts/experiment_pp2020.py        # ~25 min on a free RTX 5070
python scripts/experiment_bracol.py        # ~6 min  (needs the checkpoints from the line above)
python scripts/experiment_ablation_ext.py  # ~2.5 h
python scripts/experiment_joint_all.py     # ~70 min

python scripts/build_results.py            # rebuilds csv/ and figures/
python scripts/build_tables.py             # rebuilds tables/
```

Each script appends to its log in `logs/` and skips runs that are already recorded, so it can
be stopped and restarted. `BATCH=16 python scripts/...` lowers the batch size on a smaller
GPU, and `MODELS=resnet18 python scripts/...` restricts it to one architecture.

The main study — the six architectures, the ResNet-18 ablation, the training-set-size study
and the cross-validation — was produced by a separate notebook; its per-run output is in
`logs/runs_main_study.jsonl`.

## Training protocol

224×224 input, AdamW (weight decay 0.05), batch 64, learning rate 3e-4 (1e-4 for ConvNeXt-T
and ViT-S/16), one warm-up epoch then cosine decay, 15 epochs, bfloat16, best epoch chosen on
validation macro-F1, three seeds (0, 1, 2). Augmentation: horizontal flip, rotation ±15°,
colour jitter ±20 %. The joint model uses 288 px, 25 epochs, stronger augmentation, label
smoothing 0.1 and flip test-time augmentation.

Environment: Python 3.12, PyTorch 2.13 (CUDA 12.2), timm 1.0.30, scikit-learn 1.9,
pandas 2.3, numpy 2.5, matplotlib 3.11; one NVIDIA RTX 5070 (12 GB).

## License

Code: MIT. The datasets keep their own licences — see the links above.
