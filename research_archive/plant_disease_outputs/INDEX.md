# Index — what is in this archive

230 training runs on one NVIDIA RTX 5070. Three datasets: PlantVillage (lab),
Plant Pathology 2020 (apple orchard), BRACOL (coffee). PlantDoc is not used anywhere here.

## Read first

| File | What it is |
|---|---|
| `README.md` | Every number, grouped by experiment. This is the file to keep open while writing. |
| `results_notebook.ipynb` | The same results as a notebook, with figures, outputs already saved. |

## Headline result

One ConvNeXt-Small trained on the three training splits at once (43 classes), tested on the
three held-out test sets:

| Test set | Macro-F1 | Accuracy |
|---|---|---|
| PlantVillage (10,858 images) | 99.33 | 99.57 |
| Plant Pathology 2020 (345) | 98.80 | 98.84 |
| BRACOL coffee (268) | 91.55 | 93.66 |

## Folders

| Folder | Files | Contents |
|---|---|---|
| `csv/` | 13 | one table per experiment, plain CSV |
| `tables/` | 7 | the same tables as LaTeX, ready to paste |
| `figures/` | 9 PDF + PNG | PDF for the paper, PNG for slides |
| `logs/` | 5 | one JSON line per run: metrics, per-epoch history, timings |
| `scripts/` | 9 | the experiment scripts that produced everything |
| `experiment_setup.json` | 1 | seeds, learning rates, split fingerprint, library versions |

## Figures

| File | Shows |
|---|---|
| `dataset_samples` | example images from the three datasets |
| `fig1_lab_vs_orchard` | the lab-to-orchard gap for all six architectures |
| `fig_training_curves` | training loss and validation macro-F1 per epoch |
| `fig_f1_latency` | accuracy against GPU latency |
| `ablation_deltas_two_architectures` | every ablation on ResNet-18 and ConvNeXt-T |
| `training_set_size` | effect of 5-80 % of PlantVillage |
| `fig_finetune_pp_bracol` | fine-tuning curves on orchard and coffee images |
| `gradcam_plantvillage` | where the models look (colour vs segmented training) |
| `fig_confusion` | confusion matrix of the best PlantVillage model |

## Experiments behind the numbers

| Part | Runs | Log file |
|---|---|---|
| Architectures, ablation, data size, cross-validation | 88 | `logs/runs_main_study_88.jsonl` |
| Ablation on ConvNeXt-T + 30-epoch schedule | 36 | `logs/runs_ablation_extended_36.jsonl` |
| Fine-tuning on Plant Pathology 2020 | 54 | `logs/runs_pp2020_finetune_54.jsonl` |
| Fine-tuning on BRACOL coffee | 48 | `logs/runs_bracol_finetune_48.jsonl` |
| Joint model on all three datasets | 4 | `logs/runs_joint_all_4.jsonl` |
