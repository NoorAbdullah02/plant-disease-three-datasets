# Plant disease classification — paper and full results

Everything needed to write, edit and defend the paper. All numbers come from two runs on a
single NVIDIA RTX 5070: the main study in `notebook/plant_disease_local_all.ipynb`
(88 models, 21 Sep 2026) and the two field fine-tuning studies in `experiment_field_finetune.py` and
`experiment_field_pp2020.py` (108 models, 29 Sep -- 1 Oct 2026).

## What is in this archive

```
paper/            The 6-page IEEE conference paper
  main.tex          LaTeX source (author block intentionally empty)
  references.bib    32 references, all verified
  figures/*.pdf     the figures used in the paper (plus unused ones from earlier drafts)
  main.pdf          compiled paper
  make_figures.py   script that regenerates every paper figure from results/
  main_9page_backup.tex        longer 9-page version (for venues with an 8-page limit)
  main_before_style_pass.tex   version before the final language revision
results/          Full experiment output
  summary.md        one-line summary of every experiment group
  experiment_setup.json  exact configuration (seeds, LR, split fingerprint, versions)
  csv/              all results as CSV (see below)
  tables/           the same results as ready-to-use LaTeX tables
  figures/          figures produced by the notebook (PDF + PNG)
  logs/runs.jsonl   one JSON line per run: metrics, per-epoch history, timings
  preds/            per-image predictions of the six architectures (seed 0-2, .npz)
results_field/    Field fine-tuning studies (experiment E)
  runs_field.jsonl    one JSON line per PlantDoc run
  runs_pp2020.jsonl   one JSON line per Plant Pathology 2020 run
  csv/field_finetune.csv, tables/field_finetune.tex
  plantdoc_duplicates.json        the duplicated PlantDoc images we found
  paper_numbers.txt               the numbers quoted in the paper
notebook/
  plant_disease_local_all.ipynb   the notebook that produced the main study
scripts/
  experiment_field_finetune.py    field fine-tuning on PlantDoc
  experiment_field_pp2020.py      the same study on Plant Pathology 2020
  analyse_field_finetune.py       table and numbers for the PlantDoc study
  analyse_field_both.py           the combined figure used in the paper
  supervise_field_experiment.sh   runs it when the GPU is free, restarts on failure
```

Not included: model checkpoints (86 MB, in `results/checkpoints/`) and the image caches
(`pvdata/`, about 8 GB). Both can be recreated by running the notebook.

## Key numbers

Trained on 20% of PlantVillage (9,229 train / 1,629 val images), tested on a fixed
PlantVillage test set (10,858 images) and, without fine-tuning, on two field datasets.
Macro-F1 in percent, mean ± std over seeds 0, 1, 2.

| Model | PlantVillage | PlantDoc | Plant Pathology 2020 |
|---|---|---|---|
| ConvNeXt-T | 98.97 ± 0.04 | 29.96 ± 1.78 | 66.88 ± 6.27 |
| ViT-S/16 | 98.85 ± 0.19 | 28.28 ± 0.86 | 65.92 ± 6.44 |
| EfficientNet-B0 | 98.47 ± 0.11 | 17.63 ± 0.43 | 52.15 ± 3.00 |
| ResNet-50 | 98.41 ± 0.04 | 22.75 ± 0.38 | 57.88 ± 12.74 |
| ResNet-18 | 98.03 ± 0.05 | 18.94 ± 0.13 | 57.60 ± 3.26 |
| MobileNetV3-L | 97.88 ± 0.39 | 17.21 ± 0.48 | 60.69 ± 6.28 |

Main findings:

1. Lab accuracy does not carry over. Every model is at 98–99% on PlantVillage but at
   17–30% on PlantDoc. The spread between models grows from 1.1 points in the lab to
   12.8 (PlantDoc) and 14.7 (Plant Pathology 2020) points.
2. The lab ranking is only a partial guide to the field ranking: Spearman rho = 0.83
   (p = 0.04) for PlantDoc, but 0.49 (p = 0.33) for Plant Pathology 2020.
3. Pre-training and full fine-tuning dominate the ablation (−7.3 and −16.6 points);
   augmentation changes in-domain F1 by less than 0.9 points.
4. Background matters: a color-trained model scores 98.0% on color images but
   77.9 ± 18.7% on the same leaves with the background removed.
5. More lab data does not help in the field: from 5% to 80% of PlantVillage, in-domain F1
   rises 90.1 → 99.5% while PlantDoc F1 stays at 18.7–19.2% (ResNet-18).
6. Caveat to state in the paper: ConvNeXt-T and ViT-S/16 use weights pretrained on
   ImageNet-12k/21k, the other four on ImageNet-1k only, so architecture and pre-training
   data are confounded (see `results/csv/pretrained_weights.csv`).

### Field fine-tuning (experiment E, PlantDoc official split)

Tested on the 252-image PlantDoc test split; macro-F1 in percent, three seeds.

PlantDoc (252-image official test split):

| Training | Field images | ResNet-18 | ConvNeXt-T |
|---|---|---|---|
| PlantVillage only (zero-shot) | 0 | 26.7 | 36.1 |
| ImageNet -> PlantDoc | 222 | 12.2 | 48.6 |
| PlantVillage -> PlantDoc | 222 | 42.0 | 56.1 |
| ImageNet -> PlantDoc | 2,269 | 61.9 | 68.4 |
| PlantVillage -> PlantDoc | 2,269 | 61.1 | 68.0 |

Plant Pathology 2020 (345-image test split of our own, seed 42, 3 classes):

| Training | Field images | ResNet-18 | ConvNeXt-T |
|---|---|---|---|
| PlantVillage only (zero-shot) | 0 | 60.4 | 66.6 |
| ImageNet -> PP2020 | 117 | 73.8 | 76.8 |
| PlantVillage -> PP2020 | 117 | 92.4 | 91.8 |
| ImageNet -> PP2020 | 1,177 | 97.4 | 97.4 |
| PlantVillage -> PP2020 | 1,177 | 97.4 | 97.8 |

7. 222 labeled field images add 15-20 points, while 27,000 extra laboratory images added
   nothing: field data is what closes the gap.
8. PlantVillage pre-training helps only while field data are scarce (+29.8 points for
   ResNet-18 at 222 images, -0.8 with the full split).
9. Fine-tuning on field data costs laboratory accuracy: on PlantDoc, PlantVillage F1 falls
   98.6 -> 58.7 (ResNet-18) and 99.0 -> 90.4 (ConvNeXt-T); on the three-class Plant
   Pathology 2020 it collapses to 30.1 and 3.2, because only three of the 38 classes are
   ever seen during fine-tuning.
10. PlantDoc itself contains six test images that are byte-identical to training images,
   five of them with a different label (`results_field/plantdoc_duplicates.json`). Results
   are reported with and without the 13 exact/near duplicates; the difference is <= 0.8 points.

## Which file to open for which number

| Question | File |
|---|---|
| Main architecture table | `results/csv/main_results.csv`, `results/tables/nb1_main_results.tex` |
| Params, GMACs, latency, throughput | `results/csv/efficiency.csv` |
| McNemar significance tests | `results/csv/mcnemar.csv` |
| Cross-dataset results | `results/csv/cross_dataset.csv` (and `..._unrestricted_38.csv` for 38-way arg-max) |
| Ablation study (A0–A9) | `results/csv/ablation.csv` |
| Training-set size study | `results/csv/data_efficiency.csv` |
| 5-fold cross-validation | `results/csv/cv.csv` |
| Per-class scores of the best model | `results/csv/per_class_best.csv` |
| PlantDoc class mapping | `results/csv/plantdoc_mapping.csv` |
| Class sizes of PlantVillage | `results/csv/class_distribution.csv` |
| Exact pretrained weight names | `results/csv/pretrained_weights.csv` |
| Per-epoch curves, run times, GPU use | `results/logs/runs.jsonl` |
| Per-image predictions (for new tests) | `results/preds/*.npz` (keys `y`, `pred`) |
| Field fine-tuning (PlantDoc) | `results_field/csv/field_finetune.csv` |
| Field fine-tuning (Plant Pathology 2020) | `results_field/csv/field_finetune_pp2020.csv` |
| Numbers quoted in the paper | `results_field/paper_numbers.txt`, `paper_numbers_both.txt` |

## Reproducing

* Paper: upload `paper/` to Overleaf and compile `main.tex` with pdfLaTeX.
* Figures: `python paper/make_figures.py` (reads `results/` and the three datasets).
* Field studies: `python scripts/experiment_field_finetune.py` and
  `python scripts/experiment_field_pp2020.py` (about 25 minutes each on a free RTX 5070),
  then `python scripts/analyse_field_both.py`.
* Everything else: open the notebook, set `QUICK = False` and run all cells. It skips runs
  that are already in `results/logs/runs.jsonl`, so it can be stopped and restarted.
  The datasets are read from `/Research/Plant`; change `LOCAL_DATA` in the config cell if
  they move. A full run takes about 2.5 hours on an RTX 5070.

## Settings used

224×224 input, AdamW (weight decay 0.05), batch size 64, learning rate 3e-4
(1e-4 for ConvNeXt-T and ViT-S), 1-epoch warm-up then cosine decay, 15 epochs, BF16,
best epoch chosen by validation macro-F1, split seed 42, split fingerprint `ec52714e60`.
Full details: `results/experiment_setup.json`.
