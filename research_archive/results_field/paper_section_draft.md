# Draft of the new paper section (numbers filled in once the runs finish)

Planned place in the paper: new subsection V-F "How much field data closes the gap?",
directly after the cross-dataset subsection, plus two sentences in the Discussion and
one in the Conclusion.

Space: the paper must stay at 6 pages, so the confusion-matrix figure (Fig. 6, single
column) moves out and the new field figure (single column) takes its place. The
per-class error sentence stays in the text, without the figure.

## Subsection text (skeleton)

Our cross-dataset results show the size of the gap but not how to close it. We therefore
fine-tune on the official PlantDoc training split (2,670 images) and test on its test
split (252 images), comparing three settings: PlantVillage only (zero-shot, E1),
ImageNet -> PlantDoc (E2), and ImageNet -> PlantVillage -> PlantDoc (E3), each with 10,
25, 50 and 100 % of the field training data, two architectures and three seeds.

[Result 1] Field fine-tuning lifts PlantDoc macro-F1 from XX % to YY % ...
[Result 2] PlantVillage pre-training is worth ZZ points over ImageNet-only initialization
           at the smallest field budget, and AA points with all 2,670 images ...
[Result 3] With only NN field images (10 % of the split), the model already reaches MM %,
           i.e. a few hundred labeled field photographs are worth more than 36,929
           additional laboratory images (Section V-D).
[Result 4] Fine-tuning on field data costs PV performance: PlantVillage F1 drops from
           98.x % to PP % (catastrophic forgetting), so a deployed model should either
           keep both datasets in training or be evaluated on both.

## Dataset caveat (verified, goes into the Datasets section or a footnote)

Six images of the PlantDoc test split are byte-identical copies of images in its training
split, and in five of these six cases the two copies carry different labels (for example
the same photograph is labeled "Corn gray leaf spot" in train and "Corn leaf blight" in
test). Thirteen test images (5.2 %) are exact or near duplicates of a training image
(average-hash Hamming distance <= 10 on 256-bit hashes). We therefore report PlantDoc
results both on the full test split and on the 239 images that remain after removing
these duplicates.

Verification commands used: md5 over all files of both splits; pixel-level comparison of
the matching pairs (MSE = 0). Duplicate list: results_field/plantdoc_duplicates.json.

## Numbers to quote

Filled automatically into results_field/paper_numbers.txt by analyse_field_finetune.py.
