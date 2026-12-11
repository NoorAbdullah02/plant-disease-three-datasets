# Cover Letter — Resubmission of PONE-D-26-55757

Dear Editor,

Thank you for your decision letter on manuscript PONE-D-26-55757 ("Deep Transfer
Learning for Multi-Crop Plant Disease Classification: A Cross-Dataset Benchmark with
Class-Weighted, Attention-Enhanced ResNet50"). We have substantially revised the
manuscript to address all three concerns raised at the editorial screening stage, and
are resubmitting it under a new title that reflects the revised framing: "Attention
and Class-Weighting Do Not Significantly Improve ResNet50 for Plant Disease
Classification: A Controlled, Statistically Powered Benchmark Across Eight
Architectures and Three Datasets."

We would also note that PLOS ONE's publication criteria emphasize technical
soundness, rigor, and conclusions supported by the data, rather than novelty or
perceived impact. The revisions below were designed with that standard specifically
in mind: rather than searching for a way to claim a larger improvement, we re-ran the
original comparisons with enough statistical power to find out whether the originally
reported improvements were real, and reported what we found, including where the
answer was "no."

## 1. Limited novelty (ResNet50 + SE-attention + class-weighted loss is an established
combination with marginal, inconsistent gains)

We agree with this assessment of the original submission, and have changed the
paper's central claim accordingly rather than attempting to argue around it. The
revised manuscript no longer claims that SE-attention and class-weighted loss improve
ResNet50. Using McNemar's exact test on predictions pooled across 5 cross-validation
folds (Table 3), we show that neither modification, alone or combined, produces a
statistically significant change in ResNet50's predictions in 8 of 9 tested
comparisons across three datasets. We report this as a finding in its own right, not
as a limitation to work around.

In its place, the paper's contribution is now a controlled 8-architecture benchmark
(Table 2) showing that architecture family, not attention or loss-reweighting,
is what actually moves performance for this problem: ConvNeXt-Tiny and ViT-S/16
significantly outperform every ResNet50 variant on two of the three datasets
(McNemar p < 0.05 in all eight comparisons, Table 4), and do so while using fewer
parameters and lower measured inference latency than ResNet50. This reframes the
paper's novelty away from "a modified ResNet50" and toward an evidence-based,
negative-plus-positive result about which design choices in this space actually
matter, measured under one controlled protocol rather than compared across papers
with different training recipes.

## 2. Insufficient SOTA comparison (no comparison against hybrid CNN-Transformer or
attention architectures)

We have added four additional architecture families, trained and evaluated under the
exact same protocol, data splits, and compute budget as every ResNet50 variant:
MobileNetV3-Large, EfficientNet-B0, ConvNeXt-Tiny, and ViT-S/16 (Vision Transformer).
This is now the main benchmark reported in the paper (Table 2, Figure 2), rather than
an afterthought. We additionally report an updated comparison against values reported
in the existing literature on the same two smaller datasets (Tables 8 and 9), including
several hybrid CNN-Transformer architectures from recent work, so readers can see both
a controlled, same-protocol comparison and the broader published landscape side by
side.

## 3. Insufficient experimental validation (single fixed splits, reliability of small
gains uncertain)

This was the most substantive of the three concerns, and the one that drove the bulk
of the revision. Every comparison in the paper, the ResNet50+SE/class-weighted
ablation, the 8-architecture benchmark, and an 8-factor ablation study, is now
evaluated under stratified 5-fold cross-validation (scikit-learn StratifiedKFold,
seed 42) rather than a single fixed 70/15/15 split. We report 5-fold mean ± standard
deviation for every condition, and we additionally run McNemar's exact test on
predictions pooled across all five folds for every pairwise comparison the paper
makes a claim about, so that every "X beats Y" or "X does not significantly differ
from Y" statement in the paper is backed by a formal significance test, not a point
estimate from one split. We also added an exact-duplicate audit (MD5 hashing) across
all three datasets before splitting, to rule out train/test leakage as a confound,
and extended both the calibration analysis (Expected Calibration Error, Brier score)
and the Grad-CAM explainability analysis from one dataset to all three.

## Other changes

We have retained, and narrowed, the paper's Limitations section. Of the five
limitations listed in the original submission, four are now addressed directly by the
revisions above (single-split evaluation, ResNet50-only comparison, calibration/
Grad-CAM limited to one dataset, and the underlying statistical-power problem that
motivated this whole revision). The one limitation we have not attempted to resolve,
and say so plainly, is that none of the three datasets includes genuinely
out-of-distribution field images (different cameras, lighting, or geographic
conditions); addressing that honestly would require new, independently collected
field data rather than a different split of the same source images, and we did not
want to claim a fix we had not actually made.

We believe the revised manuscript directly answers all three concerns raised, with
real re-run experiments rather than rewritten text, and we hope it is now suitable
for full peer review. Thank you for your time and consideration.

Sincerely, on behalf of all authors,
Sheikh Noor Abdullah (Corresponding author)
A B M Kabir Hossain
