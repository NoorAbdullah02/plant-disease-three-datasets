PLOS ONE SUBMISSION PACKAGE — README
=====================================
(Resubmission after desk rejection of PONE-D-26-55757. This package replaces the
earlier version entirely: new title, new framing, new experiments, new figures.)

WHAT'S IN THIS ZIP
-------------------
main.tex              The manuscript (official PLOS LaTeX template v3.8, Apr 2026)
references.bib        BibTeX database (48 references, matched to the in-text citations)
plos2025.bst          PLOS's required BibTeX style file — do not rename or delete
figures/               10 PNG figures (Fig1-Fig7 main text, S1_Fig-S3_Fig supporting information)

HOW TO OPEN IN OVERLEAF
-------------------------
1. Go to overleaf.com -> New Project -> Upload Project
2. Upload this entire zip file as-is (keep the folder structure: main.tex, references.bib,
   plos2025.bst, and the figures/ folder all at the top level)
3. Set main.tex as the main document (Overleaf usually detects this automatically)
4. Compiler: pdfLaTeX. Overleaf will run pdflatex -> bibtex -> pdflatex -> pdflatex
   automatically; if citations show as "[?]" on first compile, just click "Recompile"
   once or twice more (BibTeX needs an extra pass).

Locally verified: this package compiles cleanly with pdflatex + bibtex (2 extra passes),
0 errors, 0 undefined references, 18-page PDF.

IMPORTANT — FIGURES AND PLOS SUBMISSION RULES
------------------------------------------------
PLOS does NOT want figures embedded inside the manuscript PDF for the actual journal
submission. Each figure must be uploaded as its own separate file through PLOS's
submission system.

To make it easy to proofread the paper yourself in Overleaf, main.tex currently has
\showfigurestrue near the top, which makes every figure render inline when you compile.

Before you submit to PLOS:
  1. Open main.tex and change \showfigurestrue to \showfiguresfalse (one line, near
     the top of the file, inside the "FIGURE TOGGLE" comment block).
  2. Recompile — the manuscript PDF will now show only the captions, no images,
     matching what PLOS expects in the submitted manuscript file.
  3. Upload each file in figures/ separately through PLOS's Editorial Manager as
     individual Figure / Supporting Information files, using the same Fig1-Fig7 /
     S1_Fig-S3_Fig numbering already used in the captions.

All 10 figures are high-resolution PNGs generated directly from this study's own
analysis scripts (plos_study/make_figures.py), from the real 5-fold cross-validation
results in plos_study/logs/ (not placeholders or mockups).

FIELDS THAT GO INTO THE PLOS SUBMISSION SYSTEM, NOT INTO main.tex
----------------------------------------------------------------------
PLOS's own LaTeX guidelines say Author Contributions, Funding, Data Availability,
and Competing Interests are entered directly into dedicated fields in PLOS's
Editorial Manager submission system, not typed into the .tex file. Below is each
field, ready to paste.

--- Author Contributions (CRediT taxonomy) ---
[TODO — confirm A B M Kabir Hossain's actual roles before submitting; the split
below is a placeholder guess, not verified with him]
A B M Kabir Hossain: Supervision, Project administration, Writing - review & editing.
Sheikh Noor Abdullah: Conceptualization, Methodology, Software, Validation, Formal
analysis, Investigation, Data curation, Writing - original draft, Writing - review
& editing, Visualization.

--- Data Availability Statement ---
All three datasets used in this study are publicly available on Kaggle: PlantVillage
(https://www.kaggle.com/datasets/emmarex/plantdisease, 15-class subset, 20,638 images
before deduplication), Corn/Maize Leaf Disease
(https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset,
4 classes, 4,188 images before deduplication), and Mango Leaf Disease
(https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset, 8 classes,
4,000 images before deduplication). Exact-duplicate images (identified by MD5 hash)
were removed before analysis; deduplicated counts (20,624 / 4,186 / 3,979) and the
stratified 5-fold split procedure (scikit-learn StratifiedKFold, seed 42) are
documented in Materials and Methods. The complete analysis code (dataset
verification, training, statistical analysis, and figure/table generation scripts
for every experiment reported in this study) is available from the corresponding
author upon reasonable request.

--- Funding Statement ---
The author(s) received no specific funding for this work.

--- Competing Interests ---
The authors have declared that no competing interests exist.

REPRODUCIBILITY DETAILS (for Methods / reviewers)
---------------------------------------------------
- Data integrity: every image's MD5 hash was computed per dataset; only the first
  occurrence of each unique hash was kept. Removed: 14/20,638 (PlantVillage-15),
  2/4,188 (Corn/Maize), 21/4,000 (Mango).
- Splits: stratified 5-fold cross-validation (scikit-learn StratifiedKFold,
  shuffle=True, random_state=42), identical fold assignment reused across every
  architecture and every ablation condition on a given dataset, so pooled
  predictions are sample-aligned across conditions for paired significance testing.
- Training: PyTorch + timm (ImageNet-pretrained backbones), AdamW (weight decay
  0.05), linear warmup (1 epoch) + cosine decay, 15 epochs, bfloat16 autocast,
  batch size 64, learning rate 3e-4 (1e-4 for ConvNeXt-Tiny / ViT-S/16),
  224x224 input (128x128 in one ablation arm), GPU-side augmentation.
  Single NVIDIA RTX 5070 GPU.
  Checkpoint selection: best validation macro-F1 within each fold.
- Statistics: McNemar's exact test (scipy.stats.binomtest on discordant pairs) on
  pooled 5-fold predictions for every reported pairwise comparison; bootstrap 95%
  CIs (2,000 resamples) on pooled macro-F1; Expected Calibration Error (10 bins)
  and Brier score for calibration.
- Full per-run results (160 architecture x fold x dataset runs plus the 8-factor
  ablation), per-image predictions, and 3 saved model checkpoints are retained in
  plos_study/logs/ in the project repository for independent verification.
- Known, honestly-disclosed scope limit: per-fold training-loss/accuracy curves
  were not persisted in this round (only final-epoch checkpoint metrics), so no
  training-curve supplementary figure is included.

OUTSTANDING ITEMS BEFORE YOU SUBMIT
---------------------------------------
1. Author Contributions (CRediT) split above is an unverified placeholder guess for
   A B M Kabir Hossain — confirm his actual roles with him before submitting.

2. Two references carry minor unresolved author-list details, both already flagged
   in references.bib via a `note` field, carried over unchanged from the earlier
   submission and not re-verified in this round:
   - kant2025resvggnet (ResVGG-Net mango paper): only first author "Kant V."
     confirmed; full co-author list worth a final check against the publisher's
     page (Applied Fruit Science, DOI 10.1007/s10341-025-01667-2) before submission.
   - jakir2025mangoleafxnet: first author's given name ("Jakir") could not be
     independently confirmed from available search results.

3. A cover letter draft addressing all three desk-rejection points is provided
   separately as cover_letter.md in this same folder — review and adapt before
   pasting into PLOS's Editorial Manager cover letter field.

FUNDING
---------
This work received no specific funding.
