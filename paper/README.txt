PLOS ONE SUBMISSION PACKAGE — README
=====================================

WHAT'S IN THIS ZIP
-------------------
main.tex              The manuscript (official PLOS LaTeX template v3.8, Apr 2026)
references.bib        BibTeX database (21 references, matched to the in-text citations)
plos2025.bst          PLOS's required BibTeX style file — do not rename or delete
figures/               18 PNG figures (Fig1-9 main text, S1_Fig-S9_Fig supporting information)

HOW TO OPEN IN OVERLEAF
-------------------------
1. Go to overleaf.com -> New Project -> Upload Project
2. Upload this entire zip file as-is (keep the folder structure: main.tex, references.bib,
   plos2025.bst, and the figures/ folder all at the top level)
3. Set main.tex as the main document (Overleaf usually detects this automatically)
4. Compiler: pdfLaTeX. Overleaf will run pdflatex -> bibtex -> pdflatex -> pdflatex
   automatically; if citations show as "[?]" on first compile, just click "Recompile"
   once or twice more (BibTeX needs an extra pass).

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
     individual Figure / Supporting Information files, using the same Fig1-Fig9 /
     S1_Fig-S9_Fig numbering already used in the captions.

All 18 figures are already high-resolution PNGs (300 DPI), generated directly from
the notebooks' own output (Fig2-7, S1-S9) or custom-built from the same verified
numbers (Fig1 architecture diagram, Fig8-9 literature comparison charts), so they
should pass PLOS's figure-quality checks as-is.

FIELDS THAT GO INTO THE PLOS SUBMISSION SYSTEM, NOT INTO main.tex
----------------------------------------------------------------------
PLOS's own LaTeX guidelines say Author Contributions, Funding, Data Availability,
and Competing Interests are entered directly into dedicated fields in PLOS's
Editorial Manager submission system, not typed into the .tex file. Below is each
field, ready to paste, based on everything already established in this project.

--- Author Contributions (CRediT taxonomy) ---
Sheikh Noor Abdullah: Conceptualization, Methodology, Software, Validation, Formal
analysis, Investigation, Data curation, Writing - original draft, Writing - review
& editing, Visualization, Supervision, Project administration.

--- Data Availability Statement ---
All three datasets used in this study are publicly available on Kaggle: PlantVillage
(https://www.kaggle.com/datasets/emmarex/plantdisease), Corn/Maize Leaf Disease
(https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset),
and Mango Leaf Disease (https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset).
The complete analysis code (Jupyter notebooks for all experiments reported in this
study) is available at: https://github.com/NoorAbdullah02/plant-disease-three-datasets

--- Funding Statement ---
The author(s) received no specific funding for this work.

--- Competing Interests ---
The authors have declared that no competing interests exist.

OUTSTANDING ITEMS BEFORE YOU SUBMIT
---------------------------------------
1. Acknowledgments section in main.tex is still a placeholder
   ("[To be completed by the author(s).]"). PLOS says this section is only for
   general thanks (not funding/contributions, which go in the system fields above) —
   fill it in yourself, or delete the section if you have nobody to thank.

2. Two references have minor unresolved details, both already flagged honestly
   in references.bib via a `note` field:
   - kant2025resvggnet (ref for the ResVGG-Net mango paper): only the first author
     "Kant V." could be confirmed; the full co-author list needs a final check
     against the publisher's page (Applied Fruit Science, DOI 10.1007/s10341-025-01667-2)
     before submission.
   - shandilya2025cnnvit: the DOI prefix (fsn3) suggests the venue may actually be
     "Food Science & Nutrition" rather than a computer-vision-specific journal —
     worth a quick double-check that this is the venue you intend to cite.

3. jakir2025mangoleafxnet: the first author's given name ("Jakir") could not be
   independently confirmed from available search results — also flagged with a
   `note` in references.bib.

Everything else (all numeric results, table values, and the other 18 references,
including the 3 added for literature review breadth: Johnson & Khoshgoftaar 2019 on
class imbalance, Shoaib et al. 2023 review, and Ergün et al. 2026 on calibration
in agriculture) has already been cross-checked against the underlying notebooks
and verified against the original publications.

FUNDING
---------
This work received no specific funding.
