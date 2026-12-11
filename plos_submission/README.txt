PLOS ONE SUBMISSION FOLDER — ready for Editorial Manager
===========================================================
This folder is the complete, self-contained resubmission package for
PONE-D-26-55757, built from the finished, compile-verified manuscript in
../paper/. Read submission_checklist.txt first — it has every field and file
you need, in the order Editorial Manager asks for them.

FILES IN THIS FOLDER
---------------------
submission_checklist.txt   <- START HERE. Every EM field + file, ready to use.
Manuscript.pdf              <- Upload this as the "Manuscript" file (figures OFF,
                                captions only — correct PLOS convention).
cover_letter.txt             <- Plain text, paste directly into EM's cover letter box.
cover_letter.md              <- Same text, Markdown-formatted, for your own reading.
figures/                     <- Upload each file separately as its own Figure /
                                Supporting Information item (Fig1.png...Fig7.png,
                                S1_Fig.png, S2_Fig.png, S3_Fig.png). All confirmed
                                300 DPI.
main.tex, references.bib,
plos2025.bst                 <- Source files (NOT uploaded at initial submission;
                                kept here for your own Overleaf editing and in case
                                of a later production request). showfiguresfalse is
                                set in this copy, matching Manuscript.pdf.
manuscript_preview_with_figures_NOT_FOR_UPLOAD.pdf
                              <- Figures embedded inline, for your own proofreading
                                only. Never upload this file to PLOS.

WHAT WAS VERIFIED BEFORE THIS FOLDER WAS BUILT
-------------------------------------------------
- main.tex compiles cleanly (pdflatex + bibtex, 2 extra passes): 0 errors,
  0 undefined references, in both the figures-on (18 pages) and figures-off
  (13-14 pages) configurations.
- Every \cite{} key has a matching references.bib entry; every \ref{} resolves.
- Abstract trimmed to 299 words to fit PLOS ONE's ~300-word house style.
- All 10 figures confirmed at 300 DPI (previously some were at 200 DPI; the
  generating script plos_study/make_figures.py was updated and all affected
  figures regenerated, then re-copied into paper/figures/ and recompiled into
  Manuscript.pdf/manuscript_preview).
- Table and figure numbers quoted in cover_letter.txt (Tables 2, 3, 4, 8, 9)
  were cross-checked against the compiled manuscript's own numbering.

NOT YET DONE (needs you, or your explicit go-ahead)
-------------------------------------------------------
- Nothing in this folder or ../paper/ has been committed or pushed to git yet.
- The Acknowledgments section in main.tex is still a placeholder.
- Two reference entries (kant2025resvggnet, jakir2025mangoleafxnet) have a
  minor unverified author-name detail — see submission_checklist.txt section 4.
