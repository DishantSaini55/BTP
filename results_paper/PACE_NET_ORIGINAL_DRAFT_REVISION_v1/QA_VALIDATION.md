# Build and content validation

- **Build:** `pdflatex`, `bibtex`, and two final `pdflatex` passes completed successfully.
- **Output:** 19-page two-column PDF, `FINAL_RESEARCH_PAPER.pdf`.
- **References:** The final LaTeX log contains no unresolved citation or cross-reference warnings.
- **Layout review:** Pages 11--16 were rendered and inspected. Original GP6 tables, Phase 5/6 tables, the 13-video Phase 6B plot, CRAFT plots, and trajectory examples were visible without clipping in the inspected pages.
- **Remaining TeX diagnostics:** The build log contains a PDF 1.7 inclusion-version notice for an original architecture PDF and a small number of overfull/underfull box diagnostics from dense equations/tables. They did not stop compilation; the inspected pages show no clipped table or figure content.
- **Source preservation:** The supplied original ZIP was extracted unchanged into `original_source/`; revised files are outside that preserved copy.
- **Scope:** No model inference, training, hyperparameter tuning, official-test access, participant recruitment, manuscript edits in `paper/`, commit, or push occurred.

The PDF and source ZIP are reproducible from `main.tex`, `references.bib`, `sections/`, and `figures/` using the included supporting materials as needed.
