# Figure and manuscript validation

- **LaTeX build:** Two final `pdflatex -interaction=nonstopmode -halt-on-error main.tex` passes completed successfully; `FINAL_RESEARCH_PAPER.pdf` is 20 pages. `latexmk` could not start because Perl is not installed, so the available direct engine was used.
- **Visual review:** Rendered pages containing the architecture and module figures, E1 metric comparison, Phase 6B per-video results, real-frame qualitative examples, and CRAFT-inspired summary. The ROUTE annotation that crossed its diagram was removed, and module figures were widened to use the manuscript's two-column width. No figure or image content was clipped in the reviewed pages.
- **Evidence and provenance:** The comparison plot reads saved E1 aggregates; qualitative paths were loaded from saved prediction arrays and aligned with four actual GP6 frames. The Phase 6B chart reads the existing official-test per-video summary. No model inference, training, or result-based tuning was performed.
- **Warnings:** The final TeX log retains several overfull/underfull box notices in dense manuscript prose, equations, and tables; the large decoder-figure overflow seen before the layout correction is gone. The inspected figures are within their page bounds.
- **Preservation:** This output is in the v2 directory. The prior v1 manuscript directory/package and the original `paper/` directory were not edited.
- **Scope:** No official-test inference, training, tuning, participant study, commit, or push was performed during this figure work.
