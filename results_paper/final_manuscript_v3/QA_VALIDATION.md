# Manuscript v3 validation

## Build

- Built with MiKTeX pdfLaTeX and BibTeX.
- Final PDF: `FINAL_RESEARCH_PAPER.pdf` (9 pages).
- Citations and references resolve after BibTeX and final LaTeX passes.
- Figures in the manuscript are present in `figures/` or `diagrams/` and render in the PDF.
- Section navigation, cross-references, main result tables, and figure placements were visually inspected from rendered PDF pages.

## Evidence

- Official-test values and the accompanying per-window, per-video, per-track, seed, macro, paired-comparison, and bootstrap CSVs are copied from the corrected v2 Phase 6B bundle.
- Result claims were checked against the canonical model summary and supporting CSV schemas. No predictions were regenerated.
- The paper distinguishes five-seed neural intervals from descriptive single-fit Ridge comparisons and from test-cluster bootstrap intervals.
- Ridge v1's coordinate mismatch and the normalized-coordinate correction are stated without describing the correction as test-driven tuning.
- CRAFT statements retain the development-only scope, numeric concept IDs, convergence/fidelity failures, and absence of semantic/human validation.

## Scope controls

No training, official-test inference, hyperparameter selection, raw-video download, edits to `paper/`, commit, or push was performed.
