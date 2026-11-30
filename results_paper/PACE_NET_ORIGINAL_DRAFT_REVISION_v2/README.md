# PACE-Net original-draft revision v2

This is a figure-focused iteration of the revised PACE-Net manuscript. It preserves the original research identity and scientific content while replacing or adding publication-ready figures based on the implemented architecture and saved experimental artifacts. The earlier v1 directory and package remain preserved.

## Files

- `main.tex`, `sections/`, `references.bib`: editable manuscript source.
- `FINAL_RESEARCH_PAPER.pdf`: compiled 20-page manuscript with the v2 figures.
- `figures/`: paper-ready vector PDF, editable SVG, and 300-dpi PNG outputs; real GP6 frame crops used in the examples are in `figures/dataset_frames/`.
- `figures_src/build_figure_suite.py`: editable Matplotlib source for the redesigned figure suite. It reads saved experiment artifacts; it does not run model inference or training.
- `reports/FIGURE_MANIFEST_v2.csv`: figure sources and qualitative sample provenance.
- `supporting_data/`: preserved experiment evidence and source reports used by the manuscript.
- `PACE_NET_ORIGINAL_DRAFT_REVISION_v2_OVERLEAF.zip`: portable source and figure package.
- `SECTION_BY_SECTION_COMPARISON.md`, `SUPERVISOR_REQUIREMENTS_STATUS.md`: manuscript mapping and requirement status carried forward from v1.

## Figures

The manuscript contains 11 figure placements: the full PACE-Net architecture; six module diagrams (encoder layer, native context encoder, ROUTE fusion, SAGE/MASC, SATIE, and decoder attention); the three-metric E1 result comparison; the Phase 6B per-video plot; the four-panel qualitative prediction figure; and the exploratory CRAFT-inspired summary. Captions distinguish E1 from Phase 6B, identify alternative fusion paths, and retain limitations on selected qualitative examples and exploratory explainability.

The qualitative panels use four real RGB frames from GP6 video `gp_set_0006_vid_0003`, aligned with frozen E1 seed 20260928 prediction arrays. Three examples are outcome-selected and the fourth is random; the panels state that selection and are not population-representative. RGB is illustrative context and is not a PACE-Net input. No internet images were used.

## Rebuilding

Run `pdflatex -interaction=nonstopmode -halt-on-error main.tex` twice from this directory. The figure suite can be regenerated with `python figures_src/build_figure_suite.py` in the project environment. The supplied compiled PDF and figures were built from saved artifacts; no model training, inference, official-test tuning, or participant study was performed for this figure revision.
