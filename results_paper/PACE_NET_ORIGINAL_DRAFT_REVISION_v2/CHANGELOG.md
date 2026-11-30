# Change log

## v2 - figure-focused revision

- Redesigned the full PACE-Net input and prediction-flow architecture using the actual model branches and tensor dimensions.
- Replaced the module diagrams for the dual-stream encoder layer, native context encoder, ROUTE, SAGE/MASC, SATIE, and three-source decoder attention; improved their width and resolved diagram annotation overlap.
- Added a three-metric E1 comparison, the Phase 6B per-video summary, four real-frame qualitative predictions from saved E1 outputs, and one limitation-aware CRAFT-inspired summary figure.
- Added editable SVGs, Matplotlib source, paper-ready PDFs and 300-dpi PNGs, figure provenance manifest, and a compiled v2 manuscript.
- Kept sample selection, RGB input, official-test scope, and exploratory CRAFT limitations explicit in captions and figure content.
- Generated plots from saved outputs only; no model inference, training, hyperparameter selection, official-test tuning, or edits to `paper/` were performed.

## v1 - original PACE-Net manuscript revision

- Preserved the prior original-draft manuscript revision and its source package. This v2 work was saved separately.
