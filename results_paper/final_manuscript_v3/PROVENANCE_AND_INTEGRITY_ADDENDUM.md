# v3 provenance and integrity note

This package is a presentation and writing revision of the completed research manuscript. Scientific claims and numerical tables were transcribed from the corrected Phase 6B v2 results and the saved Phase 6D CRAFT Stage 3 report already present in the project. The canonical official-test CSVs are copied unchanged into `supporting_data/`. The source ZIP/PDF supplied by the user was consulted as a style reference only; its earlier PACE-Net proposal was not used as evidence for the current model.

The PDF was built from `main.tex` and `sections/` with pdfLaTeX, BibTeX, and a final pdfLaTeX pass. The Overleaf archive contains the editable source, figures, diagram source files, bibliography, and copied supporting data. `PROVENANCE_AND_INTEGRITY_MANIFEST_v3.csv` records SHA-256 hashes for the release PDF, Overleaf archive, manuscript sources, figures, diagrams, and supporting CSVs. The manifest does not hash itself.

No training, inference, official-test reprocessing, tuning, data download, or model selection was performed for this manuscript revision. The historical v1/v2 manuscripts and the user's original ZIP/PDF remain untouched.
