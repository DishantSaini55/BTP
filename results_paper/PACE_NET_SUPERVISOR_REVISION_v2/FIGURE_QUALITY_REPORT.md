# Figure quality report

## Scope and production

The final manuscript embeds all 24 referenced figures as vector PDFs, each with an editable SVG and PNG counterpart. The complete inventory, dimensions, resolution metadata and SHA-256 values are in FIGURE_ASSET_MANIFEST.csv.

- 23 PNG exports are tagged at 600 DPI.
- One preserved Phase 6D concept-intervention export is 900 x 650 pixels without DPI metadata; its original vector PDF and SVG are retained.
- Architecture diagrams and plots retain vector paths and editable text. Dataset photographs remain raster imagery embedded in vector containers.
- Editable sources are EDITABLE_ARCHITECTURE_FIGURES/build_figure_suite.py and EDITABLE_ARCHITECTURE_FIGURES/generate_supervisor_visualizations.py.

## Figure inventory

Architecture figures: overall PACE-Net (pace_overall_architecture), dual-stream encoder (module_encoder_layer), native context encoder (module_context_encoder), ROUTE alternative fusion (module_route_fusion), SAGE gate (module_sage_supervisor_v3), MASC memory (module_masc_supervisor_v2), SATIE (module_satie), and three-source decoder (module_decoder_attention). ROUTE remains an alternative fusion configuration rather than a sequential selected module.

The manuscript also contains a computed GP6 Farneback illustration; full-input E1 result and latency dashboards; Phase 6B result, per-video and latency figures; E1 and official coordinate-space examples; and the saved CRAFT workflow, parent profiles, recursion, associations, Sobol, intervention, fidelity and development-trajectory figures.

## Image provenance

- The architecture thumbnail is a genuine GP6 frame from gp_set_0006_vid_0003, frame 1429, track gp_6933.
- Five full-input E1 panels use real frames from gp_set_0006_vid_0003 and saved seed-20260928 predictions. Rules and IDs are in QUALITATIVE_SAMPLE_MANIFEST.csv. Outcome-ranked examples are identified as illustrative rather than representative.
- Farneback flow is computed for adjacent local frames 1398 and 1399, track gp_6935, using the saved local configuration. It is an illustration, not a model input or attribution map.
- Five selected Phase 6B windows are coordinate-only. Official videos were unavailable locally and were not accessed. The maximum absolute per-window MSE discrepancy was 0.0000611 px^2 against the fixed 0.02 px^2 tolerance.

DATASET_IMAGE_PROVENANCE.csv records dataset, video, frame, track, image and annotation sources, and figure. QUALITATIVE_SAMPLE_MANIFEST.csv records E1 selection rules; OFFICIAL_QUALITATIVE_SAMPLE_MANIFEST.csv records official coordinate examples.

## Printed-size review

The final PDF was inspected as a page contact sheet and at full page size for the architecture, flow, SAGE/MASC modules, result plots, E1 qualitative figure, official coordinate figure and CRAFT pages. The corrected SAGE diagram has no clipped labels. E1 examples use a larger two-column arrangement with the fifth case centered.

There are no missing graphics, undefined citations or undefined cross-references. The LaTeX log has four small overfull-box warnings in existing equation/table material, not in figure labels. The compact one-column CRAFT charts should receive a printer-proof check if rescaled to a different venue template.
