# Section-by-section comparison with the original PACE-Net draft

The revised manuscript was rebuilt from the original source supplied in `overleaf_project_v3_cleaned.zip`. The byte-preserved source scaffold is retained in `original_source/`; the revised editable Overleaf project is at the root of this directory. The nine-page comparative-study manuscript was not used as the base.

| Original section or feature | Treatment in this revision |
|---|---|
| Title, PACE-Net name, two-column style | Retained. The paper remains an expanded PACE-Net manuscript. |
| Abstract | Updated to summarize the completed full-input GP6 evidence, explicitly separate the annotation-only AO/Ridge extension, and scope CRAFT results to AO-3 development data. |
| Introduction and motivation | Original narrative and design contributions retained. Closing roadmap now points to completed results and flags the separate follow-up protocols. |
| Related Work and research-gap discussion | Original structure and published benchmark values retained. Added protocol-compatibility notes, targeted literature-review scope, and CRAFT/HIVE methodology references. |
| Proposed Method | Original equations, algorithms, model components, technical rationale, and architecture figures retained. Added an explicitly separate description of AO-1/AO-2/AO-3/AO-RIDGE and clarified the Phase 6B metric convention. |
| Experiments | The original ten-seed MTN/PACE-Net/ROUTE results, deterministic baselines, parameter counts, CPU timing, and published benchmark reference table are reported under the original GP6 protocol. Added separate Phase 5/6A/6B tables, neural seed values, paired intervals, macro summaries, per-video plot, bootstrap intervals, and the Ridge correction record. |
| Ablation Study | Original component inventory and planned contrasts retained. Added completed SAGE intervention, gate-collapse, gradient, differentiable-SAGE, CV-residual, and three-seed validation evidence. Outstanding ablations are listed explicitly. |
| Qualitative / explainability material | Added a distinct AO-3 CRAFT-inspired development analysis with rank-4 reconstruction, recursive decomposition, quantitative motion associations, Sobol estimates, fidelity outcomes, and provenance-labeled figures. Added a HIVE-style prospective protocol; no participant study is claimed. |
| Limitations and Conclusion | Updated to state the absence of a demonstrated original PACE-Net accuracy gain, preserve the separation between full-input and annotation-only studies, note metric differences and uncertainty limits, and identify incomplete studies. |
| Original bibliography and figures | Original BibTeX entries and architecture assets remain in the editable project; two new references and generated experiment figures are additive. |

## Additions and necessary factual corrections

- Replaced pending-results language where the corresponding experiments are complete and retained explicit incomplete status for unrun experiments.
- Kept original full-input PACE-Net results on the local GP6 split distinct from the annotation-only AO official-test study.
- Labeled C-MSE and CF-MSE conventions by protocol. Phase 6B uses squared Euclidean center distance, twice the coordinate-average convention used by the original GP6 and Phase 6A reports for identical residuals.
- Reported the exact Phase 6B Ridge implementation defect: v1 added a normalized residual to a raw-pixel CV forecast. The corrected path computes CV in normalized coordinates, adds the frozen residual, then inverse-normalizes once. The result changed from 3,986.643 to 2,889.718 px$^2$; membership, alpha, checkpoints, hashes, and neural predictions were unchanged. This was a protocol-restoring code correction, not test-driven tuning.
- Described AO-RIDGE as the lowest-error observed model only within the matched annotation-only Phase 6B comparison. No comparison to the published benchmark table is claimed.
- Corrected the full-input PACE-Net interpretation: its mean MSE did not improve over MTN, and the confirmatory paired interval includes zero. SATIE's parameter reduction is not presented as a compute reduction.
- Kept CRAFT concepts numeric and development-only; documented the failed C1 convergence gate and displacement-norm deletion-fidelity screen.
- Preserved the absence of official-test trajectory coordinates and of a human participant study.
