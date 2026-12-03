# Runner implementation and development preflight

The implementation follows the committed `PLAN.md`. It reuses the frozen
train/validation partition and train-only statistics through
`read_prepared_development()`, which verifies the pickle prefix without
deserializing the GP6 test role. The preflight confirmed 214 train windows / 62
tracks and 41 validation windows / 11 tracks from videos 0001 and 0002.

The augmentation contract was checked before model execution: box reflection,
ego-flow reflection, pedestrian-flow reflection, directional component signs,
and the intersection T-right/T-left mapping are involutive. The observed shapes
were boxes `(15,4)`, speed `(60,1)`, ego flow `(60,64,2)`, pedestrian flow
`(60,9,2)`, target `(45,4)`, scene context `(5,)`, and observed occlusion
`(15,)`. The preflight did not call a model or deserialize test-role records.

Two runner defects discovered during review were corrected before any model
forward: train/validation IDs are derived from the loaded development samples
because the preparation metadata intentionally contains only digests; and an
existing evaluation lock is compared without its creation timestamp so a
post-crash resume cannot produce a false mismatch. The runner also records the
test-role load only after the lock and does not retry a pass with an existing
`test_started.json` marker.

The initial direct-script import check failed before data loading because Python
did not include the repository root on `sys.path`. The runner now adds the
repository root and `MTN/` explicitly. Syntax compilation and the corrected
development-only preflight passed. A development-only forward smoke then
checked both unaugmented and augmented batches for all five model families;
each returned finite `(2,45,4)` predictions, and the loader confirmed that the
test role remained undeserialized. No training or test inference has occurred
at this implementation checkpoint.

The finalizer reads only saved validation/test metrics, predictions, and
per-window CSVs. It performs no inference and creates the seed summaries,
paired intervals/tests, Holm correction, per-window wins, ensemble summaries,
gate rates, report, and integrity manifest.
