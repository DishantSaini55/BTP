# Runner implementation note

This note records a narrow execution-safety correction made after development
split preparation and before any model training or held-out inference.

- The frozen design is `PREREGISTRATION.md`; its SHA256 is
  `ac01d0952112c072ce8549d66813f6dbee244550f2096496ed2f4f02619e3369`.
- Split preparation used runner SHA256
  `1fd3e33444dc8e76b9128626b05121c51f19f5cce48d3209bd942990cc763d56`.
  It deserialized only the train and validation roles and saved the train-only
  partition statistics. No model training or test-role deserialization had
  started.
- Code review found that a process interruption after saving the epoch that
  first reached the unchanged early-stopping patience could resume with an
  extra epoch. The runner now skips the training loop when the saved
  `stale_epochs` already meets the frozen patience, and finalizes from the
  saved validation-selected best state. This changes neither the model,
  optimizer, data partition, validation criterion, hyperparameters, nor
  stopping rule.
- Corrected runner SHA256 before training:
  `09193d7cebaca50b9243bb7d7a17def48ca96113cbbf779d462c01963c288dc2`.
- Preparation contains 214 training windows (62 tracks) and 41 validation
  windows (11 tracks), with both roles spanning GP6 videos 0001 and 0002.
  Track groups are disjoint. Video 0003 was not deserialized.

This is an implementation correction before execution, not a change to the
preregistered experiment. No model run, test evaluation, or result-dependent
choice had occurred when it was made.
