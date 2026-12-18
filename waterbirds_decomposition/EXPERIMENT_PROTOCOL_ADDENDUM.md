# AFR Experiment Protocol Addendum

Date: December 13, 2026
Original protocol commit: f9e1282

These clarifications were made after implementation
review and before observing any novel experimental
results.

## 1. Numerical Precision

- Preserve the original AFR training weights
  without additional normalization.
- Compute Class Balance through the official
  AFR pipeline with gamma = 0.
- Perform custom weight decomposition in float64
  without renormalizing the source weights.
- Use atol=1e-12 and rtol=0 for appropriate
  float64 relational invariants.
- Use atol=1e-6 for absolute unit-mass checks
  on weights derived from float32.
- Use atol=1e-12 for absolute unit-mass checks
  on weights constructed entirely in float64.
- Convert custom weights to the original
  training dtype and device.
- Do not renormalize after dtype conversion.
- At gamma=0, require exact equality where
  applicable and allow dtype-appropriate
  rounding tolerance otherwise.

## 2. Permutation Reproducibility

- Save actual permutation indices.
- Associate permutations with label, group,
  and embedding-cache fingerprints.
- Reject mismatched fingerprints.
- Record the PyTorch version.
- Use local random generators.

## 3. Treatment Strength

Record total variation distance between:

- AFR and W_G
- AFR and WGS, for each permutation
- W_G and Class Balance

Normalize copies only when computing TV distance.
Do not modify training weights.

Record global and per-group ESS, together with
per-group ESS divided by group size.

Use these diagnostics to assess whether each
intervention meaningfully changes the weights.

## 4. Statistical Decision Rules

For each paired 95% confidence interval,
report two independent flags:

- Directional difference: CI excludes zero.
- Practical equivalence: CI is entirely within
  [-2, +2] percentage points.

Both flags may be true simultaneously.

If neither criterion is satisfied, report
the result as inconclusive.

Do not interpret a nonsignificant difference
as evidence of equivalence.

Compare both flags between fixed-epoch and
early-stopping protocols.

A sign change alone is not evidence of
non-robustness when neither protocol establishes
a directional difference.

## 5. Early-Stopping WGS Evaluation

Select the earliest maximum-validation-WGA epoch
independently for each permutation.

Average the selected test WGA across permutations
within each training seed before paired analysis.

## 6. Integration Acceptance Criterion

For seed=0, gamma=6.0, lambda=0.0:

- Verify equality of official AFR training weights.
- Require exact equality of validation and test
  WGA trajectories across all 500 epochs.

Do not launch novel experiments until the
integration acceptance criterion passes.

## 7. Scope

The research question, experimental conditions,
hyperparameter tables, training seeds, and
primary contrasts remain unchanged.

No novel experimental results were observed
before these clarifications.
