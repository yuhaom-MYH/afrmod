# AFR Decomposition Experiment Protocol

Date: December 13, 2026

## 1. Research Question

Is Group Balancing Sufficient to Explain the Success of AFR?

## 2. Experimental Setup

- Dataset: Waterbirds
- Backbone: ImageNet-pretrained ResNet-50
- Training seeds: 0, 1, 2, 3, 4
- Stage 1 scheduler: Cosine
- Stage 1 epochs: 50
- Stage 2 epochs: 500
- Stage 2 optimizer: Full-batch SGD
- Learning rate: 0.01
- Momentum: 0.0
- Weight decay: 0.0
- Gradient clipping: 1.0
- Classifier initialization: Stage 1 ERM classifier
- Fixed 80/20 training split
- Reuse the verified embedding caches

## 3. Experimental Conditions

1. ERM: Stage 1 baseline.
2. Class Balance: AFR with gamma = 0.
3. AFR: Original AFR weighting.
4. W_G: Preserve AFR group mass, with uniform weights
   within each group.
5. W_H: Preserve Class Balance group mass and AFR
   within-group relative weights.
6. WGS: Shuffle AFR weights within each group.
7. Oracle: Assign equal mass to each of the four groups,
   uniformly within each group.

Oracle weight:
w_i = 0.25 / |G_g|

Group-level redistribution includes redistribution
between classes. Both group mass and class mass
must be recorded.

## 4. Primary Experiment

All Stage 2 conditions use exactly 500 epochs.

Hyperparameters are selected using AFR validation
WGA at epoch 500.

| Seed | Gamma | Lambda |
|------|-------|--------|
| 0    | 6.0   | 0.0    |
| 1    | 9.0   | 0.1    |
| 2    | 5.0   | 0.0    |
| 3    | 6.5   | 0.1    |
| 4    | 7.0   | 0.0    |

Applicable hyperparameters are shared across conditions.

## 5. Early Stopping Supplement

Use AFR hyperparameters selected by maximum
validation WGA across epochs 1 through 500.

| Seed | Gamma | Lambda |
|------|-------|--------|
| 0    | 6.0   | 0.0    |
| 1    | 9.0   | 0.1    |
| 2    | 4.5   | 0.0    |
| 3    | 9.0   | 0.1    |
| 4    | 7.0   | 0.0    |

Each Stage 2 condition selects its own epoch using
validation WGA.

Epoch ties: select the earliest epoch.
Hyperparameter ties: select the smallest gamma,
then the smallest lambda.

Test performance must never be used for selection.

## 6. WGS Permutations

- 10 permutations per training seed.
- Permutation index k = 0, ..., 9.
- perm_seed = 1000 * seed + k.
- Generate permutations independently within groups.
- Save the actual permutation indices.
- Preserve sample ordering across experiments.
- Reuse identical permutation indices across gamma,
  lambda, and evaluation protocols.
- Average permutations within each training seed
  before statistical comparisons.
- Report within-seed permutation variability.

## 7. Lambda Retuning Supplement

Search lambda in {0, 0.1, 0.2, 0.3, 0.4}
independently for each Stage 2 condition.

- Keep gamma fixed at the primary AFR-selected value
  for AFR, W_G, W_H, and WGS.
- Class Balance and Oracle do not depend on gamma.
- Select lambda using epoch-500 validation WGA.
- Break ties using the smallest lambda.
- For WGS, select lambda using mean validation WGA
  across the same 10 permutations.
- ERM is not retuned.

## 8. Gamma Sensitivity Analysis

Gamma values: {0, 2, 4, 6, 8, 10, 14, 20}.

- Keep lambda fixed at the primary AFR-selected value.
- Evaluate at epoch 500.
- Reuse existing AFR grid-search results when possible.
- Use the first five saved WGS permutations.
- Gamma = 0 must produce equivalent weights for
  AFR, Class Balance, W_G, W_H, and WGS.
- This equivalence does not include ERM or Oracle.

## 9. Statistical Analysis

Primary contrasts:

1. W_G - Class Balance
2. AFR - W_G
3. AFR - WGS

Secondary contrasts:

1. WGS - W_G
2. W_H - Class Balance
3. AFR - W_G - W_H + Class Balance

Use paired differences across the five training seeds.

- Sample standard deviation
- Two-sided 95% paired t confidence intervals
- Degrees of freedom: 4
- Practical equivalence margin: +/-2 percentage points
- No multiple-comparison correction for primary contrasts
- Report individual seed-level differences

Decision rules, applied in order:

1. Practical equivalence:
   The entire confidence interval is within [-2, +2] pp.

2. Evidence of a directional difference:
   The confidence interval excludes zero.
   Report the direction and magnitude separately.

3. Inconclusive:
   Neither criterion is satisfied.

Do not interpret an inconclusive result as equivalence.

If any primary contrast changes classification or
direction between the fixed-epoch and early-stopping
protocols, report the conclusion as non-robust.

## 10. Implementation Validation

Before running novel experimental conditions:

- Preserve the official AFR weight computation and dtype.
- Use float64 for custom weight decomposition.
- Verify nonnegative weights and unit total mass.
- Verify group-mass and within-group invariants.
- Verify WGS preserves the weight distribution and ESS.
- Verify identity permutations recover AFR.
- Verify gamma = 0 equivalence.
- Verify Oracle group mass equals 0.25.
- Verify deterministic results with identical settings.
- Use atol=1e-12 and rtol=0 for appropriate float64
  invariants; use dtype-appropriate tolerances after
  conversion to the training dtype.

The integrated AFR pipeline must reproduce the existing
seed-0 grid-search run with gamma=6.0 and lambda=0.0.

Expected epoch-500 results:

- Validation WGA: approximately 89.6996%
- Test WGA: approximately 89.9335%

Compare the complete validation and test WGA trajectories
across epochs 1 through 500.

If they differ, investigate the weight vector first.
Do not proceed to novel conditions until this check passes.

## 11. Logging and Reproducibility

Save:

- Complete per-epoch metrics
- Group-specific accuracies
- Group and class weight masses
- Global and per-group ESS
- Weight vectors and permutation indices
- Configuration and random seeds
- Git commit hash
- Runtime
- AI-assisted debugging and verification records

Exclude epoch 0 from validation-based model selection.

## 12. Protocol Status

This protocol is finalized before observing results
from the novel weighting conditions.

The original AFR reproduction and hyperparameter
search were completed before protocol finalization.

Any subsequent deviations must be documented.
