# Waterbirds: AFR Weight Decomposition

CSCI 567 Machine Learning — Final Project
University of Southern California

Contributor: Dai Fujimoto

## Research question

Does the effectiveness of Automatic Feature Reweighting (AFR)
primarily arise from group-level weight redistribution or
instance-specific weighting?

## Experimental conditions

- CB: Class-balanced weighting
- WG: Weighting by group
- WH: Weighting with within-group heterogeneity
- WGS: Weighting by group with shuffling
- Oracle: Group-balanced reference
- AFR: Original automatic feature reweighting
- WC: Weighting by class (exploratory)

## Experimental setup

- Dataset: Waterbirds
- Backbone: ImageNet-pretrained ResNet-50
- Training seeds: 0, 1, 2, 3, 4
- Data split seed: 21
- ERM/reweighting split: 80/20
- ERM training: 50 epochs
- Last-layer retraining: 500 epochs
- Hardware: NVIDIA A100 via Jetstream2

## Main results

| Condition | Mean test WGA (%) |
|---|---:|
| ERM | 66.36 |
| CB | 76.32 |
| WG | 85.04 |
| WH | 74.52 |
| WGS | 77.13 |
| Oracle | 81.71 |
| AFR | 86.24 |
| WC | 64.71 |

WG recovers most of AFR's observed improvement over CB.
However, practical equivalence between WG and AFR was
not established. The gamma sensitivity experiments also
show greater stability for WG at larger gamma values.

## Repository contents

- `afr_decomp/`: Weight decomposition implementation
- `train_decomp.py`: Main decomposition training
- `train_decomp_wc.py`: Exploratory class-level decomposition
- `run_cosine_grid.sh`: AFR reproduction grid search
- `run_gamma_sensitivity.sh`: Gamma sensitivity experiments
- `tests/`: Implementation tests
- `research_audit/scripts/`: Verification scripts
- `results/`: Exported experimental results
- `EXPERIMENT_PROTOCOL.md`: Experimental protocol
- `EXPERIMENT_PROTOCOL_ADDENDUM.md`: Additional protocol details

## Reproduction

See the experimental protocol documents and
README-upstream.md for training and dataset setup.

The original experiments were conducted on Jetstream2.
Environment-specific paths in the scripts may need adjustment
before running on another machine.

Datasets, model checkpoints, caches, and full training logs
are not included in this repository.

## Attribution

This implementation extends the official AFR repository:

https://github.com/AndPotap/afr

Qiu et al. Simple and Fast Group Robustness by Automatic
Feature Reweighting. ICML 2023.

The upstream license is preserved in LICENSE.
