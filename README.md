# afrmod

**CSCI 567 final project** · MultiNLI label randomization

How much worst-group accuracy can last-layer retraining recover after BERT is fine-tuned on shuffled labels? We compare [Automatic Feature Reweighting (AFR)](https://proceedings.mlr.press/v202/qiu23c.html) with two label-randomization experiments using the same four training seeds.

**[View the notebook](CSCI567_MultiNLI_A100.ipynb)** · **[Open in Google Colab](https://colab.research.google.com/github/yuhaom-MYH/afrmod/blob/main/CSCI567_MultiNLI_A100.ipynb)**

## Results

Test accuracy at the end of **three BERT epochs**. Each entry gives the mean percentage ± sample standard deviation in percentage points across seeds 0, 1, 2 and 3.

| Setting | BERT labels | Last-layer labels | Overall accuracy | Worst-group accuracy |
| --- | --- | --- | ---: | ---: |
| Clean ERM | True | No refit | 82.19 ± 0.23 | 64.13 ± 0.37 |
| Clean AFR | True | True | 81.35 ± 0.25 | 72.58 ± 1.84 |
| Shuffled ERM | Shuffled | No refit | 31.65 ± 1.41 | 17.94 ± 9.17 |
| E1 | Shuffled | True | 33.23 ± 0.94 | 30.75 ± 1.33 |
| E2 | Shuffled | Independently shuffled | 33.52 ± 1.43 | 30.78 ± 1.47 |

With clean labels, AFR raised mean worst-group accuracy by **8.45 percentage points**. With shuffled BERT labels, the two refits differed by only **0.03 points** in mean worst-group accuracy. Both used the same shuffled BERT checkpoint for each seed and epoch.

Overall accuracy counts correct predictions across all 123,712 test examples. Worst-group accuracy (WGA) is the lowest accuracy among six groups formed by crossing the true class with the presence of negation in the hypothesis. We compute the minimum separately for each seed before averaging. Validation and test labels stay unchanged.

## Run the experiment

1. Open the notebook in Colab. If the direct link requires GitHub access, download the notebook from this repository and choose **File → Upload notebook** in Colab.
2. Under **Runtime → Change runtime type**, select an **A100 GPU** and enable **High-RAM**. The notebook checks for an A100 before training. Allow about 10.5 GB for 24 BERT checkpoints, plus additional Drive space for temporary optimizer state and results.
3. Choose **Runtime → Run all** and authorize Google Drive. Run the cells in order so the notebook writes its six embedded Python scripts in the correct directory. It downloads and verifies the MultiNLI features, split metadata and pretrained BERT weights.
4. Find the outputs in `My Drive/CSCI567_AFR/MultiNLI_A100_v1/`. The final verification checks 24 BERT checkpoints and 36 last-layer refits. The archive `MultiNLI_tables_and_curves.zip` contains the per-seed scores, summaries, paired differences, plots and validation logs.

To resume after a disconnect, choose **Run all** with the same Drive folder. Keep one active writer per folder. For an independent run, change the project folder name in the first code cell before starting.

## Experimental setup

- **Stage 1.** For each seed, split 206,175 training examples into 164,940 for BERT and 41,235 for AFR. Fine-tune pretrained `bert-base-uncased` for three epochs with AdamW, batch size 32, mixed precision and linear decay from a learning rate of `2e-5`.
- **Stage 2.** After each epoch, freeze BERT and fit a residual linear classifier on the held-out training subset. Search 10 weighting strengths and 26 regularization values with 200 SGD updates per trial. Select by validation WGA before scoring the test set.
- **Randomization.** The training and split seeds are 0–3. The Stage 1 label permutation uses `56700 + seed` and the E2 last-layer permutation uses `86700 + seed`. Each shuffle preserves class counts and stays fixed across epochs. The AFR search uses seed 0.
- **Label codes.** The report uses 0 = entailment, 1 = neutral and 2 = contradiction. The [AFR data loader](https://github.com/AndPotap/afr/blob/b34b6cd17cf920cd34a298c7801ca76a7b9db613/gdro_fork/data/multinli_dataset.py) uses 0 = contradiction, 1 = entailment and 2 = neutral. In both conventions, 0 means no negation and 1 means negation for the group attribute.

The recorded run used PyTorch 2.14.1+cu130, Transformers 4.53.3 and NumPy 2.4.6. Colab supplies PyTorch and NumPy, so later runtime versions may produce slightly different scores.

## Attribution

This notebook adapts [AndPotap/afr at commit b34b6cd](https://github.com/AndPotap/afr/tree/b34b6cd17cf920cd34a298c7801ca76a7b9db613), the implementation of *Simple and Fast Group Robustness by Automatic Feature Reweighting* by Qiu et al. (ICML 2023). The adaptation adds paired label shuffling, per-epoch checkpoints, compact data loading and parallel, numerically stabilized last-layer fits. It records both the original selection rule, which allows zero updates, and a rule requiring at least one update. Both selected the same trial and update for all 36 refits.

The upstream [Apache 2.0 license](LICENSE-AFR) is included.
