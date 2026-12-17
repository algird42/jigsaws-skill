# Leak-free baseline for skill assessment from kinematics

Can simple per-trial kinematic features predict surgical skill for a surgeon the model has never seen, and how much better does the same model look when the surgeon is not held out?

## Interpretation

1. **The scheme matters more than the model.** On Suturing, moving from LOSO to LOUO drops Spearman rho from 0.65 to 0.16 (Ridge) and from 0.70 to 0.24 (gradient boosting), and level balanced accuracy from 0.95 to 0.44. The gap in level accuracy is clear (+0.51 [+0.23, +0.68]); the Suturing gaps in rho have intervals that include zero, because there are only 8 surgeons.
2. **Under LOUO, Suturing models do not reliably beat the trivial baseline.** MAE improves on predicting the training mean by 0.14 (Ridge) and 0.52 (gradient boosting) GRS points, and both intervals include zero. The same holds for Needle Passing, where Ridge is nominally worse than the baseline.
3. **Knot Tying is the exception.** Both regressors beat the baseline on unseen surgeons (MAE lower by about 1.5 points, intervals exclude zero, rho 0.53 to 0.59), and level classification reaches 0.67 balanced accuracy, although only 2 of 10 intermediate trials are recognised. The duration-only Ridge below has lower full-GRS MAE than either 19-feature model on this task.
4. **Near-perfect level classification under LOSO cannot be taken as evidence of skill recognition.** Each surgeon has a single self-proclaimed level, so recognising the surgeon is enough to get the level right. Under LOUO, no expert Suturing trial is classified as expert.
5. **The level label and the GRS disagree.** In Suturing, the two self-proclaimed experts have mean GRS 13.8 and 18.8, below both intermediates (23.8 and 26.4), so level should not be read as ground-truth skill. With 7 to 8 surgeons per task, and only two experts and two intermediates, all intervals are rough.

## Setup

| Task | Surgeons | Trials |
| --- | --- | --- |
| Suturing (primary) | 8 | 39 |
| Knot_Tying | 8 | 36 |
| Needle_Passing | 7 (no rated trials from surgeon G) | 28 |

- **Features:** 19 per trial, from the slave-side tools only: duration; per tool path length, speed mean and SD, log dimensionless jerk, idle fraction (below 5 mm/s), gripper angle mean, SD and mean rate; correlation of left and right speed; fraction of time both tools are idle. All constants were fixed before any model was fitted.
- **Cleaning:** exactly frozen frames at the start and end of a recording are trimmed (up to 41% of one file), and single-frame position jumps that the recorded velocity does not show are removed (21 tool tracks, one frame each).
- **LOUO:** each fold holds out one surgeon. **LOSO:** fold k holds out trial number k of every surgeon, so the same surgeons are in train and test.
- **Tuning:** nested CV. The inner loop is always LOUO over the surgeons in the outer training set, scored on pooled predictions. Scaling is refitted in every fold.
- **Intervals:** 95% percentile bootstrap over surgeons, 2000 resamples, fixed seed. Predictions are held fixed, so the variability from refitting the models is not included. Differences are paired on the same resamples. No correction for multiple comparisons.

## Reading the baselines

- **Spearman rho of the mean baseline is an artefact.** Holding out a high-scoring surgeon lowers the training mean, so the baseline's predictions are negatively correlated with the truth by construction. Its rho is not a meaningful reference, so compare with zero, or use MAE. The same effect pulls the LOUO rho of strongly shrunken models downwards.
- **The majority baseline scores 0.00 for Needle Passing under LOUO** for a similar reason: novices are only just the largest class, so holding out a novice surgeon makes another class the majority. The useful reference for balanced accuracy is chance, 0.33; logistic regression is at 0.31 there.
- Level metrics average over the classes present in the (re)sample, because some bootstrap resamples contain no expert or no intermediate.

## Results

Values are point estimate [95% CI]. Higher is better except for MAE (GRS points; the GRS total ranges from 6 to 30).

### GRS total (regression)

| Task | Model | Scheme | Spearman rho | MAE |
| --- | --- | --- | --- | --- |
| Suturing | Baseline (train mean) | LOUO | -0.78 [-0.87, -0.42] | 4.71 [3.05, 6.34] |
| Suturing | Baseline (train mean) | LOSO | -0.18 [-0.41, -0.01] | 4.35 [2.98, 5.66] |
| Suturing | Ridge | LOUO | 0.16 [-0.21, 0.56] | 4.57 [3.15, 6.13] |
| Suturing | Ridge | LOSO | 0.65 [0.23, 0.80] | 3.46 [2.74, 4.14] |
| Suturing | Gradient boosting | LOUO | 0.24 [-0.26, 0.67] | 4.20 [2.77, 5.73] |
| Suturing | Gradient boosting | LOSO | 0.70 [0.29, 0.84] | 2.96 [2.10, 3.78] |
| Knot_Tying | Baseline (train mean) | LOUO | -0.86 [-0.90, -0.59] | 5.10 [3.96, 6.21] |
| Knot_Tying | Baseline (train mean) | LOSO | -0.16 [-0.38, 0.07] | 4.66 [3.84, 5.52] |
| Knot_Tying | Ridge | LOUO | 0.59 [0.21, 0.78] | 3.58 [2.96, 4.15] |
| Knot_Tying | Ridge | LOSO | 0.80 [0.51, 0.86] | 2.57 [2.20, 2.93] |
| Knot_Tying | Gradient boosting | LOUO | 0.53 [0.13, 0.73] | 3.53 [2.87, 4.38] |
| Knot_Tying | Gradient boosting | LOSO | 0.73 [0.37, 0.84] | 2.69 [2.07, 3.44] |
| Needle_Passing | Baseline (train mean) | LOUO | -0.79 [-0.88, -0.41] | 4.41 [3.29, 5.56] |
| Needle_Passing | Baseline (train mean) | LOSO | -0.41 [-0.59, -0.36] | 4.22 [3.31, 5.22] |
| Needle_Passing | Ridge | LOUO | -0.26 [-0.50, 0.33] | 5.18 [3.93, 6.86] |
| Needle_Passing | Ridge | LOSO | 0.62 [0.12, 0.81] | 3.26 [2.31, 4.48] |
| Needle_Passing | Gradient boosting | LOUO | 0.22 [-0.26, 0.66] | 3.79 [2.53, 5.14] |
| Needle_Passing | Gradient boosting | LOSO | 0.47 [-0.05, 0.85] | 3.44 [2.32, 4.85] |

### GRS total, paired differences

| Task | Model | Comparison | Spearman rho | MAE |
| --- | --- | --- | --- | --- |
| Suturing | Ridge | LOSO - LOUO | +0.49 [-0.06, +0.85] | -1.12 [-2.38, -0.13] |
| Suturing | Gradient boosting | LOSO - LOUO | +0.46 [-0.19, +0.85] | -1.23 [-2.88, +0.25] |
| Suturing | Ridge | model - baseline (LOUO) | +0.94 [+0.50, +1.36] | -0.14 [-1.42, +1.10] |
| Suturing | Ridge | model - baseline (LOSO) | +0.83 [+0.48, +1.04] | -0.89 [-1.97, -0.04] |
| Suturing | Gradient boosting | model - baseline (LOUO) | +1.01 [+0.36, +1.42] | -0.52 [-1.59, +0.52] |
| Suturing | Gradient boosting | model - baseline (LOSO) | +0.88 [+0.47, +1.11] | -1.39 [-2.81, -0.13] |
| Knot_Tying | Ridge | LOSO - LOUO | +0.22 [+0.04, +0.36] | -1.01 [-1.29, -0.72] |
| Knot_Tying | Gradient boosting | LOSO - LOUO | +0.20 [-0.02, +0.37] | -0.84 [-1.33, -0.30] |
| Knot_Tying | Ridge | model - baseline (LOUO) | +1.44 [+0.86, +1.62] | -1.52 [-2.24, -0.85] |
| Knot_Tying | Ridge | model - baseline (LOSO) | +0.96 [+0.66, +1.12] | -2.10 [-2.78, -1.47] |
| Knot_Tying | Gradient boosting | model - baseline (LOUO) | +1.39 [+0.79, +1.59] | -1.57 [-2.83, -0.29] |
| Knot_Tying | Gradient boosting | model - baseline (LOSO) | +0.89 [+0.57, +1.03] | -1.98 [-3.16, -0.93] |
| Needle_Passing | Ridge | LOSO - LOUO | +0.88 [+0.08, +1.10] | -1.92 [-2.93, -0.97] |
| Needle_Passing | Gradient boosting | LOSO - LOUO | +0.25 [-0.06, +0.49] | -0.35 [-0.76, +0.02] |
| Needle_Passing | Ridge | model - baseline (LOUO) | +0.53 [+0.22, +0.95] | +0.77 [-0.15, +2.14] |
| Needle_Passing | Ridge | model - baseline (LOSO) | +1.03 [+0.58, +1.29] | -0.96 [-1.53, -0.24] |
| Needle_Passing | Gradient boosting | model - baseline (LOUO) | +1.00 [+0.32, +1.48] | -0.62 [-1.43, +0.21] |
| Needle_Passing | Gradient boosting | model - baseline (LOSO) | +0.88 [+0.38, +1.30] | -0.78 [-1.34, -0.11] |

### Level E/I/N (classification)

| Task | Model | Scheme | Balanced accuracy | Macro-F1 |
| --- | --- | --- | --- | --- |
| Suturing | Baseline (majority class) | LOUO | 0.33 [0.33, 0.50] | 0.22 [0.07, 0.46] |
| Suturing | Baseline (majority class) | LOSO | 0.33 [0.33, 0.50] | 0.22 [0.07, 0.46] |
| Suturing | Logistic regression | LOUO | 0.44 [0.28, 0.74] | 0.40 [0.23, 0.77] |
| Suturing | Logistic regression | LOSO | 0.95 [0.88, 1.00] | 0.95 [0.86, 1.00] |
| Knot_Tying | Baseline (majority class) | LOUO | 0.33 [0.33, 0.50] | 0.21 [0.06, 0.46] |
| Knot_Tying | Baseline (majority class) | LOSO | 0.33 [0.33, 0.50] | 0.21 [0.06, 0.46] |
| Knot_Tying | Logistic regression | LOUO | 0.67 [0.60, 0.95] | 0.63 [0.48, 0.94] |
| Knot_Tying | Logistic regression | LOSO | 0.87 [0.70, 1.00] | 0.88 [0.63, 1.00] |
| Needle_Passing | Baseline (majority class) | LOUO | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Needle_Passing | Baseline (majority class) | LOSO | 0.28 [0.22, 0.44] | 0.20 [0.08, 0.40] |
| Needle_Passing | Logistic regression | LOUO | 0.31 [0.11, 0.67] | 0.29 [0.10, 0.67] |
| Needle_Passing | Logistic regression | LOSO | 0.67 [0.54, 0.93] | 0.63 [0.47, 0.95] |

### Level, paired differences

| Task | Model | Comparison | Balanced accuracy | Macro-F1 |
| --- | --- | --- | --- | --- |
| Suturing | Logistic regression | LOSO - LOUO | +0.51 [+0.23, +0.68] | +0.55 [+0.21, +0.71] |
| Suturing | Logistic regression | model - baseline (LOUO) | +0.11 [-0.22, +0.30] | +0.18 [-0.09, +0.41] |
| Suturing | Logistic regression | model - baseline (LOSO) | +0.62 [+0.39, +0.67] | +0.73 [+0.47, +0.85] |
| Knot_Tying | Logistic regression | LOSO - LOUO | +0.20 [+0.00, +0.40] | +0.25 [+0.00, +0.43] |
| Knot_Tying | Logistic regression | model - baseline (LOUO) | +0.33 [+0.10, +0.45] | +0.43 [+0.21, +0.58] |
| Knot_Tying | Logistic regression | model - baseline (LOSO) | +0.53 [+0.18, +0.67] | +0.67 [+0.32, +0.85] |
| Needle_Passing | Logistic regression | LOSO - LOUO | +0.36 [+0.12, +0.52] | +0.34 [+0.16, +0.52] |
| Needle_Passing | Logistic regression | model - baseline (LOUO) | +0.31 [+0.11, +0.67] | +0.29 [+0.10, +0.67] |
| Needle_Passing | Logistic regression | model - baseline (LOSO) | +0.39 [+0.12, +0.57] | +0.43 [+0.15, +0.66] |

### Suturing, LOUO errors per surgeon

| Surgeon | Level | Trials | Mean GRS | Baseline (train mean): MAE | Baseline (train mean): bias | Ridge: MAE | Ridge: bias | Gradient boosting: MAE | Gradient boosting: bias | Level accuracy (LR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | N | 5 | 13.20 | 6.80 | 6.80 | 4.49 | 4.49 | 5.44 | 5.31 | 0.40 |
| C | I | 5 | 23.80 | 5.94 | -5.36 | 6.36 | -3.39 | 3.78 | -0.42 | 1.00 |
| D | E | 5 | 13.80 | 6.11 | 6.11 | 9.10 | 9.10 | 8.44 | 8.44 | 0.00 |
| E | E | 5 | 18.80 | 0.71 | 0.38 | 1.81 | -1.81 | 1.05 | -0.83 | 0.00 |
| F | I | 5 | 26.40 | 8.34 | -8.34 | 5.05 | -5.05 | 5.40 | -5.40 | 0.40 |
| G | N | 5 | 17.60 | 3.87 | 1.75 | 3.08 | 3.08 | 3.18 | 0.58 | 1.00 |
| H | N | 4 | 19.75 | 3.25 | -0.69 | 3.65 | -2.36 | 4.06 | -1.95 | 0.50 |
| I | N | 5 | 19.80 | 2.41 | -0.77 | 2.86 | 1.95 | 2.19 | -1.10 | 0.60 |

Bias is the mean of prediction minus truth. Both regressors overrate surgeon D most (fast, self-proclaimed expert, low GRS) and underrate surgeon F, who has the highest GRS.

## Knot Tying duration ablation

Both models use Ridge with fold-local standardisation and the same alpha grid. One uses duration alone, and the other uses duration plus the 18 remaining robot-side kinematic summaries. Outer LOUO holds out each surgeon in turn across 36 trials from eight surgeons. Inner LOUO selects alpha by pooled MAE separately for each model and target. The five-item target subtracts the recorded *Time and motion* score from the full GRS.

MAE is measured in points on each target's own scale. Δ MAE is the 19-feature model's error minus the duration-only model's error. Negative values favour adding kinematics. The paired percentile intervals use 2,000 surgeon bootstrap resamples of fixed out-of-fold predictions.

| Target | Duration MAE | Duration + kinematics MAE | Δ MAE [95% interval] |
| --- | ---: | ---: | ---: |
| Full GRS | 3.319 | 3.576 | +0.257 [-0.20, +0.65] |
| GRS without Time and motion | 2.847 | 2.843 | -0.004 [-0.38, +0.40] |

Adding kinematic summaries increased pooled MAE by 0.257 points on full GRS and reduced it by 0.004 points on the five-item target. Both intervals span zero. After removing *Time and motion*, the effects still vary across held-out surgeons and the aggregate comparison provides little evidence of a benefit from the additional features.

<details>
<summary>Paired differences by held-out surgeon</summary>

| Target | Surgeon | Trials | Δ MAE |
| --- | --- | ---: | ---: |
| Full GRS | B | 4 | -1.21 |
| Full GRS | C | 5 | +0.79 |
| Full GRS | D | 5 | +0.17 |
| Full GRS | E | 5 | -0.19 |
| Full GRS | F | 5 | +0.49 |
| Full GRS | G | 5 | +0.19 |
| Full GRS | H | 3 | +0.79 |
| Full GRS | I | 4 | +1.11 |
| GRS without Time and motion | B | 4 | -1.04 |
| GRS without Time and motion | C | 5 | -0.04 |
| GRS without Time and motion | D | 5 | -0.03 |
| GRS without Time and motion | E | 5 | -0.05 |
| GRS without Time and motion | F | 5 | +0.37 |
| GRS without Time and motion | G | 5 | -0.69 |
| GRS without Time and motion | H | 3 | +1.07 |
| GRS without Time and motion | I | 4 | +0.76 |

</details>

## Knot Tying MiniRocket

This experiment uses the same 36 trials, eight outer LOUO folds, GRS targets and MAE as the duration ablation. The duration-only Ridge is refitted in the MiniRocket environment for a like-for-like comparison.

[MiniRocket](https://arxiv.org/abs/2012.08791) uses eight robot-side channels: the x, y and z positions and gripper angle of each tool. The input is trimmed and position jumps are removed using the baseline rules. Each trial is interpolated to 256 points over its own relative time. The model receives no explicit duration feature. The [aeon implementation](https://www.aeon-toolkit.org/en/v1.6.0/api_reference/auto_generated/aeon.transformations.collection.convolution_based.MiniRocket.html) uses 1,008 convolution features and seed 0. MiniRocket thresholds and feature scaling are fit on the training data within every inner and outer fold. Ridge uses the same alpha grid as the duration model, with alpha selected by inner LOUO MAE for each target.

Δ MAE is MiniRocket + Ridge minus duration-only Ridge. Intervals use the same paired surgeon bootstrap of fixed out-of-fold predictions as above.

| Target | Duration MAE | MiniRocket + Ridge MAE | Δ MAE [95% interval] |
| --- | ---: | ---: | ---: |
| Full GRS | 3.319 | 3.550 | +0.231 [-0.61, +1.13] |
| GRS without Time and motion | 2.847 | 3.209 | +0.362 [-0.34, +1.12] |

Duration-only Ridge has lower pooled MAE on both targets. MiniRocket improves MAE for four of eight held-out surgeons on full GRS and three of eight on the five-item target. Both intervals span zero. This comparison provides little evidence that the relative-time representation improves generalisation to unseen surgeons.

<details>
<summary>Paired MiniRocket differences by held-out surgeon</summary>

| Target | Surgeon | Trials | Δ MAE |
| --- | --- | ---: | ---: |
| Full GRS | B | 4 | +0.40 |
| Full GRS | C | 5 | +1.00 |
| Full GRS | D | 5 | -0.37 |
| Full GRS | E | 5 | -1.75 |
| Full GRS | F | 5 | +1.49 |
| Full GRS | G | 5 | -0.90 |
| Full GRS | H | 3 | -0.10 |
| Full GRS | I | 4 | +2.42 |
| GRS without Time and motion | B | 4 | +0.73 |
| GRS without Time and motion | C | 5 | +0.86 |
| GRS without Time and motion | D | 5 | -0.09 |
| GRS without Time and motion | E | 5 | -1.24 |
| GRS without Time and motion | F | 5 | +1.44 |
| GRS without Time and motion | G | 5 | -0.71 |
| GRS without Time and motion | H | 3 | +0.02 |
| GRS without Time and motion | I | 4 | +2.19 |

</details>

## Reproduce

```bash
python scripts/run_baseline.py
```

The script writes predictions, metrics and these tables to `outputs/` (not committed).

To reproduce the duration ablation:

```bash
python scripts/run_knot_tying.py
```

To reproduce the MiniRocket comparison, install its dependencies in a dedicated Python 3.13 environment. The aeon version used here requires a different NumPy, pandas, SciPy and scikit-learn stack from `requirements.txt`.

```bash
python3.13 -m venv /tmp/jigsaws-minirocket-env
/tmp/jigsaws-minirocket-env/bin/python -m pip install -r requirements-minirocket.txt
OPENBLAS_NUM_THREADS=1 /tmp/jigsaws-minirocket-env/bin/python scripts/run_knot_tying.py --minirocket
```
