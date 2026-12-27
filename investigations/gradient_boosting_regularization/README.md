# Does regularization improve Gradient Boosting on unseen travel groups?

**Increasing the minimum leaf size from 1 to 10 gave the highest mean accuracy on both split methods.** It reduced the grouped training gap by 1.26 percentage points and improved grouped validation accuracy by 0.38 points over v1. Ordinary accuracy changed by only +0.02 points. Keep v2 as the public-score baseline. The larger-leaf model is a candidate for further testing, with a grouped lead over v2 in only three of five repetitions.

| Model | Ordinary accuracy | Ordinary gap (pp) | Grouped accuracy | Grouped gap (pp) |
| --- | ---: | ---: | ---: | ---: |
| v1 Gradient Boosting | 84.02% | 7.05 | 82.22% | 8.98 |
| v2 Logistic Regression | 82.58% | 0.69 | 82.29% | 1.03 |
| Depth 2 | 83.12% | 3.24 | 81.70% | 4.80 |
| Minimum leaf size 10 | 84.04% | 6.24 | 82.60% | 7.73 |
| Depth 2 and minimum leaf size 10 | 83.30% | 3.62 | 82.26% | 4.58 |
| Learning rate 0.05 | 83.61% | 5.05 | 81.95% | 6.90 |

Shallower trees reduced the training gap most on ordinary folds, but gave up validation accuracy. Lowering the learning rate at a fixed 100 trees also lost accuracy. This comparison leaves open whether a longer training schedule would help at the lower rate.

## How stable was the larger-leaf model?

Each cell below gives the mean paired validation accuracy difference in percentage points for one seed. Positive values favor the larger-leaf model. Differences use unrounded fold scores.

| Seed | Ordinary vs v1 | Ordinary vs v2 | Grouped vs v1 | Grouped vs v2 |
| --- | ---: | ---: | ---: | ---: |
| 42 | −1.01 | +1.23 | −0.34 | −0.23 |
| 43 | +0.34 | +1.46 | +0.90 | +0.43 |
| 44 | +0.45 | +1.68 | +0.67 | −0.46 |
| 45 | +0.45 | +0.78 | +0.22 | +1.12 |
| 46 | −0.11 | +2.13 | +0.46 | +0.67 |
| Mean | +0.02 | +1.46 | +0.38 | +0.31 |

The grouped mean varied across seeds with a sample standard deviation of 0.68 points for the larger-leaf model, 0.96 for v1 and 0.53 for v2. The five repetitions reuse passengers, and we selected the leading variant on these folds. These results are descriptive and cannot establish a Kaggle improvement.

## Reproduce

Run from the repository root.

```bash
.venv/bin/python -B -m investigations.gradient_boosting_regularization.run
```

The [script](run.py) uses the [original eight features and pipelines](../../test_v2.py) with preprocessing fitted inside each training fold. Boosting defaults to 100 trees, depth 3, minimum leaf size 1, learning rate 0.1 and model seed 42. Each variant changes only the settings named above. The [shared split function](../feature_engineering/run.py) supplies five ordinary stratified folds and five stratified folds holding out entire [travel groups](../group_cross_validation/README.md) for each seed.

All 100 baseline fits matched the earlier training and validation scores. The [300 fold scores](../../results/gradient_boosting_regularization_folds.csv) feed the [per-seed means](../../results/gradient_boosting_regularization_seeds.csv) and [summary](../../results/gradient_boosting_regularization_summary.csv). Each fold gets equal weight. Training and validation accuracies are fractions, gaps are training minus validation, and columns ending in _pp are percentage points.
