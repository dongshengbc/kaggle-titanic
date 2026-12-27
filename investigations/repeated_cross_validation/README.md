# Does the local model ranking depend on the split?

Gradient Boosting led on mean validation accuracy for **all five seeds**. Its average lead was **1.44 percentage points**, ranging from 0.34 to 2.25 points. Seed 42 gave one of the largest leads. The split affected the size of the advantage, but none of the five repetitions reproduced the Kaggle ranking reversal.

| Model | Mean training | Mean validation | Mean gap (pp) |
| --- | ---: | ---: | ---: |
| Gradient Boosting | 91.07% | 84.02% | 7.05 |
| Logistic Regression | 83.27% | 82.58% | 0.69 |

Gradient Boosting won 18 of 25 matched folds. Logistic Regression won six, and one tied. Each difference below is boosting accuracy minus logistic regression accuracy on the same validation rows, averaged across five folds.

| Seed | Difference (pp) | Boosting wins | Logistic wins | Ties |
| --- | ---: | ---: | ---: | ---: |
| 42 | +2.24 | 5 | 0 | 0 |
| 43 | +1.12 | 3 | 2 | 0 |
| 44 | +1.23 | 4 | 1 | 0 |
| 45 | +0.34 | 2 | 2 | 1 |
| 46 | +2.25 | 4 | 1 | 0 |

Boosting continued to show a larger training gap despite its local validation advantage. The repetitions reuse the same 891 passengers, so the counts describe split sensitivity and cannot establish the likely leaderboard winner. Keep Logistic Regression as the baseline given the near tie on [unseen travel groups](../group_cross_validation/README.md).

## Reproduce the comparison

From the project root, run the following command.

```sh
.venv/bin/python -m investigations.repeated_cross_validation.run
```

The [script](run.py) varies only the seed for shuffled stratified five-fold splits. It fits each [baseline pipeline](../../test_v2.py) separately on each training fold. FarePerPerson retains ticket counts across the full unlabeled passenger list. Seed 42 reproduces the [original fold scores](../../results/overfitting_investigation_folds.csv).

- [Fold scores](../../results/repeated_cross_validation_folds.csv) contain 50 fits. Each gap is training minus validation accuracy in percentage points.
- [Matched comparisons](../../results/repeated_cross_validation_pairs.csv) contain 25 paired differences in percentage points.
- [Per-seed summaries](../../results/repeated_cross_validation_summary.csv) include mean accuracies, the population standard deviation of five validation scores and mean gap. Accuracy and standard deviation use fractions in the CSV files. Calculations use unrounded scores and give each fold equal weight.
