# Experiment 1 — Training and validation accuracy

Gradient Boosting had a larger training gap in every fold, yet it also beat Logistic Regression on validation accuracy in all five folds. Its mean validation advantage was 2.24 percentage points. The larger gap suggests some overfitting, but these results alone cannot explain the lower Kaggle score.

| Model | Mean training | Mean validation | Mean gap (pp) |
| --- | ---: | ---: | ---: |
| Gradient Boosting | 90.74% | 84.96% | 5.78 |
| Logistic Regression | 83.31% | 82.71% | 0.59 |

Both validation means reproduce the recorded baselines. Each gap is training accuracy minus validation accuracy in percentage points. All differences use unrounded values.

| Fold | Boosting train | Boosting validation | Gap (pp) | Logistic train | Logistic validation | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 90.45% | 86.59% | 3.86 | 82.72% | 83.80% | -1.07 |
| 2 | 90.46% | 85.39% | 5.07 | 83.17% | 83.71% | -0.54 |
| 3 | 91.02% | 84.83% | 6.19 | 83.87% | 81.46% | 2.41 |
| 4 | 90.88% | 83.15% | 7.74 | 83.45% | 82.58% | 0.87 |
| 5 | 90.88% | 84.83% | 6.05 | 83.31% | 82.02% | 1.29 |

Run `.venv/bin/python -m investigations.overfitting_investigation.diagnose_models` from the project root to refresh [the fold scores](overfitting_investigation_folds.csv). Both pipelines use the same five shuffled stratified folds with seed 42. Each fold fits preprocessing and the classifier on training rows only. FarePerPerson retains the baseline ticket counts across the full unlabeled passenger list.

See the follow-up [repeated](../investigations/repeated_cross_validation/README.md) and [grouped](../investigations/group_cross_validation/README.md) validation results.
