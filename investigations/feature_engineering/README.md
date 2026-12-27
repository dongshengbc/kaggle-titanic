# Which features improve the Titanic logistic regression baseline?

[Submission v5](../../results/submission_v5.csv) adds embarkation port and a combined sex and passenger class category. It improved on v2 for every seed under both validation methods. The gains averaged 0.74 percentage points on ordinary folds and 0.67 on grouped folds. It changes 12 of 418 test predictions.

Kaggle scored v5 at 0.76315 (submission 60528122), down 0.96 percentage points from v2 at 0.77272. Keep v2 as the public-score baseline.

| Variant | Ordinary accuracy | Grouped accuracy |
| --- | ---: | ---: |
| v2 baseline | 82.58% | 82.29% |
| TicketGroupSize | 82.58% | 82.15% |
| FamilySize | 82.67% | 82.18% |
| IsAlone | 81.08% | 80.92% |
| AgeClass | 82.56% | 82.29% |
| Deck | 82.40% | 82.81% |
| Embarked | 83.03% | 82.87% |
| SexClass | 82.89% | 82.36% |
| TicketGroupSize + SexClass | 82.98% | 82.40% |
| Deck + Embarked | 82.76% | 82.79% |
| **Embarked + SexClass** | **83.32%** | **82.96%** |
| Deck + Embarked + SexClass | 83.23% | 83.37% |
| All seven | 83.39% | 82.80% |

Adding Deck gave the highest grouped mean but improved ordinary accuracy on only four seeds. All seven features gave the highest ordinary mean but improved grouped accuracy on only four seeds. We favored the smaller combination with consistent gains. Selection used these same folds, so the scores are exploratory and may overstate future gains.

## Feature definitions

TicketGroupSize counts passengers sharing a ticket across the unlabeled train and test manifest. FamilySize counts the passenger plus reported siblings, spouses, parents and children. IsAlone means no reported relatives aboard. Either family feature replaces FamilyGroup, so the IsAlone result measures the cost of reducing the original three categories to two. AgeClass multiplies age by numeric passenger class.

Deck uses the first cabin character or Unknown. Embarked uses the training fold's most frequent port for missing values. SexClass combines sex and class while keeping both original predictors. These three features use one-hot encoding. The [feature builder](features.py) is shared with submission generation.

## Reproduce from the repository root

Run the [comparison](run.py) with five shuffled folds per seed (42–46), using both ordinary stratification and [travel groups](../group_cross_validation/README.md).

```bash
.venv/bin/python -m investigations.feature_engineering.run
```

The [650 fold scores](../../results/feature_engineering_folds.csv) give each fold equal weight. The [summary](../../results/feature_engineering_summary.csv) reports accuracy and fold standard deviation as fractions. Training gaps, paired changes and the standard deviation of seed-level changes use percentage points.

The following command creates a new version and appends its ordinary seed-42 metrics to the log. Omit the features to reproduce v2.

```bash
.venv/bin/python make_submission.py --model logistic --features Embarked SexClass
```
