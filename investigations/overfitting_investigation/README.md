# Does overfitting explain the Titanic leaderboard results?

Gradient Boosting showed stronger signs of overfitting, but it still beat Logistic Regression on every local validation fold. **The reason the ranking reversed on Kaggle remains open.** Keep Logistic Regression as the baseline while testing how sensitive the comparison is to the way passengers are split.

## Experiment 1 — Training versus validation accuracy

| Model | Training | Validation | Training gap (percentage points) | Kaggle public |
| --- | ---: | ---: | ---: | ---: |
| Gradient Boosting (v1) | 90.74% | 84.96% | 5.78 | 75.36% |
| Logistic Regression (v2) | 83.31% | 82.71% | 0.59 | 77.27% |

The training gap measures how much accuracy falls when a fitted model moves from its training passengers to held-out passengers. We calculated each gap before rounding and averaged across five folds.

Gradient Boosting had the larger gap in all five folds, ranging from 3.86 to 7.74 percentage points. That pattern is consistent with learning some details specific to the training passengers. Yet boosting retained a **2.24 percentage point advantage** on local validation. On the [Kaggle public leaderboard](../../results/experiments.csv), Logistic Regression led by 1.91 points.

These comparisons answer different questions. The training gap measures performance on familiar versus unseen rows within the training dataset. The leaderboard evaluates a separate sample of passengers. A large training gap alone cannot explain why boosting lost its advantage on that sample.

## How to reproduce experiment 1

Run `.venv/bin/python -m investigations.overfitting_investigation.diagnose_models` from the project root. The [diagnostic script](diagnose_models.py) evaluates both [model pipelines](../../test_v2.py) on the same five shuffled, stratified folds of 891 labeled passengers using seed 42. Each fold fits imputation, scaling, encoding and the classifier on training rows only. The baseline FarePerPerson feature uses ticket counts from both datasets without survival labels.

The [fold summary](../../results/overfitting_investigation_summary.md) and [raw scores](../../results/overfitting_investigation_folds.csv) reproduce both recorded validation means.

## What would change the conclusion?

1. **Experiment 2 — Repeat the splits.** Compare both models on matched folds for seeds 42 through 46. If the winner changes across seeds, the original advantage depends on the split. If boosting wins consistently, random split choice becomes a less convincing explanation.
2. **Experiment 3 — Hold out entire travel groups.** Keep passengers connected by ticket or inferred family in the same fold. If boosting loses more accuracy than logistic regression and its advantage disappears, shared travel groups may explain part of its local advantage. Group overlap alone does not establish label leakage.

Both checks are pending. If boosting loses its advantage on unseen groups, test shallower trees or larger minimum leaf sizes on the same splits. If it stays ahead under both checks, leave the leaderboard reversal unresolved. See the [experiment plan](../../PLAN.md) for the comparison procedure.
