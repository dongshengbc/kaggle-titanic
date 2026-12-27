# Does boosting still lead on unseen travel groups?

**The models were effectively tied.** Boosting led ordinary cross-validation by 1.44 percentage points. With entire travel groups held out, logistic regression led by 0.07 points. Keep logistic regression as the baseline and test whether shallower trees or larger minimum leaf sizes reduce boosting’s training gap.

| Model | Ordinary validation | Grouped validation | Change (pp) | Grouped training | Training gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | 84.02% | 82.22% | −1.80 | 91.20% | 8.98 |
| Logistic Regression | 82.58% | 82.29% | −0.29 | 83.32% | 1.03 |

Boosting won 16 of 25 folds but lost by enough on other folds to erase its lead. Its mean advantage in percentage points was +0.11, −0.46, −1.13, +0.90 and +0.22 for seeds 42 through 46 respectively. Each fold has equal weight. Differences use unrounded scores.

The larger decline for boosting suggests that shared travel groups contributed to its ordinary validation advantage. The repetitions reuse passengers and the grouped folds test a different prediction setting. These results establish neither label leakage nor the cause of the Kaggle ranking reversal.

## Split checks and limitations

We connected passengers sharing a nonempty ticket or a normalized surname and exact family size above one. Links extend transitively across both passenger files without survival labels. Solo travelers can share tickets. Group IDs only determine splits. Both models retain the same features and fold-specific preprocessing as [ordinary validation](../repeated_cross_validation/README.md).

The 891 labeled passengers formed 668 groups. Each passenger appeared in validation once per seed with zero group overlap between training and validation. Validation folds contained 177–179 passengers with survival rates of 37.99–38.76%.

Inspection of large groups found nine Anderssons across three tickets with reported family size seven. Brown, Davies and Harper also had more passengers than their family key implied. As a sensitivity check, disabling family links for these oversized keys while retaining ticket links gave 82.40% for boosting and 82.49% for logistic regression. The near tie persisted.

## Reproduce

Run from the project root with the [ordinary summary](../../results/repeated_cross_validation_summary.csv) present.

```bash
.venv/bin/python -m investigations.group_cross_validation.run
```

The [script](run.py) writes [50 fold scores](../../results/group_cross_validation_folds.csv), [25 paired comparisons](../../results/group_cross_validation_pairs.csv) and [per-seed summaries](../../results/group_cross_validation_summary.csv). Accuracy and survival rates are fractions. Columns ending in _pp use percentage points. The sensitivity check runs separately in memory.

```python
from investigations.group_cross_validation.run import passengers, travel_groups, evaluate, y

frame = passengers.copy()
surname = frame.Name.str.split(",").str[0].str.strip().str.casefold()
counts = frame.groupby([surname, "FamilySize"]).PassengerId.transform("size")
frame.loc[counts > frame.FamilySize, "FamilySize"] = 1
scores = evaluate(travel_groups(frame)[:len(y)])
print(scores.groupby("model").validation_accuracy.mean())
```
