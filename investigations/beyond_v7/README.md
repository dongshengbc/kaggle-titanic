# Can a third model or ticket prefix improve v7?

Keep v7 as the reference. Extra Trees produced the highest ordinary mean, but its small lead reversed on the second set of seeds. No variant improved both validation methods in both batches.

| Variant | Ordinary | Unseen groups | Test changes from v7 |
| --- | ---: | ---: | ---: |
| v7 | 84.44% | 82.83% | 0 |
| Ticket prefix | 84.35% | 82.89% | 3 |
| RBF support vector machine | 84.42% | 82.78% | 9 |
| Extra Trees | 84.52% | 82.87% | 8 |

## Three fixed changes

All variants retain the [v7 group consensus rule](../three_ideas/README.md). They differ only in the probabilities used when no decision is available.

1. **Ticket prefix.** Add the uppercase letters of the ticket to the logistic half of v7, with a separate category for numeric tickets. Fit one-hot encoding inside each training fold. [This Titanic project](https://github.com/kkeshavsharma/TITANIC) describes alphabetic ticket features.
2. **Support vector machine.** Give the original logistic, hybrid and RBF classifier equal probability weights. Use the eight v2 inputs, C of 1 and three inner folds for sigmoid calibration with fold-specific preprocessing. [Haesong Choi’s Titanic comparison](https://hsongchoi.github.io/kaggle/titanic/) explores RBF classifiers.
3. **Extra Trees.** Use the same three-way average with 200 randomized trees and at least four passengers per leaf in place of the SVM. The classifier sees the same eight inputs.

No outside labels or predictions were used. Each model saw the same 50 ordinary and 50 grouped validation folds. The first five seeds were 67–71 and the next five were 72–76. All 891 labeled passengers recur across seeds. Fold means are equally weighted, so small differences can occur even with equal counts of correct predictions.

## Stability

Extra Trees gained 0.38 percentage points on ordinary splits in the first batch and lost 0.22 in the second. Over 8,910 ordinary validation appearances it fixed 78 errors while introducing 71. By distinct passenger, 39 benefited on balance and 29 were worse off. Excluding seed 67 alone reverses its overall ordinary lead. Its grouped gain was 0.03 points.

Seven of the eight Extra Trees test changes also appeared in the SVM predictions. This overlap limits the new information from trying both on Kaggle. All 418 reference predictions matched the submitted v7 file.

## Reproduce from the project root

```bash
.venv/bin/python -B -m investigations.beyond_v7.run
.venv/bin/python -B -m unittest investigations.beyond_v7.test_run investigations.three_ideas.test_run investigations.passenger_relationships.test_relationships investigations.passenger_relationships.test_boosting_all
```

The [runner](run.py) writes [fold scores](../../results/beyond_v7_folds.csv), [summary and correction counts](../../results/beyond_v7_summary.csv) and a [comparison of test predictions](../../results/beyond_v7_predictions.csv). The comparison includes multiple model columns and is for analysis only.
