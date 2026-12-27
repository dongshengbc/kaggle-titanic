# Three ways to improve Titanic predictions

The probability blend with a group rule was the most promising candidate on ordinary folds. Fold-specific age medians gave the highest accuracy on unseen groups. Kaggle scored [v7](../../results/submission_v7.csv) at 0.78229 (submission 60530870), up 0.96 percentage points from v2 and v6. The score evaluates the blend and consensus together.

| Model | Ordinary | Unseen groups | Test predictions changed from v2 |
| --- | ---: | ---: | ---: |
| v2 | 82.54% | 82.23% | 0 |
| v6 | 84.11% | 82.16% | 42 |
| Age medians | 82.77% | 82.58% | 2 |
| Probability blend | 83.75% | 82.48% | 21 |
| Group rule on v2 | 83.91% | 82.23% | 7 |
| Group rule on blend | 84.51% | 82.48% | 24 |

## Three experiments

1. Estimate missing ages from the training fold's median for title and class, then title, then the overall median. Keep v2's remaining pipeline unchanged.
2. Average the fitted survival probabilities of v2 and v6 with equal weights and predict survival above 0.5. V6 retains its training-only cross-fitted rates and original routing. Both component predictions reproduce their saved submissions exactly.
3. Adapt the [women and children group approach](https://github.com/KuonIto-Law/kaggle_titanic) using the project's existing travel components. For female passengers and passengers titled Master, use the unanimous outcome of eligible companions in the training fold if at least one is present. Otherwise retain the underlying prediction. Apply the same rule to v2 and the blend. No external passenger outcomes enter the analysis.

We used five shuffled folds for each of seeds 57–61 and repeated the fixed comparisons on 62–66. Grouped splits hold out entire connected components based on ticket or surname and reported family size. Thus the group rule always falls back on grouped folds. Its grouped improvement over v6 comes from blending. The same 891 people appear across seeds. Treat these as descriptive comparisons.

## How much did the rule contribute?

The combined model beat v6 by 0.43 and 0.38 percentage points on ordinary folds in the first and second batches respectively. Its grouped gains were 0.32 and 0.32 points. Relative to the blend, the rule corrected 69 validation appearances and introduced one error. These [changes](../../results/three_ideas_overrides.csv) involve only 19 distinct passengers, 18 helped and one harmed. The apparent gain is sensitive to a small number of families.

For 71 of 418 test passengers the rule had an eligible unanimous match. It changed just three blend predictions, all from 1 to 0. Passenger 910 has one eligible match via surname and family size on a different ticket. Passenger 925 has one eligible match on the same ticket. Passenger 1259 has four eligible matches on the same ticket but reports traveling without relatives. Links are inferred and can connect unrelated passengers.

## Reproduce

From the repository root run the [comparison](run.py) and [tests](test_run.py).

```bash
.venv/bin/python -B -m investigations.three_ideas.run
.venv/bin/python -B -m unittest investigations.three_ideas.test_run
```

[Fold scores](../../results/three_ideas_folds.csv) and [batch summaries](../../results/three_ideas_summary.csv) weight each fold equally. Changes are in percentage points. Fixes and regressions use the reference column. The [prediction comparison](../../results/three_ideas_predictions.csv) contains all variants, with -1 indicating no group decision. It is an analysis file, unsuitable for direct Kaggle upload.
