# Where does v7 lose accuracy?

Keep v7 as the leaderboard reference. Replacing its logistic branch with separate male and female classifiers gained 0.21 percentage points on ordinary folds and lost 0.06 on grouped folds. The gain on ordinary folds covers only about two additional correct predictions per 891 passengers. CatBoost did not improve either mean with the settings tested.

| Model before consensus | Ordinary | Grouped | Test changes from v7 |
| --- | ---: | ---: | ---: |
| v7 | 84.33% | 82.76% | 0 |
| CatBoost | 83.95% | 82.61% | 14 |
| CatBoost + v6 | 84.21% | 82.75% | 7 |
| Separate logistic regressions | 83.92% | 82.53% | 17 |
| Separate logistic regressions + v6 | 84.54% | 82.70% | 5 |

All five variants use the same final group consensus rule. Blends average two probabilities. CatBoost uses the eight baseline inputs, with five native categorical columns and numerical missing values retained. We fixed 150 iterations, depth 4, learning rate 0.05 and L2 leaf penalty 5. Each separate logistic model fits preprocessing and coefficients on its own sex subset of the training fold. We compared matched five-fold splits with seeds 77–86, equally weighting folds. The v7 predictions reproduced all 418 saved rows. The two batches of five seeds reuse the same passengers.

## Error analysis

A persistent error means at least eight wrong held-out predictions in ten repetitions. There were 117 persistent errors on ordinary splits and 132 on grouped splits. Among the 108 common to both, 36 were third-class men, 30 first-class men and 25 third-class women. Those three groups account for 91 of 108, or 84%. The 36 third-class men all survived. Of the 30 first-class men, 22 survived. Of the 25 third-class women, 21 died.

First-class men had the highest ordinary error rate by sex and class (37.4%). Third-class men had a lower rate (10.9%) but a large number of missed survivors. Third-class women had the largest increase when holding out groups, from 26.2% to 36.2%. On average the model predicted survival for 30.6 third-class women who died per ordinary repetition, rising to 43.3 under grouped validation.

Even CatBoost, the best of these alternatives on the 108 selected cases, was wrong on more than 93% of their held-out appearances in both methods. These cases were selected by v7 errors, so this comparison favors alternatives. Avoid learning passenger-specific exceptions from them. A useful follow-up is to compare third-class women with and without known companions, then test any proposed change on fresh splits.

## Reproduce

Use Python 3.13 because the project’s Python 3.15 environment lacked a compatible CatBoost wheel.

```bash
python3.13 -m venv .venv-catboost
.venv-catboost/bin/python -m pip install -r investigations/v7_diagnostics/requirements.txt
.venv-catboost/bin/python -B -m investigations.v7_diagnostics.run
.venv-catboost/bin/python -B -m investigations.v7_diagnostics.report
.venv-catboost/bin/python -B -m unittest investigations.v7_diagnostics.test_run
```

[Summary](../../results/v7_diagnostics_summary.csv) reports accuracy and percentage-point differences. The model columns in [subgroups](../../results/v7_diagnostics_groups.csv) and [passenger summaries](../../results/v7_diagnostics_passengers.csv) are error rates. In [held-out predictions](../../results/v7_diagnostics_oof.csv) and [test comparisons](../../results/v7_diagnostics_predictions.csv) they are binary survival predictions. Subgroup counts of false positives and negatives are averages over ten full repetitions. Age, family size and class tables overlap.
