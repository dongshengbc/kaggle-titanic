# Titanic survival prediction

## Milestone through v9 · December 27, 2026

**Keep [v7](results/submission_v7.csv) as the benchmark.** It scored **0.78229** on the Kaggle public leaderboard, 0.96 percentage points above the previous best. The two subsequent submissions changed 15 and 16 of its 418 predictions respectively. Neither improved the public score.

| Version | Main change | Public accuracy |
| --- | --- | ---: |
| v1 | Gradient boosting | 75.36% |
| v2 | Logistic regression | 77.27% |
| v3–v4 | Gradient boosting runs | Unrecorded |
| v5 | Extra logistic regression features | 76.32% |
| v6 | Family survival rates and boosted passenger roles | 77.27% |
| **v7** | **Equal blend of v2 and v6 with travel-group consensus** | **78.23%** |
| v8 | Cabin, ticket-party and port features | 77.51% |
| v9 | v8 with 261 historical ages | 77.75% |

The [experiment log](results/experiments.csv) records local scores, model configurations and Kaggle references. The [original plan](PLAN.md) explains why v2 became the baseline.

## What helped

V7 averages the survival probabilities from v2 and v6. For women and passengers titled Master, it uses the outcome of eligible training companions when at least one is known and all agree. This rule changed just three test predictions relative to the blend alone. The public score measures both changes together.

The [matched comparison](investigations/three_ideas/README.md) used ten repetitions of five-fold validation on the same 891 passengers. Ordinary folds can split travel groups across training and validation. Grouped folds hold entire groups out, so the consensus rule has no known companions to draw on.

| Model | Ordinary folds | Unseen travel groups |
| --- | ---: | ---: |
| v2 | 82.54% | 82.23% |
| v6 | 84.11% | 82.16% |
| Blend alone | 83.75% | 82.48% |
| v7 | 84.51% | 82.48% |

Consensus added 0.76 percentage points on ordinary folds. Just 19 distinct passengers accounted for the changed validation decisions across all repetitions. That makes the estimated gain sensitive to which families appear in the sample.

## What to carry forward

- **Compare candidates on identical splits.** V8 led the experiment log on local accuracy but trailed v7 publicly. The [overfitting analysis](investigations/overfitting_investigation/README.md) also found that training gaps alone could not explain the earlier reversal between v1 and v2.
- **Separate data coverage from predictive value.** [Historical research](investigations/age_sensitivity/README.md) filled 175 training ages and all 86 missing test ages. V9 recovered some of v8's public loss. [Geography](investigations/external_geography/README.md) showed mixed local gains.
- **Use v7 as the control for the next experiment.** [Third models and ticket prefixes](investigations/beyond_v7/README.md) failed to improve both validation methods consistently across two batches. Review [passenger-level changes](investigations/v7_diagnostics/README.md) before deciding whether a small average gain warrants another submission.

## Check the benchmark

Place the original Kaggle Titanic train.csv and test.csv in the repository root. With the project's Python environment active, run the v7 tests and rebuild the comparison tables.

```bash
python -B -m unittest investigations.three_ideas.test_run
python -B -m investigations.three_ideas.run
```

Use the saved [v7 submission](results/submission_v7.csv) for Kaggle. The [comparison table](results/three_ideas_predictions.csv) includes diagnostic columns. Individual [investigations](investigations/) document their inputs and methods. Preserve the attribution and share-alike terms documented for the [historical age lookup](investigations/age_sensitivity/README.md).
