# Which survival features help Gradient Boosting?

Keep v6 as the hybrid reference. For a single booster, the original eight inputs with a minimum of ten passengers per leaf gave the best average across validation methods in the initial comparison. The all-feature booster did better on ordinary folds in the subsequent check, but lost ground when validation passengers had no known companions.

## Screening on seeds 47–51

We compared 14 configurations. The following rows show selected results from the [full summary](../../results/boosting_selection_summary.csv). Except for the eight-input baseline, each booster kept 32 non-outcome inputs fixed. Each relationship adds its known count and survival rate as a pair. Each name below identifies the added relationship.

| Configuration | Ordinary | Grouped |
| --- | ---: | ---: |
| Original eight inputs | 83.90% | 82.04% |
| 32 inputs without survival | 82.63% | 81.84% |
| Ticket | 83.91% | 80.41% |
| Family | 83.35% | 80.00% |
| Mother | 83.01% | 81.77% |
| Husband | 82.58% | 81.84% |
| All 48 inputs | 83.70% | 80.05% |

Ticket information gave the largest ordinary gain over the 32-input control. For passengers sharing a ticket with a training passenger, accuracy rose from 83.12% to 86.74%. With entire groups held out, ticket outcomes were always missing. The grouped drop is consistent with the change in information available at prediction time. These comparisons do not isolate counts from rates or test every possible subset.

## Frozen check on seeds 52–56

We picked the highest equal-weight mean of ordinary and grouped accuracy before evaluating these new seeds. This tests sensitivity to splits on the same 891 passengers. The v6 hybrid was included as an external comparison to the single boosters.

| Configuration | Ordinary | Grouped |
| --- | ---: | ---: |
| Selected eight-input booster | 83.39% | 82.42% |
| 32 inputs without survival | 82.76% | 81.79% |
| All 48 inputs | 84.42% | 80.22% |
| v6 hybrid | 84.24% | 82.87% |

V6 beat the selected booster on four of five seeds under each method. Its ordinary accuracy trailed the all-feature model by 0.18 percentage points while its grouped accuracy led by 2.65 points. These results cannot establish a leaderboard advantage.

## Reproduce

Run from the repository root.

```bash
.venv/bin/python -B -m investigations.boosting_feature_selection.run
.venv/bin/python -B -m investigations.boosting_feature_selection.report
```

The [runner](run.py) uses the existing inner cross-fitting and outer training labels only. The [report](report.py) verifies both baseline and full-feature screening scores against previous results, checks input counts and grouped ticket isolation, and summarizes [screening](../../results/boosting_selection_screen.csv) and [confirmation](../../results/boosting_selection_check.csv) folds. Accuracy gives folds equal weight. Linked and unlinked accuracies pool passenger appearances. Linked means at least one training row shares a ticket. Blank values mean the cohort is empty.
