# Five changes to v7

The [local candidate](../../results/five_ideas_candidate.csv) adds cabin, ticket-party and port features to the logistic half of v7. The hybrid half, equal weights and final consensus rule are unchanged. The candidate changes 15 of 418 predictions, including 12 from survival to death and three in the opposite direction.

## Individual comparisons

Ten five-fold repetitions per method, seeds 87–96. Each number is a mean accuracy across 50 folds.

| Change | Ordinary | Grouped |
| --- | ---: | ---: |
| v7 | 84.46% | 82.66% |
| Cabin | 84.78% | 82.83% |
| Ticket party | 84.75% | 82.93% |
| Port | 84.60% | 83.04% |
| Smooth age and fare | 84.34% | 82.78% |
| Family weighting | 84.33% | 82.66% |

1. Cabin uses the first listed cabin's deck, number band (cutoffs 30, 60, 90), and number parity interacted with sex. Missing information is explicit. [Cabin number analysis](https://cphaigh.github.io/KaggleProjects/kaggleTitanic/titanicSurvival.html) and [a discussion of cabin parity](https://neo4j.com/blog/developer/titanic-data-modeling/) motivated these proxies. They do not establish actual location during evacuation.
2. Party counts other children, adult women and adult men sharing the ticket, capped at two per category and crossed with the target passenger's sex. A child is under 16 or has missing age and a Master title. Counts use the unlabeled manifest and exclude the target.
3. Port adds embarkation port and the joint category of port, sex and passenger class.
4. Curves adds cubic splines for age and log-transformed fare per person with fold-fitted median imputation and five knots.
5. Family weighting changes the hybrid share from 50% to 75% only where a training relative has a known outcome. Grouped folds have no such relatives by construction.

## Additional comparison

Cabin, party and port were the three changes with positive mean differences under both methods. Party and port also improved each half of the initial run. We compared their combination with and without cabin features on seeds 97–106.

| Configuration | Ordinary | Grouped |
| --- | ---: | ---: |
| v7 | 84.36% | 82.81% |
| Party + port | 84.75% | 83.19% |
| Party + port + cabin | 84.98% | 83.37% |

The three-way combination gained 0.63 and 0.56 percentage points using unrounded scores. It won 10 of 10 ordinary and 9 of 10 grouped repetitions. First-class male accuracy rose 2.54 points under both methods. Second-class male accuracy fell 0.09 and 0.19 points respectively.

On ordinary folds it corrected 179 predictions and introduced 123 errors across repeated appearances. Netting changes by passenger, 47 benefited and 44 were worse off. On grouped folds those counts were 213 fixes, 163 regressions, 60 helped and 56 hurt. Repeated partitions of the same 891 passengers are dependent. Comparing combinations on the second batch still involves model selection. A public score improvement is uncertain.

## Reproduce from the repository root

```bash
.venv/bin/python -B -m investigations.five_ideas.run
.venv/bin/python -B -m investigations.five_ideas.confirm
.venv/bin/python -B -m unittest investigations.five_ideas.test_run
```

The [first run](run.py) verifies the submitted v7 predictions and produces the [summary](../../results/five_ideas_summary.csv). The [second run](confirm.py) checks the shared variants and writes [fold accuracies](../../results/five_ideas_confirmation_folds.csv), [subgroup accuracies](../../results/five_ideas_confirmation_groups.csv), [changed validation predictions](../../results/five_ideas_confirmation_changes.csv), [test comparisons](../../results/five_ideas_confirmation_predictions.csv) and the two-column candidate. Neither command submits to Kaggle.

## Kaggle result

[Submission v8](../../results/submission_v8.csv) scored 0.77511 on the public leaderboard (reference 60533209). V7 remains ahead at 0.78229.
