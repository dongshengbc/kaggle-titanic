# Do passenger relationships improve Titanic predictions?

The strongest exploratory result used two models. For a passenger with an inferred relative in the labeled training fold, use logistic regression with relationship survival rates. Otherwise use regularized boosting with family roles. This rule reached 84.65% on ordinary splits and 82.87% on unseen groups. The rule was chosen after inspecting the same folds, so it needs independent validation before treating the gain as reliable.

## Coverage and identification

Of 418 test passengers, 152 (36.4%) shared a ticket with someone in training. Of those, 115 (27.5% of all test passengers) also shared a surname and class and both reported relatives. This leaves 303 without an identified training relative, including 37 with a training ticket companion only.

The [directed graph](../../results/passenger_relationships_edges.csv) uses passenger IDs. A Mother edge points from a child to a likely mother. Its source and destination both need a positive Parch count, a shared ticket, surname and class, and known ages. The child must be under 18 and the adult at least 15 years older. Ambiguous same-sex parent candidates and matches exceeding Parch are excluded. Siblings share an inferred parent and must have sufficient SibSp counts. Couples require a unique Mr and Mrs with positive SibSp and no known age under 18 within a ticket, surname and class. This stricter definition differs from the earlier exploratory counts.

The manifest lacks verified relationship labels. We can check structural consistency but cannot measure precision or recall. Different surnames, separate tickets and missing ages can hide real links. Common names, multigenerational families or unrelated companions can lead to false matches. The broader grouped split still keeps ticket and surname-size components together.

## Survival patterns

The [coverage audit](../../results/passenger_relationships_coverage.csv) subtracts out-of-fold survival probabilities from actual labels using grouped seed 42 logistic regression with sex, class, age and a missing-age flag. It then correlates these residuals across labeled edges. Mother–child links showed the strongest association (0.76 across 57 pairs), followed by siblings (0.62 across 59 unique pairs). Spouse links were weak (0.05 across 39 pairs). Symmetric relations appear in both directions. Families contribute multiple dependent observations, and demographic adjustment is approximate. These associations do not establish causation or validate inferred identities.

## Matched accuracy

| Variant | Ordinary | Grouped |
| --- | ---: | ---: |
| A · v2 logistic regression | 82.58% | 82.29% |
| B · A + roles | 82.71% | 82.47% |
| C · A + class and family interactions | 82.22% | 81.86% |
| D · A + roles and interactions | 82.29% | 81.86% |
| E · A + relationship counts and survival rates | 83.46% | 78.90% |
| F · A + all features | 83.14% | 79.30% |
| G · Regularized boosting with roles | 84.13% | 82.87% |
| H · E with known family, G otherwise | 84.65% | 82.87% |

For G, roles won the average of ordinary and grouped accuracy among A–F. We used the earlier depth-3 boosting configuration with 10 samples per leaf. Relative to [regularized boosting alone](../gradient_boosting_regularization/README.md), H gained 0.61 percentage points on ordinary splits and 0.27 points on grouped splits. The grouped difference comes entirely from G. H is a post-hoc combination of disjoint validation cohort counts, so no separate training accuracy or gap is reported.

Of 4,455 ordinary validation appearances, 1,104 had a training relative. On those rows E reached 85.42% versus 82.43% for A. On the remaining 3,351 rows G reached 84.39% versus 82.63% for A. On grouped folds no passenger had a known relative or ticket companion. E performed worse when every relationship outcome was unavailable. The grouped test cannot estimate the benefit of encoding for connected passengers.

## Reproduction

Run from the repository root.

```bash
.venv/bin/python -B -m investigations.passenger_relationships.identify_relationships
.venv/bin/python -B -m unittest investigations.passenger_relationships.test_relationships
.venv/bin/python -B -m investigations.passenger_relationships.run
```

[Roles and interactions](relationship_features.py) use the unlabeled manifest. Missing ages default to non-child except for Master titles in role features. [Survival encoding](survival_encoding.py) uses five inner folds for training rows. Only outer training labels supply validation features. A rate of 0.5 with count zero represents unknown outcomes. Imputation, scaling and one-hot encoding fit within each outer training fold.

The [comparison](run.py) reuses the same five folds for each seed 42–46 and both methods. [Fold results](../../results/passenger_relationships_folds.csv) and [summaries](../../results/passenger_relationships_summary.csv) use fractions for accuracy and percentage points for gaps and paired changes from v2. Cohort accuracies pool appearances. Overall means weight folds equally. Blank cohort accuracies indicate no eligible passengers.

## Frozen hybrid check and v6

The [hybrid runner](hybrid.py) uses the same routing rule for validation and test inference. We froze the two branches before evaluating [seeds 47–51](../../results/passenger_relationships_fresh_folds.csv). New partitions reuse the original passengers, so this measures split sensitivity rather than performance on an independent sample.

| Model | Ordinary | Grouped |
| --- | ---: | ---: |
| v2 logistic | 82.33% | 82.52% |
| Regularized boosting | 83.90% | 82.04% |
| Boosting with roles | 83.82% | 82.02% |
| Hybrid | 84.24% | 82.02% |

The hybrid beat v2 on all five ordinary seeds and only one grouped seed. Its earlier grouped advantage did not hold. Keep v2 as the reference. The [v6 candidate](../../results/submission_v6.csv) uses logistic regression with survival features for 115 passengers and boosting with roles for 303. It differs from v2 on 42 predictions.

Run `.venv/bin/python -B -m investigations.passenger_relationships.hybrid` to refresh the comparison and verify the existing candidate. The submission log uses ordinary seed 42 for consistency with previous versions.

Kaggle submission 60529424 scored 0.77272 on the public leaderboard, tying v2 despite 42 changed predictions. Keep v2 as the simpler baseline.
