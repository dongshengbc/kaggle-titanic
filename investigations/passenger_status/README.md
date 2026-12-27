# Can passenger status improve v8?

**Keep the proposed v8 unchanged.** Relative fare was the only addition with a positive mean in both validation methods. It changed one test prediction, passenger 967. Its grouped advantage averaged 0.023 percentage points and it lost six of ten grouped repetitions. The evidence is too weak to recommend it.

## What can we know?

Ticket class and fare describe the booking. Neither tells us who paid or how much wealth a passenger had. For example, [Encyclopedia Titanica lists Ellen Barber as a personal maid](https://www.encyclopedia-titanica.org/titanic-jobs/personal-maid.html). Passenger 291 in our data matches her name and ticket 19877. She shared that first-class ticket with passengers 742 and 988, the Cavendishes. All three records show the same fare of 78.85. Dividing by three gives each the same proxy despite their different circumstances.

Occupation is a better candidate for historical research than assigning net worth from names. The [UK National Archives guide to outward passenger lists](https://www.nationalarchives.gov.uk/help-with-your-research/research-guides/emigration/) notes that some records contain professions. The [Titanic list description](https://genealogy.thundermoon.us/shoebox/titanic.pdf#page=1) covers Southampton and Queenstown, leaving out Cherbourg boardings. The [archive’s access guide](https://www.nationalarchives.gov.uk/help-with-your-research/research-guides/passenger-lists/) identifies paid services for BT 27. I could not establish a uniformly accessible, verifiable wealth or employment dataset for all 1,309 passengers. The historical example is illustrative only. No outside data, outcome fields or manual passenger labels were added to any model.

## Observable proxies

The [passenger-level table](../../results/passenger_status_attributes.csv) uses all 891 training rows to define fare bands for inspection. Each validation fit recomputes these bands using its training subset.

| Indicator | Training passengers | Test passengers |
| --- | ---: | ---: |
| Passenger class known | 891 | 418 |
| Positive per-person fare | 876 | 415 |
| Special title category | 23 | 6 |
| At least one cabin listed | 204 | 91 |
| Multiple cabins listed | 24 | 17 |
| Multiple surnames on ticket | 143 | 62 |

Indicators overlap. The six special titles in test are two clergy, two officers, one doctor and one courtesy title. We keep the four noble or aristocratic styles in a separate category from Don and Dona, which can be courtesy titles. None of these categories verifies net worth. Multiple surnames can also arise from extended families or unrelated travelers.

## Paired evaluation

The original v8 logistic branch already includes class, fare, fare per person, title, cabin details, ticket-party composition and port. We added categorical proxies to that branch, keeping the hybrid half, probability weights and consensus rule fixed. The benchmark reproduced the saved 418 test predictions and all 100 v8 fold scores. Each method used five folds with seeds 97–106 on the same 891 people. Repeated scores are descriptive.

| Addition | Ordinary accuracy | Grouped accuracy | Test changes |
| --- | ---: | ---: | ---: |
| v8 baseline | 84.984% | 83.373% | 0 |
| Grouped titles | 85.006% | 83.328% | 0 |
| Within-class fare band | 85.041% | 83.396% | 1 |
| Cabin count and class-specific mixed surnames | 84.816% | 83.283% | 3 |
| All additions | 85.052% | 83.294% | 1 |

Fare bands use the 25th and 75th percentiles of positive fare per person within each class. Zero and missing fares are marked unavailable. Ticket counts and surname diversity use unlabeled manifest data. Multiple listed cabins refer to the booking and do not establish private occupancy.

## Reproduce

Run `.venv/bin/python -B -m investigations.passenger_status.run` from the project root with the existing five-ideas comparison results present. See the [code](run.py), [fold scores](../../results/passenger_status_folds.csv), [summary](../../results/passenger_status_summary.csv) and [test comparisons](../../results/passenger_status_predictions.csv). Probability differences are not reported. Summary deltas are accuracy changes in percentage points.
