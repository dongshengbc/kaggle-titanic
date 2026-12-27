# Historical ages in proposed v8

The [combined lookup](../../results/age_sensitivity_lookup.csv) covers 175 of 177 training blanks and all 86 test blanks. Only passenger IDs 43 and 421 lack a supported age. The [biography of Theodor Kraeff](https://www.encyclopedia-titanica.org/titanic-victim/theodor-kraeff.html) and [biography of Stenyu Georgiev](https://www.encyclopedia-titanica.org/titanic-victim/stanio-gheorgheff.html) identify their tickets but provide no usable date of birth.

## Attribution and matching

The first 259 available ages come from the [missing age investigation](../missing_ages/README.md). The lookup adapts Pavlo Fesenko's [Titanic Extended](https://www.kaggle.com/datasets/pavlofesenko/titanic-extended), based on the [Wikipedia passenger list](https://en.wikipedia.org/wiki/Passengers_of_the_RMS_Titanic), under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Preserve attribution and share alike for this adapted lookup. Original known ages take priority. Among known overlaps, 46 of 1,043 differed by more than five years.

Two additional training ages are derived from birth dates in Encyclopedia Titanica. [Mary Davison](https://www.encyclopedia-titanica.org/titanic-survivor/mary-davison.html), ID 348, traveled on ticket 386525 and was born February 19, 1878 (34). [Victor Robins](https://www.encyclopedia-titanica.org/titanic-victim/victor-robbins.html), ID 558, appears as Robbins in Kaggle and traveled on ticket 17757, with PC prefix in Kaggle. He was born March 29, 1867 (45). Only ages enter the experiment. These matches are historical estimates, not verified birth certificates.

## Local sensitivity check

| Age inputs | Ordinary | Grouped | Changes from v8 on test |
| --- | ---: | ---: | ---: |
| Original v8 | 84.98% | 83.37% | 0 |
| Extended only | 84.96% | 83.71% | 7 |
| Extended plus two biographies | 85.02% | 83.81% | 9 |

The [runner](run.py) fills only missing ages in memory, recomputes family links, roles and ticket composition and keeps v8's other settings fixed. Remaining blanks use the original fold-trained imputer for numeric age. All 100 baseline fold scores matched the earlier v8 evaluation on seeds 97–106. Supplemented ages improved 9 of 10 grouped means and 6 of 10 ordinary means. These reuse the same passengers and the ordinary gain was small.

Run `.venv/bin/python -B -m investigations.age_sensitivity.run` after generating the original [lookup](../../results/missing_ages_lookup.csv). The [fold scores](../../results/age_sensitivity_folds.csv) include correct predictions on the originally missing training rows. The check creates no submission and leaves competition inputs intact.

## Kaggle result

[Submission v9](../../results/submission_v9.csv) scored 0.77751 on the public leaderboard (reference 60533231). V7 remains ahead at 0.78229.
