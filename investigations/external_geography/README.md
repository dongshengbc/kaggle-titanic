# Do historical hometown and destination fields improve v7?

The strongest geographic addition for unseen groups was an indicator for passengers on other tickets with the same reported route. Adding this to v7 with historical ages gained 0.29 percentage points on grouped folds and lost 0.03 on ordinary folds compared with ages alone. It changed three test predictions relative to ages alone. The larger improvement over unmodified v7 comes mostly from filling missing ages.

| Inputs added to v7 | Ordinary accuracy | Grouped accuracy | Changes from v7 |
| --- | ---: | ---: | ---: |
| None | 84.53% | 82.69% | 0 |
| Home region | 84.46% | 82.67% | 4 |
| Destination region | 84.48% | 82.98% | 3 |
| Same city | 84.44% | 82.65% | 1 |
| Shared route | 84.61% | 82.86% | 4 |
| All geography | 84.58% | 82.96% | 5 |
| Historical ages | 84.75% | 83.39% | 7 |
| Ages and destination | 84.70% | 83.63% | 13 |
| Ages and shared route | 84.71% | 83.68% | 8 |
| Ages and all geography | 84.71% | 83.68% | 11 |

## Data and limitations

The [derived features](../../results/external_geography_features.csv) adapt Hometown and Destination from Pavlo Fesenko's [Titanic Extended](https://www.kaggle.com/datasets/pavlofesenko/titanic-extended), based on the [Wikipedia passenger list](https://en.wikipedia.org/wiki/Passengers_of_the_RMS_Titanic), under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Retain attribution and share alike for adaptations. Matching required both the exact competition name and ID, separately by split. No external survival, body, lifeboat or wiki ID field was loaded. See [age provenance](../age_sensitivity/README.md) for the 261 supplemental ages.

- Home region describes the reported residence. It cannot establish nationality. Region values are normalized text categories, and historical borders vary.
- Destination region splits New York State from the rest of the US and keeps other countries. Both region features pool levels with fewer than ten outer training rows.
- Same city compares the first location token and the reported country. City names can be ambiguous.
- Shared route requires another ticket with the same normalized home city, home region and intended destination in the unlabeled manifest. Of 418 test passengers, 171 matched, 231 had no match and 16 had insufficient information. Matching routes may be coincidental. Grouped validation separates ticket and family groups, but passengers sharing routes can appear in different folds.

Geography is added to the logistic half of v7. The historical age variants update age and derived relationships in both branches. Every variant retains the same group consensus rule. We verified the original predictions against all 418 submitted v7 rows. The 100 folds use five folds per method per seed (107–116). The combination runs reused these splits after screening individual features. These are exploratory results, not an independent leaderboard estimate.

## Reproduce

Run from the project root using the saved derived features and age lookup.

```bash
.venv/bin/python -B -m investigations.external_geography.run
.venv/bin/python -B -m unittest investigations.external_geography.test_run
```

To regenerate the geography file, append `--archive /path/to/titanic-extended.zip` to the first command. See the [matching investigation](../missing_ages/README.md) for the public download command. The [summary](../../results/external_geography_summary.csv) lists paired changes from v7 in percentage points, [fold scores](../../results/external_geography_folds.csv) use fractions, and [test predictions](../../results/external_geography_predictions.csv) compare models without uploading anything.
