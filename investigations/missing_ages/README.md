# Historical age lookup

The [missing-only lookup](../../results/missing_ages_lookup.csv) supplies a reported age for 259 of the 263 blank ages (98.5%). Its only fields are `PassengerId` and `AgeHistorical`. These are historical estimates, with no inferred values substituted where the secondary source also lacks an age.

| Original file | Missing | Historical age available | Unresolved |
| --- | ---: | ---: | ---: |
| train.csv | 177 | 173 | 4 |
| test.csv | 86 | 86 | 0 |

The four unfilled training IDs are 43, 348, 421 and 558. The age estimates range from 2 to 69 years. Both original files are unchanged.

## Source and limitations

Pavlo Fesenko's [Titanic extended dataset (Kaggle + Wikipedia)](https://www.kaggle.com/datasets/pavlofesenko/titanic-extended) attributes its additional fields to the [Wikipedia passenger list](https://en.wikipedia.org/wiki/Passengers_of_the_RMS_Titanic) as of February 2019. The downloaded train and test archive entries are dated 18 October 2019. The lookup is a filtered and renamed adaptation of that dataset, distributed under its [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) terms. Retain this attribution, source and license notice with the lookup and apply share-alike terms when sharing adaptations. Check competition and licensing conditions before using an external source in a submission.

The [matching code](run.py) requires an exact, one-to-one match on both original passenger ID and original name within each split. All 1,309 records passed. This checks alignment with the competition files. The historical age attribution depends on the publisher's prior linkage to Wikipedia and has not been independently verified against birth records.

| Known in both sources | Compared | Exact match | Within one year | More than five years apart |
| --- | ---: | ---: | ---: | ---: |
| Train | 714 | 555 | 628 | 28 |
| Test | 329 | 251 | 288 | 18 |

Across 1,043 comparisons, 87.8% agree within one year. The discrepancies make this a sensitivity experiment. Keep the original known ages and use fold-trained imputation for unresolved cases. Recompute any dependent age features consistently in each experiment.

## Reproduction

Run from the repository root with Kaggle CLI access. The temporary archive contains unrelated fields. The script loads only ID, original name and age from each file and never extracts the raw CSVs to disk. Do not pass the archive to modeling code.

```bash
age_dir=$(mktemp -d)
.venv/bin/kaggle datasets download -d pavlofesenko/titanic-extended -p "$age_dir"
.venv/bin/python -B -m investigations.missing_ages.run "$age_dir/titanic-extended.zip"
```

The script writes the age lookup and prints coverage and source-agreement diagnostics. This investigation makes no predictions or submissions.
