# Novartis Breast Cancer

Work from this directory for the [Kaggle competition](https://www.kaggle.com/competitions/novartis-breastcancer). The parent directory contains unrelated Titanic files with overlapping filenames. Use explicit paths.

## Data

Keep downloaded files local and treat `data/raw/` as read-only. The Kaggle CLI is available in the parent virtual environment. To reproduce the download from a clean checkout, run

```sh
../.venv/bin/kaggle competitions download -c novartis-breastcancer -p data
unzip -n data/novartis-breastcancer.zip -d data/raw
../.venv/bin/kaggle competitions pages novartis-breastcancer --content --format json > data/pages.json
```

Consult `data/pages.json` for the data dictionary, evaluation, rules and notebook requirements. Check Kaggle for updates before submitting.

- `train.csv` contains 1,146 patients and 295 columns. Use `PROGRESSDAY` as survival time and `PROGRESS` as the event indicator. Exclude both from features.
- `test.csv` contains six synthetic patients for pipeline checks. Kaggle replaces the test files and sample submission during scoring. Read all IDs and row counts at runtime.
- Each split has ECG, ECOG, PriorMED, PriorRAD, PriorSUR, QS1, QS2 and VS CSVs in its own subdirectory. Read `USUBJID` as a string. Aggregate repeated records by patient before left joins. Verify that patient IDs remain unique and no patients disappear.

## Modeling and validation

Predict progression risk using information available through Day 99. Higher scores mean earlier progression. Respect censoring and fit preprocessing within each patient-level validation fold.

Kaggle averages Harrell's C-index equally across the two study types. Within each group use `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`. Training covers only observational patients (`STUDYTYPE = 2`). Report local validation as an estimate for that group alone.

Check the data dictionary before dropping constant columns. Some study-specific aliases are active only in the clinical trial cohort. Handle missing measurements and unseen categories during inference.

## Submission

Use a configurable input directory for local and Kaggle runs. Align predictions by `USUBJID` to the runtime `sample_submission.csv`. Check exact ID coverage, unique rows and finite predictions. Write `submission.csv` with columns `USUBJID,prediction` and no index.

Submit through a Kaggle Notebook with internet disabled and a maximum runtime of nine hours on CPU or GPU. Test the entire pipeline offline before submission.
