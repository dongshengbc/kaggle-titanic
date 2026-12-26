# Titanic experiment plan

## Baseline

Use v2 logistic regression as the starting point for v3. It scored 1.91 percentage points higher on Kaggle despite ranking lower in local validation. Two submissions alone cannot establish why the ranking reversed.

| Version | Model | Local five-fold accuracy | Kaggle public accuracy |
| --- | --- | ---: | ---: |
| v1 | Gradient Boosting | 84.96% | 75.36% |
| v2 | Logistic Regression | 82.71% | 77.27% |

See [the experiment log](results/experiments.csv) for the exact scores, features and Kaggle references. Our first milestone is 80% public accuracy.

## v3 — Do travel groups improve predictions?

1. Reproduce v2 with `.venv/bin/python test_v2.py`. Keep logistic regression and its preprocessing fixed. Use the existing five stratified folds with seed 42 for comparison.
2. Add ticket group size as a separate feature. The existing FarePerPerson already divides fare by this count. Use the same unlabeled ticket counts across train and test.
3. Separately test a family count based on normalized surname and reported family size. Treat solo travelers as individuals. Inspect common surnames for unrelated passengers grouped together. Test both features together only after measuring each separately.
4. Repeat stratified five-fold validation with seeds 42 through 46. Compare each candidate with v2 on identical splits. Record mean accuracy, fold variability and paired differences. Also run StratifiedGroupKFold with passengers connected by ticket or family kept together. This tests how well each model handles unseen groups.
5. Keep survival labels out of v3 features. If later experiments use relatives' survival, generate training features out of fold within each training split. Use only that split's training labels for validation features and a training-only fallback for unseen groups.
6. Prefer a candidate that improves mean accuracy across seeds without a substantial drop on unseen groups. If results are mixed, inspect errors by group size and keep v2 as the baseline.

## Submission workflow

- Preserve the existing v2 feature set as a reproducible option when implementing v3. Wire the chosen features into both validation and submission generation.
- Run `.venv/bin/python make_submission.py --model logistic` once the candidate is selected. The script writes the next version under `results/` and appends local metrics to the log.
- Check all 418 passenger IDs against `gender_submission.csv`, verify binary predictions, and count changes from v2. Submit after approval and record the Kaggle reference and public score in the matching row.
- Use local comparisons to choose experiments. Reserve the public leaderboard for evaluating selected submissions.

## Later experiments

Test age imputation by title and class using training-fold medians, then CatBoost. Consider an ensemble if out-of-fold errors show that the models correct different mistakes.
