# Titanic experiment plan

## Baseline

Use v2 logistic regression as the starting point for v3. It scored 1.91 percentage points higher on Kaggle despite ranking lower in local validation. Two submissions alone cannot establish why the ranking reversed.

| Version | Model | Local five-fold accuracy | Kaggle public accuracy |
| --- | --- | ---: | ---: |
| v1 | Gradient Boosting | 84.96% | 75.36% |
| v2 | Logistic Regression | 82.71% | 77.27% |

See [the experiment log](results/experiments.csv) for the exact scores, features and Kaggle references. Our first milestone is 80% public accuracy.

## Diagnose the model ranking before changing features

See the [overfitting investigation](investigations/overfitting_investigation/README.md) for the first experiment’s results and what remains open.

Compare v1 Gradient Boosting (`boosting`) and v2 Logistic Regression (`pipe`) using `X` and `y` from `test_v2.py`. Keep hyperparameters and features fixed, including the existing unlabeled ticket counts for FarePerPerson. Use identical splits for both models. Fit a fresh clone of each full pipeline on each training fold so preprocessing learns only from that fold.

### 1. Measure the training and validation gap

- Start with shuffled five-fold `StratifiedKFold` and seed 42. Use `cross_validate` with accuracy, `return_train_score=True` and `error_score="raise"`.
- Record training accuracy, validation accuracy and their difference in percentage points for each fold. Check that mean validation accuracy rounds to 84.96% for boosting and 82.71% for logistic regression. Investigate any mismatch before continuing.
- A larger gap for boosting suggests it fits the training passengers more closely. Check whether that comes at a cost to held-out accuracy in steps 2 and 3.

### 2. Test sensitivity to random splits

- Repeat step 1 with seeds 43 through 46. Include seed 42 in the summary for 25 folds per model.
- For each seed, report mean training and validation accuracy, mean gap, and the standard deviation of validation accuracy across folds.
- Subtract logistic regression accuracy from boosting accuracy on each matched validation fold. Report the mean difference per seed, its range across seeds and how often each model wins or ties. Ranking reversals indicate sensitivity to the split. The folds reuse passengers, so treat these summaries as descriptive.

### 3. Test performance on unseen travel groups

- Build groups without survival labels. Link passengers sharing a nonempty ticket or a family key. Use the trimmed, case-normalized surname before the comma plus exact FamilySize for families larger than one. Solo travelers can still share tickets. Inspect large groups for accidental surname matches.
- Merge links transitively across the passenger list, then select the component IDs for the labeled rows. Use these IDs only for splitting. The existing FamilyGroup column describes size categories and cannot identify individual families.
- Run shuffled five-fold `StratifiedGroupKFold` with seeds 42 through 46. Verify zero group overlap between training and validation, and one validation prediction per passenger per seed. Record fold sizes and survival rates to check class balance.
- Repeat the step 2 summaries. For each model, compare mean grouped accuracy with mean ordinary accuracy. A larger decline for boosting suggests it relies more on patterns shared within groups. This test alone cannot establish leakage or explain the Kaggle scores.

### Outputs and decision

- [Experiment 1](investigations/overfitting_investigation/README.md) records the ten seed-42 scores in `results/overfitting_investigation_folds.csv`.
- [Experiment 2](investigations/repeated_cross_validation/README.md) includes seed 42 alongside four additional seeds. Use its 50 scores for the ordinary cross-validation baseline, counting seed 42 only once.
- [Experiment 3](investigations/group_cross_validation/README.md) added 50 grouped scores. Boosting lost its advantage on unseen groups. Keep diagnostic outputs separate from the submission log.

If boosting consistently has a larger training gap and loses its validation advantage on unseen groups, test shallower trees or larger minimum leaf sizes on the same splits. If boosting stays ahead under both methods, leave the Kaggle reversal unexplained. If rankings vary, keep v2 as the baseline and report the variation. Reuse these splits for the feature experiments below.

## Feature engineering

The [seven-feature comparison](investigations/feature_engineering/README.md) selected Embarked and SexClass for v5. Both ordinary and grouped validation improved across all five seeds. TicketGroupSize alone did not help. The surname-based family count below remains a separate idea.

### Original travel group proposal

1. Reproduce v2 with `.venv/bin/python test_v2.py`. Keep logistic regression and its preprocessing fixed. Use the existing five stratified folds with seed 42 for comparison.
2. Add ticket group size as a separate feature. The existing FarePerPerson already divides fare by this count. Use the same unlabeled ticket counts across train and test.
3. Separately test a family count based on normalized surname and reported family size. Treat solo travelers as individuals. Inspect common surnames for unrelated passengers grouped together. Test both features together only after measuring each separately.
4. Repeat stratified five-fold validation with seeds 42 through 46. Compare each candidate with v2 on identical splits. Record mean accuracy, fold variability and paired differences. Also run StratifiedGroupKFold with passengers connected by ticket or family kept together. This tests how well each model handles unseen groups.
5. Keep survival labels out of v3 features. If later experiments use relatives' survival, generate training features out of fold within each training split. Use only that split's training labels for validation features and a training-only fallback for unseen groups.
6. Prefer a candidate that improves mean accuracy across seeds without a substantial drop on unseen groups. If results are mixed, inspect errors by group size and keep v2 as the baseline.

## Submission workflow

- Preserve the existing v2 feature set as a reproducible option when implementing v3. Wire the chosen features into both validation and submission generation.
- Run `.venv/bin/python make_submission.py --model logistic --features Embarked SexClass` to regenerate the selected candidate. The script writes the next version under `results/` and appends local metrics to the log.
- Check all 418 passenger IDs against `gender_submission.csv`, verify binary predictions, and count changes from v2. Submit after approval and record the Kaggle reference and public score in the matching row.
- Use local comparisons to choose experiments. Reserve the public leaderboard for evaluating selected submissions.

## Later experiments

Test age imputation by title and class using training-fold medians, then CatBoost. Consider an ensemble if out-of-fold errors show that the models correct different mistakes.
