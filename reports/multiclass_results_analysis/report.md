# Multiclass Model Performance and Feature Importance

## Executive summary

- The processed summary contains **175 unique configurations**: 5 cutoffs × 7 feature groups × 5 models. The recorded cutoffs are 20, 40, 60, 80, 100%; feature groups: `all_features`, `assessment_only`, `engagement_assessment`, `engagement_interaction`, `engagement_only`, `interaction_assessment`, `interaction_only`.
- Across the 35 cutoff/feature-group contexts, **XGBoost** has the highest unweighted mean macro F1 (0.717); **XGBoost** has the highest mean ROC-AUC (0.884).
- The strongest individual context is cutoff 100%, `all_features`, `xgb` (mean macro F1 0.933).
- Averaged equally over all model/cutoff rows, `all_features` is -0.013 macro F1 relative to the best single-source group (`assessment_only`, 0.753).
- This overall difference masks model-specific patterns: all features is the best group for RF, XGBoost, Logistic Regression, and Linear SVM; Naive Bayes performs best on assessments alone.
- The result set includes **175 model/configuration rows** across all five model tracks.

## Experiment and metric interpretation

The source summary records 25 trials of stratified 10-fold cross-validation at each cutoff and feature group. Precision, recall, and F1 are macro-averaged across classes within each fold; multiclass ROC-AUC uses one-vs-rest macro averaging. The reported `*_std` values are standard deviations across the 25 trial-level means. Rows are averaged equally across cutoff/feature-group contexts in this report; they are not pooled predictions or independent observations.

The summary files report 1 distinct trial count(s) (25), 1 distinct fold count(s) (10). Where applicable, archived fold records carry `n_estimators=200`. Model rows are `lr, nb, rf, svm_linear, xgb`.

## Overall model performance

Each model’s row below averages its 35 reported context means. `Mean trial SD (F1)` averages the per-context standard deviations across trial-level F1 means; context minima and maxima show how performance varies across cutoffs and feature groups.

| Model | Mean precision | Mean recall | Mean macro F1 | Mean ROC-AUC | Mean trial SD (F1) | Lowest context F1 | Highest context F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.710 | 0.734 | 0.717 | 0.884 | 0.001 | 0.489 | 0.933 |
| Random Forest | 0.695 | 0.716 | 0.702 | 0.869 | 0.001 | 0.446 | 0.919 |
| Logistic Regression | 0.655 | 0.674 | 0.660 | 0.853 | 0.001 | 0.460 | 0.835 |
| Linear SVM | 0.644 | 0.658 | 0.642 | 0.841 | 0.001 | 0.452 | 0.819 |
| Gaussian Naive Bayes | 0.575 | 0.545 | 0.528 | 0.789 | 0.001 | 0.397 | 0.719 |

Model wins across the 35 contexts:

| Metric | Random Forest | XGBoost | Logistic Regression | Gaussian Naive Bayes | Linear SVM |
| --- | --- | --- | --- | --- | --- |
| Macro F1 | 0 | 35 | 0 | 0 | 0 |
| ROC-AUC | 0 | 35 | 0 | 0 | 0 |

## Performance by cutoff with all features

Values are mean ± standard deviation across the 25 trial-level means.

### Macro F1

| Cutoff (%) | Random Forest | XGBoost | Logistic Regression | Gaussian Naive Bayes | Linear SVM |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.700 ± 0.001 | 0.706 ± 0.001 | 0.673 ± 0.000 | 0.504 ± 0.001 | 0.647 ± 0.000 |
| 40 | 0.766 ± 0.001 | 0.776 ± 0.001 | 0.727 ± 0.000 | 0.516 ± 0.001 | 0.713 ± 0.000 |
| 60 | 0.829 ± 0.001 | 0.841 ± 0.001 | 0.778 ± 0.000 | 0.538 ± 0.001 | 0.763 ± 0.000 |
| 80 | 0.873 ± 0.001 | 0.886 ± 0.001 | 0.809 ± 0.000 | 0.562 ± 0.001 | 0.791 ± 0.000 |
| 100 | 0.919 ± 0.000 | 0.933 ± 0.000 | 0.835 ± 0.000 | 0.593 ± 0.000 | 0.819 ± 0.000 |

### ROC-AUC

| Cutoff (%) | Random Forest | XGBoost | Logistic Regression | Gaussian Naive Bayes | Linear SVM |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.878 ± 0.000 | 0.884 ± 0.000 | 0.849 ± 0.000 | 0.765 ± 0.000 | 0.822 ± 0.000 |
| 40 | 0.923 ± 0.000 | 0.930 ± 0.000 | 0.898 ± 0.000 | 0.796 ± 0.000 | 0.884 ± 0.000 |
| 60 | 0.954 ± 0.000 | 0.961 ± 0.000 | 0.930 ± 0.000 | 0.826 ± 0.000 | 0.920 ± 0.000 |
| 80 | 0.972 ± 0.000 | 0.977 ± 0.000 | 0.948 ± 0.000 | 0.843 ± 0.000 | 0.937 ± 0.000 |
| 100 | 0.984 ± 0.000 | 0.988 ± 0.000 | 0.960 ± 0.000 | 0.861 ± 0.000 | 0.951 ± 0.000 |

![Macro F1 by cutoff for the all-features group](figures/f1_by_cutoff_all_features.png)

The error bars are the reported trial standard deviations, not confidence intervals for independent test samples.

## Feature-group comparison

Mean macro F1 by feature group and model, averaged equally across the five cutoffs:

| Feature group | Random Forest | XGBoost | Logistic Regression | Gaussian Naive Bayes | Linear SVM |
| --- | --- | --- | --- | --- | --- |
| all_features | 0.817 | 0.829 | 0.764 | 0.543 | 0.747 |
| assessment_only | 0.799 | 0.807 | 0.750 | 0.665 | 0.743 |
| engagement_assessment | 0.817 | 0.828 | 0.763 | 0.543 | 0.745 |
| engagement_interaction | 0.591 | 0.599 | 0.551 | 0.447 | 0.523 |
| engagement_only | 0.590 | 0.597 | 0.547 | 0.437 | 0.513 |
| interaction_assessment | 0.802 | 0.815 | 0.753 | 0.646 | 0.745 |
| interaction_only | 0.500 | 0.544 | 0.488 | 0.419 | 0.477 |

Best mean-F1 feature group for each model:

| Model | Best mean-F1 group | Mean macro F1 | Mean ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | all_features | 0.764 | 0.917 |
| Gaussian Naive Bayes | assessment_only | 0.665 | 0.840 |
| Random Forest | all_features | 0.817 | 0.942 |
| Linear SVM | all_features | 0.747 | 0.903 |
| XGBoost | all_features | 0.829 | 0.948 |

![Mean macro F1 by model and feature group](figures/f1_by_feature_group_and_model.png)

The feature groups are intentionally overlapping. In particular, `engagement_only` includes broad VLE aggregates such as `total_vle_clicks`, `vle_event_count`, and `active_vle_days`, which include forum and collaborative activity. It is therefore not a purely non-interaction signal.

## Random Forest feature importance

To make feature scores comparable, the global ranking below uses only the `all_features` group and averages each feature’s RF impurity importance across the five cutoffs. Across-cutoff SD describes sensitivity to course cutoff; `Top-10 cutoffs` counts how often the feature is among the ten largest importances.

| Feature | Mean importance (%) | Across-cutoff SD (pp) | Top-10 cutoffs |
| --- | --- | --- | --- |
| first_score | 19.67 | 3.91 | 100% |
| assessment_count | 10.28 | 4.86 | 80% |
| score_change | 7.64 | 1.89 | 100% |
| mean_score | 4.90 | 1.58 | 100% |
| max_score | 4.77 | 1.15 | 100% |
| active_vle_days | 4.70 | 0.56 | 100% |
| weighted_mean_score | 4.02 | 0.81 | 80% |
| min_score | 3.93 | 0.47 | 100% |
| vle_event_count | 3.55 | 0.46 | 60% |
| std_score | 3.21 | 0.76 | 60% |
| vle_clicks_homepage | 3.16 | 0.40 | 40% |
| latest_score | 3.09 | 0.51 | 60% |
| engagement_clicks | 2.97 | 0.42 | 0% |
| total_vle_clicks | 2.84 | 0.42 | 0% |
| vle_clicks_resource | 2.27 | 1.09 | 20% |

Top three full-model RF features by cutoff:

| Cutoff (%) | Top 3 RF features |
| --- | --- |
| 20 | first_score, max_score, mean_score |
| 40 | first_score, score_change, assessment_count |
| 60 | first_score, assessment_count, score_change |
| 80 | first_score, assessment_count, score_change |
| 100 | first_score, assessment_count, score_change |

Top three RF features within each feature group, averaged across cutoffs:

| Feature group | Top 3 RF features (mean importance across cutoffs) |
| --- | --- |
| all_features | first_score (19.7%), assessment_count (10.3%), score_change (7.6%) |
| assessment_only | first_score (26.4%), assessment_count (17.4%), score_change (9.9%) |
| engagement_assessment | first_score (19.7%), assessment_count (10.3%), score_change (7.9%) |
| engagement_interaction | active_vle_days (10.8%), vle_event_count (8.6%), vle_clicks_homepage (7.6%) |
| engagement_only | active_vle_days (11.9%), vle_event_count (10.2%), total_vle_clicks (9.4%) |
| interaction_assessment | first_score (21.3%), assessment_count (13.7%), score_change (9.2%) |
| interaction_only | interaction_click_share (38.9%), interaction_clicks (22.4%), vle_clicks_forumng (20.7%) |

![Top Random Forest features in the all-features group](figures/rf_top_features_all_features.png)

Impurity-based importance is descriptive, can distribute or inflate importance among correlated predictors, and does not establish that a feature causes risk. The ranking is conditional on the RF model, feature set, and this dataset.

## Fold archive and consistency audit

- Processed summary: 175 rows, 0 duplicate configuration keys.
- Archive progress: 175/175 configurations marked complete.
- Valid fold JSON records present: 42,750. The progress file expects 43,750 fold records.
- Fold-level metric means and trial standard deviations reconcile with the processed summary for 171 archived configurations; maximum absolute difference: 3.33e-16.
- The archive’s progress file marks configurations complete even when detailed fold files are absent for these combinations:
- cutoff 20%, `engagement_interaction`, `rf`: 0/250 fold files (progress marks complete=True)
- cutoff 20%, `engagement_interaction`, `xgb`: 0/250 fold files (progress marks complete=True)
- cutoff 20%, `engagement_interaction`, `lr`: 0/250 fold files (progress marks complete=True)
- cutoff 20%, `engagement_interaction`, `nb`: 0/250 fold files (progress marks complete=True)

The processed aggregate summary still includes all 175 configurations, so the descriptive score tables above cover the complete published result set. The detailed archive supports fold-level fit-time analysis and mean/std reconciliation for the configurations whose fold files are present; it does not support paired trial/fold reanalysis for the four missing combinations.

## Per-fold runtime

`fit_seconds` measures each fold’s preprocessing, fit, and scoring work as recorded by the runner. These are per-fold durations, not total experiment wall time; parallel fold tasks overlap. Runtime statistics use only fold records present in the archive.

| Model | Archived folds | Mean seconds | Median seconds | 90th percentile seconds |
| --- | --- | --- | --- | --- |
| Logistic Regression | 8500 | 2.02 | 1.76 | 3.38 |
| Gaussian Naive Bayes | 8500 | 0.84 | 0.87 | 1.58 |
| Random Forest | 8500 | 27.14 | 23.12 | 44.55 |
| Linear SVM | 8750 | 1.34 | 0.80 | 3.34 |
| XGBoost | 8500 | 6.26 | 5.70 | 10.26 |

![Per-fold processing and model time by model](figures/per_fold_fit_time_by_model.png)

## Limitations

- These results are repeated cross-validation estimates on one processed dataset; they do not measure performance on an external cohort or deployment setting.
- The standard deviations summarize trial-level CV means. No significance tests are reported; repeated splits share observations and should not be treated as independent samples.
- The four missing fold-shard groups limit fold-level auditing/runtime comparisons, although all aggregate configurations are present in the processed summary.
- RF impurity importance is not causal and can be unstable under correlated features.

## Reproduce this report

From the repository root, run:

```powershell
python -m src.analysis.analyze_multiclass_results
```

Optional input/output paths are available through `--summary`, `--importance`, `--archive`, and `--out-dir`.
