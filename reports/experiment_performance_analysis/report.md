# Binary and Multiclass Performance and Feature Importance

## Scope and source data

This report combines the completed binary experiments with the complete multiclass ablation results. Binary summary and trial records are copied from `origin/feature/binary-experiments` at `af2c4b292eb6c737dba1962da21118d744d20a1c`. Fold metrics and permutation-importance files were added by teammate commit `0f18b187d7061fe4ea2eecde2ec9ce49a079941d`. Multiclass summaries and Random Forest feature importances come from the current `main` result files, with the regenerated archive fix `d09c099`.

Binary results cover 5 models × 5 cutoffs, with 25 repeated stratified 10-fold trials per context. Binary precision, recall, and F1 are for the at-risk class (`at_risk=1`, fail or withdraw); ROC-AUC uses at-risk scores. Each reported trial is a mean over its 10 validation folds. Multiclass results cover 5 cutoffs × 7 feature groups × 5 models, with 25 trials × 10 folds per context; precision, recall, and F1 are macro-averaged, and ROC-AUC is macro one-vs-rest. The two tasks are reported separately because their target classes and F1 averaging differ.

## Binary performance

The binary runner predicts `at_risk=1` for students who fail or withdraw. It uses the all-features group at all five cutoffs. Across those cutoff contexts, **XGBoost** has the highest mean at-risk-class F1 (0.870). The table averages the five cutoff means equally; `Mean trial SD (F1)` is the mean of the within-context standard deviations across 25 trial-level CV means.

| Model | Mean precision | Mean recall | Mean at-risk F1 | Mean ROC-AUC | Mean trial SD (F1) |
| --- | --- | --- | --- | --- | --- |
| XGBoost | 0.911 | 0.834 | 0.870 | 0.936 | 0.001 |
| Random Forest | 0.905 | 0.825 | 0.863 | 0.930 | 0.001 |
| Logistic Regression | 0.870 | 0.826 | 0.848 | 0.916 | 0.000 |
| Linear SVM | 0.847 | 0.849 | 0.848 | 0.915 | 0.000 |
| Gaussian Naive Bayes | 0.653 | 0.909 | 0.760 | 0.847 | 0.000 |

### Binary metrics by cutoff

Values show mean ± standard deviation across 25 trial-level CV means.

#### At-risk-class F1

| Cutoff (%) | Logistic Regression | Gaussian Naive Bayes | Random Forest | Linear SVM | XGBoost |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.765 ± 0.000 | 0.726 ± 0.000 | 0.775 ± 0.001 | 0.768 ± 0.001 | 0.782 ± 0.001 |
| 40 | 0.811 ± 0.000 | 0.739 ± 0.000 | 0.829 ± 0.001 | 0.815 ± 0.000 | 0.838 ± 0.000 |
| 60 | 0.862 ± 0.000 | 0.763 ± 0.000 | 0.875 ± 0.001 | 0.861 ± 0.000 | 0.884 ± 0.001 |
| 80 | 0.891 ± 0.000 | 0.779 ± 0.000 | 0.903 ± 0.000 | 0.887 ± 0.000 | 0.910 ± 0.000 |
| 100 | 0.910 ± 0.000 | 0.792 ± 0.000 | 0.933 ± 0.000 | 0.907 ± 0.000 | 0.939 ± 0.000 |

#### Precision

| Cutoff (%) | Logistic Regression | Gaussian Naive Bayes | Random Forest | Linear SVM | XGBoost |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.785 ± 0.000 | 0.619 ± 0.000 | 0.821 ± 0.001 | 0.771 ± 0.001 | 0.829 ± 0.001 |
| 40 | 0.848 ± 0.000 | 0.628 ± 0.000 | 0.884 ± 0.001 | 0.822 ± 0.001 | 0.893 ± 0.001 |
| 60 | 0.884 ± 0.000 | 0.653 ± 0.000 | 0.918 ± 0.001 | 0.857 ± 0.001 | 0.923 ± 0.001 |
| 80 | 0.907 ± 0.000 | 0.672 ± 0.000 | 0.937 ± 0.001 | 0.876 ± 0.001 | 0.942 ± 0.001 |
| 100 | 0.928 ± 0.000 | 0.692 ± 0.000 | 0.963 ± 0.000 | 0.907 ± 0.001 | 0.966 ± 0.000 |

#### Recall

| Cutoff (%) | Logistic Regression | Gaussian Naive Bayes | Random Forest | Linear SVM | XGBoost |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.745 ± 0.000 | 0.878 ± 0.000 | 0.735 ± 0.001 | 0.765 ± 0.002 | 0.739 ± 0.001 |
| 40 | 0.777 ± 0.000 | 0.899 ± 0.000 | 0.779 ± 0.001 | 0.808 ± 0.002 | 0.789 ± 0.001 |
| 60 | 0.841 ± 0.000 | 0.917 ± 0.000 | 0.836 ± 0.001 | 0.864 ± 0.001 | 0.848 ± 0.001 |
| 80 | 0.876 ± 0.000 | 0.926 ± 0.000 | 0.871 ± 0.001 | 0.899 ± 0.001 | 0.880 ± 0.001 |
| 100 | 0.893 ± 0.000 | 0.927 ± 0.000 | 0.904 ± 0.001 | 0.908 ± 0.001 | 0.913 ± 0.001 |

#### ROC-AUC

| Cutoff (%) | Logistic Regression | Gaussian Naive Bayes | Random Forest | Linear SVM | XGBoost |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.837 ± 0.000 | 0.771 ± 0.000 | 0.855 ± 0.000 | 0.837 ± 0.000 | 0.862 ± 0.000 |
| 40 | 0.894 ± 0.000 | 0.814 ± 0.000 | 0.909 ± 0.000 | 0.894 ± 0.000 | 0.917 ± 0.000 |
| 60 | 0.931 ± 0.000 | 0.860 ± 0.000 | 0.944 ± 0.000 | 0.931 ± 0.000 | 0.950 ± 0.000 |
| 80 | 0.952 ± 0.000 | 0.885 ± 0.000 | 0.963 ± 0.000 | 0.951 ± 0.000 | 0.968 ± 0.000 |
| 100 | 0.964 ± 0.000 | 0.904 ± 0.000 | 0.978 ± 0.000 | 0.963 ± 0.000 | 0.982 ± 0.000 |

Top at-risk-class F1 model by cutoff:

| Cutoff (%) | Top model | Mean at-risk F1 |
| --- | --- | --- |
| 20 | XGBoost | 0.782 |
| 40 | XGBoost | 0.838 |
| 60 | XGBoost | 0.884 |
| 80 | XGBoost | 0.910 |
| 100 | XGBoost | 0.939 |

![At-risk-class F1 by cutoff](figures/binary_f1_by_cutoff.png)

![Binary F1 heatmap by model and cutoff](figures/binary_f1_model_cutoff_heatmap.png)

The binary trial file contains 625 rows, with 25 trial means for each of 25 model/cutoff contexts. Its aggregate means and population standard deviations match `summary.csv` within 1e-10. The new fold file contains 6,250 records; averaging its ten folds within each trial reproduces `all_trials.csv` with maximum metric difference 2.22e-16.

## Multiclass performance

Across the 35 cutoff/feature-group contexts, **XGBoost** has the highest mean macro F1 (0.717). The detailed cutoff, feature-group, and model comparisons are in [the multiclass report](../multiclass_results_analysis/report.md).

| Model | Mean precision | Mean recall | Mean macro F1 | Mean ROC-AUC | Mean trial SD (F1) |
| --- | --- | --- | --- | --- | --- |
| XGBoost | 0.710 | 0.734 | 0.717 | 0.884 | 0.001 |
| Random Forest | 0.695 | 0.716 | 0.702 | 0.869 | 0.001 |
| Logistic Regression | 0.655 | 0.674 | 0.660 | 0.853 | 0.001 |
| Linear SVM | 0.644 | 0.658 | 0.642 | 0.841 | 0.001 |
| Gaussian Naive Bayes | 0.575 | 0.545 | 0.528 | 0.789 | 0.001 |

## Feature importance

The binary teammate update provides fold-level permutation importance for all five models: 36 features × 5 cutoffs × 250 folds per model/cutoff, using three permutations on each held-out fold and ROC-AUC decrease as the importance measure. The table below averages importance equally across the five cutoffs; top-10 cutoff share summarizes ranking consistency. Positive values indicate ROC-AUC loss when a feature is shuffled; near-zero or negative values indicate little incremental contribution in this setup.

| Model | Feature | Mean ROC-AUC drop | Across-cutoff SD | Top-10 cutoff share |
| --- | --- | --- | --- | --- |
| Logistic Regression | assessment_count | 0.2518 | 0.0661 | 100% |
| Logistic Regression | latest_score | 0.2234 | 0.1415 | 80% |
| Logistic Regression | score_change | 0.1883 | 0.1174 | 80% |
| Logistic Regression | first_score | 0.1654 | 0.1296 | 80% |
| Logistic Regression | weighted_mean_score | 0.0407 | 0.0141 | 100% |
| Gaussian Naive Bayes | assessment_count | 0.0339 | 0.0102 | 100% |
| Gaussian Naive Bayes | vle_clicks_ouwiki | 0.0175 | 0.0106 | 60% |
| Gaussian Naive Bayes | vle_clicks_questionnaire | 0.0169 | 0.0049 | 100% |
| Gaussian Naive Bayes | vle_clicks_oucontent | 0.0163 | 0.0027 | 100% |
| Gaussian Naive Bayes | active_vle_days | 0.0150 | 0.0017 | 100% |
| Random Forest | assessment_count | 0.1224 | 0.0722 | 100% |
| Random Forest | active_vle_days | 0.0166 | 0.0036 | 100% |
| Random Forest | weighted_mean_score | 0.0083 | 0.0018 | 100% |
| Random Forest | mean_score | 0.0049 | 0.0014 | 100% |
| Random Forest | vle_clicks_url | 0.0046 | 0.0058 | 40% |
| Linear SVM | latest_score | 0.2470 | 0.2110 | 80% |
| Linear SVM | score_change | 0.2154 | 0.1723 | 80% |
| Linear SVM | assessment_count | 0.2089 | 0.0685 | 100% |
| Linear SVM | first_score | 0.1957 | 0.1724 | 80% |
| Linear SVM | min_score | 0.0434 | 0.0732 | 60% |
| XGBoost | assessment_count | 0.2313 | 0.1015 | 100% |
| XGBoost | active_vle_days | 0.0588 | 0.0364 | 100% |
| XGBoost | weighted_mean_score | 0.0171 | 0.0044 | 100% |
| XGBoost | vle_clicks_page | 0.0083 | 0.0068 | 100% |
| XGBoost | vle_clicks_oucontent | 0.0054 | 0.0019 | 80% |

![Binary permutation importance across models](figures/binary_permutation_importance_by_model.png)

The across-cutoff rankings are available in `binary_permutation_importance_ranked.csv`; per-cutoff summaries and fold-level permutation records are retained in `data/processed/binary_importance/permutation_importances_summary.csv` and `data/processed/binary_importance/permutation_importances.csv`. Native importance summaries are also available for binary RF and XGBoost, but those model-specific scores are not used for cross-model comparison. The multiclass ranking below uses the `all_features` group and averages RF impurity importance across five cutoffs.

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

Top RF features by feature group:

| Feature group | Top RF features across cutoffs |
| --- | --- |
| all_features | first_score (19.7%), assessment_count (10.3%), score_change (7.6%) |
| assessment_only | first_score (26.4%), assessment_count (17.4%), score_change (9.9%) |
| engagement_assessment | first_score (19.7%), assessment_count (10.3%), score_change (7.9%) |
| engagement_interaction | active_vle_days (10.4%), vle_event_count (8.4%), vle_clicks_homepage (7.7%) |
| engagement_only | active_vle_days (11.9%), vle_event_count (10.2%), total_vle_clicks (9.4%) |
| interaction_assessment | first_score (21.3%), assessment_count (13.7%), score_change (9.2%) |
| interaction_only | interaction_click_share (38.9%), interaction_clicks (22.4%), vle_clicks_forumng (20.7%) |

See the [detailed multiclass feature-importance analysis](../multiclass_results_analysis/report.md#random-forest-feature-importance) for rankings within each cutoff and feature group. Impurity importance is descriptive, may split or inflate scores among correlated predictors, and is not causal.

## Multiclass fold archive audit

- Summary: 175 rows; 0 duplicate context keys.
- Archive progress: 175/175 configurations marked complete.
- Fold records: 43,750 valid records; 43,750 expected; 0 missing.
- Configurations with missing fold records: 0.
- Detailed per-fold metric reconciliation and runtime calculations are in the [multiclass report](../multiclass_results_analysis/report.md).

## Interpretation limits

- These are repeated cross-validation results on one processed dataset, not external-cohort or deployment estimates.
- Trial standard deviations describe variability across repeated CV trial means. They are not confidence intervals, and repeated splits reuse observations.
- Binary and multiclass metric values should not be compared as if they measured identical tasks; binary F1 is for the at-risk class, while multiclass F1 is macro-averaged.
- Permutation importance can be diluted among correlated predictors and describes model reliance, not causation. The native tree importances use different scales from permutation scores and are not cross-model comparable.

## Reproduce

From the repository root, regenerate both this report and the detailed multiclass report with:

```powershell
python -m src.analysis.analyze_experiment_results
```

The binary summary and trial CSVs are committed alongside this report. Importance source files are in `data/processed/binary_importance/`; the multiclass source files are `data/processed/multiclass_all_ablation_summary.csv`, `data/processed/multiclass_rf_feature_importances.csv`, and `data/archives/multiclass_results_complete.tar.gz`.
