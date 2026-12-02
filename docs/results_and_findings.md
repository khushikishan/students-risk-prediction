# Results and Findings

## 1. Overview

This section summarizes the results of the binary and multiclass at-risk student prediction experiments using the OULAD dataset.

We compared five classification models across five course completion cutoffs (20%, 40%, 60%, 80% and 100%). We also examined how different feature groups affected performance and which individual features were most important.

The visualizations are saved in the `figures/` directory.

## 2. Model Performance Across Course Cutoffs

All five models improved as more course information became available.

### Binary Classification

XGBoost achieved the highest F1-score at every cutoff, increasing from **0.7816 at 20% to 0.9386 at 100%**. Random Forest was consistently the second-best model, improving from 0.7754 to 0.9325.

Logistic Regression and SVM also performed well, with final F1-scores of 0.9098 and 0.9073 respectively.

Naive Bayes had the lowest F1-score throughout the course, although it achieved the highest recall. This suggests that it was more likely to identify at-risk students, but also produced more false positives.

The biggest improvement for most models occurred as more assessment information became available.

### Multiclass Classification

The multiclass results showed a similar pattern.

XGBoost achieved the highest macro F1-score at every cutoff, increasing from **0.7063 at 20% to 0.9331 at 100%**. Random Forest followed closely, improving from 0.7002 to 0.9189.

Logistic Regression and SVM also improved consistently, while Naive Bayes performed considerably worse than the other models.

The results suggest that tree-based models were particularly effective at handling the relationships between student performance, engagement and interaction features.

**Figures:** `figures/binary/` and `figures/multiclass/`

## 3. Early Prediction Performance

Although the models achieved their best performance at 100% course completion, predictions made at that stage have limited usefulness for early intervention.

At the 20% cutoff, XGBoost already achieved:

| Task | F1-score |
|---|---:|
| Binary classification | 0.7816 |
| Multiclass classification (macro F1) | 0.7063 |

This indicates that useful predictive information is available relatively early in the course.

By the 40% and 60% cutoffs, performance improved further while still leaving some time for possible intervention.

However, the best cutoff cannot be determined from F1-score alone. Identifying an at-risk student earlier may be more useful than obtaining a slightly more accurate prediction later.

## 4. Feature Group Comparison

We compared seven feature configurations to understand how engagement, interaction and assessment information contributed to prediction performance.

Assessment was the strongest individual feature group at every cutoff.

At 20%, assessment-only features achieved an average multiclass macro F1-score of **0.6490**, compared with 0.4876 for engagement and 0.4488 for interaction.

At 100%, these values increased to:

| Feature Group | Mean Macro F1-score |
|---|---:|
| Assessment | 0.8319 |
| Engagement | 0.5807 |
| Interaction | 0.5199 |
| All features | 0.8200 |

Interestingly, using all features did not always produce the best results.

Across the 25 model and cutoff combinations, all features performed best in 15 cases, assessment-only in six cases, engagement with assessment in three cases, and interaction with assessment in one case.

This shows that adding more features does not guarantee better performance. Some features may contain overlapping information or introduce additional noise, depending on the model.

**Figures:** `figures/feature_groups/`

## 5. Feature Group Contribution

We measured feature group contribution by comparing the all-features model against a model trained without the selected group.

Removing assessment caused the largest decrease in average F1-score at every cutoff.

| Feature Group | Contribution at 20% | Contribution at 100% |
|---|---:|---:|
| Assessment | +15.23 percentage points | +23.40 percentage points |
| Engagement | +0.03 percentage points | -1.46 percentage points |
| Interaction | -0.13 percentage points | +0.32 percentage points |

Assessment became increasingly important as the course progressed.

Engagement had a slightly negative average contribution at later cutoffs, meaning that some models performed better without those features when assessment and interaction were already included.

Interaction had a relatively small average contribution.

This does not necessarily mean that engagement and interaction features are unhelpful. They may contain information already captured by assessment features, and their effects differ between models.

**Figures:** `figures/feature_contribution/`

## 6. Individual Feature Importance

Permutation importance was calculated for the binary models using the decrease in validation ROC-AUC when each feature was shuffled.

The results show that assessment and engagement features are both useful, although their relative importance changes throughout the course.

### At 20% Course Completion

| Model | Most Important Feature | Mean ROC-AUC Decrease |
|---|---|---:|
| LR | `assessment_count` | 0.1515 |
| SVM | `min_score` | 0.1738 |
| NB | `assessment_count` | 0.0196 |
| RF | `assessment_count` | 0.0245 |
| XGBoost | `assessment_count` | 0.0562 |

Four of the five models ranked `assessment_count` highest, while SVM ranked `min_score` highest.

Other important features included `active_vle_days`, `weighted_mean_score`, `mean_score` and different categories of VLE clicks.

This suggests that both assessment performance and learning activity provide useful information early in the course.

### At 100% Course Completion

| Model | Most Important Feature | Mean ROC-AUC Decrease |
|---|---|---:|
| LR | `assessment_count` | 0.2974 |
| SVM | `assessment_count` | 0.2963 |
| NB | `assessment_count` | 0.0415 |
| RF | `assessment_count` | 0.1846 |
| XGBoost | `assessment_count` | 0.3048 |

At the final cutoff, `assessment_count` was the most important feature for every model.

For Logistic Regression, other important features included `latest_score`, `score_change` and `first_score`.

Random Forest and XGBoost continued to use engagement information, particularly `active_vle_days`, although its importance was much lower than `assessment_count`.

Naive Bayes relied more on individual VLE activity features than the other models.

Overall, assessment-related information became more influential as the course progressed.

Permutation importance measures the effect of shuffling a feature in a fitted model. It does not establish that a feature causes student outcomes, and correlated features may share predictive information.

**Figures:** `figures/feature_importance/`

## 7. Feature Engineering Tradeoffs

The experiments highlighted several tradeoffs in how student information was represented.

### Assessment Features

Assessment features were the strongest predictors across the experiments.

Features such as assessment count, average scores, latest scores and changes in performance provide direct information about academic progress.

However, assessment information is closely related to the final outcomes being predicted. This makes it important to ensure that only assessments available by the selected cutoff are used.

Assessment submission dates were used to approximate when scores became available, although actual grading may have occurred later.

### Engagement Features

Engagement features describe how students interact with course materials, including VLE clicks and active learning days.

These features were useful at early cutoffs, particularly `active_vle_days`.

However, a high number of clicks does not necessarily mean that a student understands the material. Some students may generate more activity because they are struggling, while others may study effectively with fewer interactions.

Engagement features therefore provide useful behavioural information but should not be treated as direct measures of academic performance.

### Interaction Features

Interaction features contributed less to average model performance than assessment features.

One possible explanation is that some interaction information overlaps with general engagement behaviour.

Nevertheless, interaction patterns may still be useful for individual students or particular models, even when their average contribution is small.

### Combining Feature Groups

Using all features produced the best results in most model and cutoff combinations, but not all of them.

For Naive Bayes, assessment-only features consistently performed better.

This suggests that feature selection should depend on the model rather than assuming that the largest possible feature set is always preferable.

## 8. Main Findings

The main findings from the experiments are:

1. **XGBoost and Random Forest performed best overall**, especially at later course cutoffs.
2. **Prediction performance improved as more course information became available**, but earlier predictions are more useful for intervention.
3. **Assessment features were the strongest predictors**, both as a feature group and in individual feature importance results.
4. **Engagement information was particularly useful at early cutoffs**, although its contribution was smaller when assessment information was also included.
5. **More features did not always improve performance**, showing the importance of comparing feature configurations separately for each model.

These results support using assessment information together with selected engagement features for predicting students at risk. The choice of model and prediction cutoff should also consider how early a student needs to be identified for support to be useful.

## 9. Limitations

Several limitations should be considered when interpreting the results.

- The analysis uses course completion cutoffs, but actual assessment grades may not have been available immediately after submission.
- Some students may already have withdrawn or experienced a decline in performance by a given cutoff.
- Some features are closely related to the final outcome, so their predictive strength may partly reflect information that is already evident from academic performance.
- The differences between feature configurations were not formally tested for statistical significance.
- Permutation importance can be affected by correlations between features.
- Averages across models may hide differences in how individual algorithms use the same features.
- The 100% cutoff is useful for comparing predictive performance but is not an early intervention point.

Overall, the results show that the models can identify useful patterns in student performance and activity, but further evaluation would be needed before using these predictions to guide real interventions.