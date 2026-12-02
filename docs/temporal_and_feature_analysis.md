# Temporal and Feature Group Analysis

## Overview

For this part of the project, we wanted to find out how much
model performance improves as a course progresses and which
types of student data are most useful for making predictions.

We worked with the results from our Week 10 experiments, where
each configuration was evaluated using 25 trials of 10-fold
cross-validation.

For the temporal analysis, we looked at both binary and
multiclass classification using all features. The feature
group comparison was based on the 175 multiclass experiment
configurations.

## 1. Temporal Analysis

We compared all five models at the 20%, 40%, 60%, 80% and
100% course cut-offs. The metrics used were precision, recall,
F1-score and ROC-AUC.

### Binary Classification

Mean F1-scores:

| Model | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| LR | 0.7648 | 0.8106 | 0.8619 | 0.8912 | 0.9098 |
| SVM | 0.7676 | 0.8151 | 0.8607 | 0.8875 | 0.9073 |
| NB | 0.7263 | 0.7392 | 0.7627 | 0.7787 | 0.7921 |
| RF | 0.7754 | 0.8286 | 0.8749 | 0.9026 | 0.9325 |
| XGBoost | 0.7816 | 0.8377 | 0.8841 | 0.9100 | 0.9386 |

All five models improved as the course progressed. XGBoost
had the highest F1-score and ROC-AUC at every cut-off, with
Random Forest following closely behind.

Something worth noting is that Naive Bayes had the highest
recall throughout the course, even though it had the lowest
F1-score. It correctly identified a larger proportion of
at-risk students, but its lower precision means that it also
incorrectly flagged more students.

Random Forest and XGBoost gained the most from having access
to more course data. Both improved by around 15.7 percentage
points in F1-score between the 20% and 100% cut-offs.

### Multiclass Classification

Mean macro F1-scores:

| Model | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| LR | 0.6727 | 0.7272 | 0.7776 | 0.8087 | 0.8353 |
| SVM | 0.6472 | 0.7130 | 0.7625 | 0.7914 | 0.8191 |
| NB | 0.5043 | 0.5155 | 0.5377 | 0.5615 | 0.5934 |
| RF | 0.7002 | 0.7657 | 0.8293 | 0.8731 | 0.9189 |
| XGBoost | 0.7063 | 0.7760 | 0.8408 | 0.8864 | 0.9331 |

The multiclass results followed a similar pattern. XGBoost
and Random Forest were again the two strongest models when
using all features.

XGBoost improved from 0.7063 at the first cut-off to 0.9331
at the end of the course, an increase of 22.68 percentage
points. Random Forest was not far behind, with an increase
of 21.88 percentage points.

Naive Bayes had the smallest improvement in F1-score for
both classification tasks. It improved with more data, but
not to the same extent as the other models.

We also checked whether performance improved between each
pair of consecutive cut-offs rather than just comparing the
first and last cut-offs. For both classification tasks,
all four metrics increased at every cut-off for all five
models when using all features.

## 2. Early Prediction

Getting a high prediction score is only part of the problem.
Since we are trying to identify at-risk students, we also
need to consider how much time is left to actually help them.

Using XGBoost as an example:

| Cut-off | Binary F1 | Multiclass F1 | Course Remaining |
|---|---|---|---|
| 20% | 0.7816 | 0.7063 | 80% |
| 40% | 0.8377 | 0.7760 | 60% |
| 60% | 0.8841 | 0.8408 | 40% |
| 80% | 0.9100 | 0.8864 | 20% |
| 100% | 0.9386 | 0.9331 | 0% |

The 100% cut-off gives the best scores, but by that point
the course is already over. These results are useful for
evaluating the models, but not for early intervention.

The results at 20% are fairly promising given that 80% of
the course is still remaining. Waiting until 40% or 60%
gives better predictions while still leaving a reasonable
amount of time to support students.

There is no clear best cut-off based on these scores alone.
We would also need to consider the consequences of missing
an at-risk student, incorrectly flagging a student and
waiting too long before offering support.

## 3. Feature Group Comparison

We wanted to see whether the models actually benefit from
using all the available student data or whether certain
feature groups are enough on their own.

To do this, we compared seven feature configurations.
The table below contains the mean macro F1-scores averaged
across the five models.

| Feature Group | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| Engagement | 0.4876 | 0.5119 | 0.5422 | 0.5609 | 0.5807 |
| Interaction | 0.4488 | 0.4618 | 0.4908 | 0.5073 | 0.5199 |
| Assessment | 0.6490 | 0.7150 | 0.7648 | 0.8031 | 0.8319 |
| Engagement + Interaction | 0.4939 | 0.5161 | 0.5487 | 0.5676 | 0.5859 |
| Engagement + Assessment | 0.6474 | 0.7006 | 0.7477 | 0.7823 | 0.8168 |
| Interaction + Assessment | 0.6458 | 0.7157 | 0.7636 | 0.8019 | 0.8346 |
| All Features | 0.6461 | 0.6995 | 0.7496 | 0.7842 | 0.8200 |

### Individual Feature Groups

Out of the three individual feature groups, assessment
performed best for every model at every cut-off based on
F1-score.

Engagement was generally more useful than interaction,
but neither performed nearly as well as assessment on
its own.

This makes sense because assessment scores tell us more
directly how a student is doing academically. A student
might spend a lot of time accessing course material or
participating in discussions without necessarily getting
good grades.

### Combined Feature Groups

What we found interesting was that using all three feature
groups did not always give better results.

When looking at the average F1-scores, assessment alone
performed best at 20%, 60% and 80%. Interaction combined
with assessment performed best at 40% and 100%.

Looking at each model separately:

- LR performed best with all features at every cut-off.
- SVM benefited from smaller feature sets at 20% and 40%,
  but performed best with all features from 60% onwards.
- NB performed best with assessment alone throughout
  the course.
- RF performed best with all features at 20%, 40% and
  100%. At 60% and 80%, engagement combined with assessment
  gave slightly better results.
- XGBoost performed best with engagement and assessment
  at 20%, and all features at the remaining cut-offs.

We also counted how often each feature configuration gave
the highest F1-score across the 25 model and cut-off
combinations.

| Feature Group | Number of Times Best |
|---|---|
| All Features | 15 |
| Assessment | 6 |
| Engagement + Assessment | 3 |
| Interaction + Assessment | 1 |

Although all features performed best in 15 out of 25 cases,
assessment alone had a higher average F1-score at every
cut-off.

Naive Bayes partly accounts for this difference, as its
performance was noticeably worse when using all features
instead of just assessment.

One possible reason is that some engagement and interaction
features may be correlated. This could be a problem for
Naive Bayes because it assumes that features are conditionally
independent. We would need to look at the relationships
between individual features to confirm this.

Based on these results, there is not one feature configuration
that works best for every model. Using more features can help,
but it depends on how the model handles that additional
information.

## 4. Feature Group Contribution

Another thing we wanted to check was how much performance
changes when we leave out one of the three feature groups.

We did this by comparing the results obtained using all
features with the results obtained using only two groups.

For example, to measure the contribution of assessment,
we subtracted the score obtained using engagement and
interaction from the score obtained using all features.

Contribution = Full feature score - Reduced feature score

A positive value means that including the feature group
helped the model. A negative value means that the model
performed better without that group.

The table shows the average difference in F1-score across
the five models, expressed in percentage points.

| Feature Group | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| Assessment | 15.23 | 18.33 | 20.09 | 21.67 | 23.40 |
| Engagement | 0.03 | -1.63 | -1.40 | -1.77 | -1.46 |
| Interaction | -0.13 | -0.12 | 0.18 | 0.19 | 0.32 |

Removing assessment features had the biggest impact on
performance. The difference was already 15.23 percentage
points at the first cut-off and increased to 23.40 percentage
points by the end of the course.

Removing engagement actually improved the average F1-score
at most cut-offs, although the differences were fairly small.
Removing interaction made very little difference when
assessment and engagement were already included.

This does not necessarily mean that engagement and interaction
are useless for predicting at-risk students. Some of the
information they provide may overlap with what the models
already learn from assessment data.

As seen in the previous section, their usefulness also
depends on the model. Looking only at the average contribution
would miss some of these differences.

## 5. Limitations

There are a few things to keep in mind when interpreting
these results.

- We compared all seven feature configurations for multiclass
  classification. For binary classification, the temporal
  analysis was limited to the all-features configuration.

- Assessment features are closely related to the grades used
  to define our multiclass target. This may partly explain
  why assessment performed much better than the other
  individual feature groups.

- We used submission dates to determine which assessments
  were available at each cut-off. In practice, students may
  not receive their grades immediately after submitting
  an assessment.

- Some students may have already withdrawn or experienced
  a grade drop before a particular cut-off. Because of this,
  not all predictions necessarily represent future outcomes.

- Some feature configurations performed only slightly better
  than others. We have not carried out statistical significance
  testing to determine whether these small differences are
  meaningful.

- Taking the average across all five models is useful for
  getting a general idea of feature group performance, but
  it can hide differences between individual models.

- The contribution analysis tells us how prediction performance
  changes when a feature group is removed. It does not tell
  us whether that feature group causes students to become
  at risk.

- Binary F1 and multiclass macro F1 are calculated using
  different averaging methods. We therefore cannot directly
  compare their values to decide which classification task
  is more difficult.

## 6. Conclusion

Overall, the models performed better as more course data
became available. XGBoost and Random Forest were consistently
the strongest models when using all features, while Naive
Bayes showed less improvement over time.

Assessment was the most useful individual source of
information. Engagement and interaction were useful in
some configurations, but adding them did not always improve
the results.

One of the main findings from this analysis is that the
choice of features matters just as much as the amount of
information available. A smaller feature set can sometimes
perform better than a larger one, depending on the model.

For the purpose of this project, we are also interested in
how early we can make a useful prediction. Although waiting
until the end of the course gives better scores, predictions
made earlier are more useful if the goal is to provide
students with support before it is too late.

## 7. Running the Analysis

Run the following commands from the repository root after
the experiment results have been generated:

    python src/analysis/temporal_analysis.py
    python src/analysis/feature_comparison.py

Both scripts use the existing experiment summaries, so there
is no need to train the models again.

The generated files are saved in `data/processed/analysis/`.

| File | Description |
|---|---|
| temporal_comparison.csv | Model performance across the five cut-offs |
| temporal_intervals.csv | Changes between consecutive cut-offs |
| feature_group_comparison.csv | Average performance of each feature group |
| feature_group_by_model.csv | Best feature configurations for each model |
| feature_group_cutoffs.csv | Changes in feature group performance over time |
| feature_contribution.csv | Performance differences after removing feature groups |

## 8. Testing and Validation

Before running the analysis, we checked that all the required
experiment configurations were present. This included 50
configurations for the temporal analysis and 175 for the
feature group comparison.

We also checked the six generated CSV files for missing
values, duplicate rows and incorrect row counts.

Two separate test files were added for the analysis:

- `tests/test_temporal_analysis.py`
- `tests/test_feature_comparison.py`

For the temporal tests, we checked the improvement calculations,
changes between consecutive cut-offs and cases where performance
does not consistently improve. We also checked that changing
the order of the input rows does not affect the results.

For the feature comparison tests, we checked the averages,
rankings, selection of the best feature groups and the
contribution calculations. This included cases where using
fewer features gives better results.

Both test files also cover missing configurations, duplicate
experiments and invalid metric values.

Rather than relying on the actual experiment scores for these
tests, we created smaller datasets with known values. This
allowed us to calculate the expected results ourselves and
check whether the scripts produced the correct values.

The existing project test suite passed all 51 tests, and
the 18 feature comparison tests also passed during initial
testing.

To run the analysis tests:

    python -m pytest tests/test_temporal_analysis.py tests/test_feature_comparison.py -q

To run the full project test suite:

    python -m pytest -q
