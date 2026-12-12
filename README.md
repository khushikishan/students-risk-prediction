# Student Risk Prediction

## Student Risk Analysis Workbench

The project includes an interactive browser app for adding multiple student cases,
uploading a case CSV, and comparing the project's Random Forest, XGBoost, Logistic
Regression, Support Vector Machine, and Naive Bayes classifiers. The app presents a
risk estimate, evidence snapshot, model comparison metrics, and a short note on each
model's strengths and limitations. These are the project's machine learning models,
not generative AI models.

### Lightweight setup

In PowerShell, create and activate a small virtual environment, then install only the app dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install streamlit scikit-learn
streamlit run student_risk_app.py
```

XGBoost is optional. Install it only if you want to compare that model:

```powershell
python -m pip install xgboost
```

If the environment already exists, activate it and run the `pip install` line there.
The app reads the existing `data/processed/combined_features.csv`; it does not
download the original OULAD source files or run the full cross-validation experiments.

### Using the workbench

1. Open **Analysis setup** to choose the course point and models.
2. Open **Enter a case** to enter a profile or upload a CSV. The CSV needs a unique,
   non-empty `id_student` column and at least one numeric model feature. The app checks
   feature names, numeric values, and supported ranges, and reports validation errors.
3. Click **Run analysis** to score the loaded cases. The case form closes before model
   fitting starts.

The page has download buttons for `sample_student_cases.csv` (three demo cases) and
`sample_invalid_cases.csv` (a file that should be rejected). Fields omitted from a
valid upload are filled using training-set medians. Each result shows the average of
the selected model estimates, followed by a model-agreement verdict; a wide spread is
shown as **Mixed model signals**. Results are exploratory decision support for human
review.

### Lightweight app training configuration

The workbench performs binary classification and retains records whether or not they
have sufficient assessment history. The `has_history` flag is excluded from the model
features, but it is not used to filter students out. The app trains only for the
selected course cutoff and models, uses a stratified 80/20 train/test split, and
stratified-samples to approximately 18,000 records when the dataset is larger. Missing
feature values are median-imputed; Logistic Regression and SVM also use feature
scaling. The app does not run the final research protocol of 25 trials of stratified
10-fold cross-validation, and its estimates must not be presented as those final
experiment results.

### Setup on macOS and Linux

From the project root, create a virtual environment and install the small set of
packages needed by the app:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install streamlit scikit-learn
streamlit run student_risk_app.py
```

On Windows PowerShell, use `py -m venv .venv`, activate with
`.\.venv\Scripts\Activate.ps1`, and run the same `pip install` and `streamlit run`
commands. XGBoost is optional for the app; install it with `python -m pip install
xgboost` only when selecting that model. The terminal demo uses the broader project
dependencies; install them with `python -m pip install -r requirements.txt`.

### Terminal demo

With the full project dependencies installed and the processed dataset present, run
the single-student terminal prediction demo from the repository root:

```bash
python demo_student_prediction.py
```

It selects a model and course cutoff using its fixed random seed, trains on one
stratified fold, and prints a held-out student's actual and predicted outcome. This is
a demonstration workflow, not the full 25 × 10-fold experiment.

This project uses the Open University Learning Analytics Dataset (OULAD) to predict students who may be at risk of failing or withdrawing from a course. It uses student information, assessment performance, and learning activity to build classification models.

The project also looks at changes in student performance throughout a course, how early at-risk students can be identified, and which sources of student data are most useful for prediction.

## Run and save on another machine

Check out this branch. Finished folds are already in `data/runs/`. Also keep `data/processed/combined_features.csv`. Stopping a run keeps every finished fold. The run folder name must contain `59d3fff37215`. A different name means the dataset file does not match.

From the project root, after `python -m pip install -r requirements.txt`:

```bash
python run_fast_resume.py --task multiclass --track fast
python run_fast_resume.py --task binary --track fast
```

SVM uses the linear kernel so it matches the finished binary SVM and skips those cells:

```bash
python run_fast_resume.py --task multiclass --track svm --svm-kernel linear
python run_fast_resume.py --task binary --track svm --svm-kernel linear
```

The same command skips folds already in `data/runs/`. Fast and SVM can run on two machines at the same time. Do not start the same command twice. Progress: `python run_fast_resume.py --status`.

Copy `data/runs/` back, then rebuild the tables with `python run_fast_resume.py --merge-only`. Each run folder gets `summary.csv`. A command also writes `data/processed/<task>_fast_ablation_summary.csv` or `<task>_svm_ablation_summary.csv` when it finishes.

The completed multiclass experiment results are also stored in `data/archives/multiclass_results_complete.tar.gz`. This archive contains saved fold results, experiment checkpoints and summaries.

The experiment summaries needed for the analysis are already included in `data/processed/`, so the models do not need to be trained again to reproduce the analysis.

## Dataset

The project uses the OULAD dataset, which contains student demographics, course registrations, assessment results, and virtual learning environment (VLE) interactions.

The raw CSV files should be placed in `data/raw/`. These files are not included in the repository.

Download the [Open University Learning Analytics Dataset (OULAD)](https://research.stem.open.ac.uk/ouanalyse/dataset/)
from the Open University. The app expects the already processed file
`data/processed/combined_features.csv` and does not fetch or preprocess the raw data.

## Data Preparation

The preprocessing pipeline consists of the following scripts:

- `src/data_prep/explore_data.py` — explores the datasets, missing values, duplicates, and assessment records.
- `src/data_prep/preprocess.py` — merges student information, course details, and registration data.
- `src/data_prep/targets.py` — creates binary and multiclass classification labels.
- `src/data_prep/assessment_features.py` — generates assessment features at different course cutoffs.
- `src/data_prep/engagement_interaction_features.py` — combines VLE and assessment features into `combined_features.csv`.
- `src/data_prep/build_dataset.py` — separately creates the assessment-focused `student_features.csv`.

### Target Labels

**Binary classification**

- `0`: Pass or Distinction
- `1`: Fail or Withdrawn

**Multiclass classification**

- `0`: Stable performance
- `1`: Major grade drop
- `2`: Fail or Withdrawn
- `-1`: Insufficient assessment history (excluded from multiclass training)

A major grade drop is defined as an initial assessment score of at least 80%, followed by a decrease of at least 10 percentage points on a later assessment. Banked assessments and missing scores are excluded from this calculation.

### Assessment Features

Assessment features are calculated at 20%, 40%, 60%, 80%, and 100% of each course's duration.

The features include assessment count, mean score, weighted mean score, minimum and maximum scores, standard deviation, first and latest scores, score change, and late submissions.

Only assessments submitted by each cutoff are included. Submission dates are used as an approximation of when assessment scores become available.

### Engagement and Interaction Features

Engagement features describe how students use the virtual learning environment, including total clicks, number of active days, frequency of activity and usage of different course resources.

Interaction features focus on collaborative activities such as discussion forums, wikis and other collaborative learning tools. They also include the proportion of VLE clicks associated with interaction activities.

Like the assessment features, these are calculated using the information available at each course cutoff.

Some general engagement features include activity from collaborative tools, so the engagement and interaction groups are not completely independent in terms of the information they capture.

These features only reflect activity recorded in the VLE. Offline study and discussions outside the platform are not captured.

### Feature Groups

To compare the usefulness of different types of student data, the features are divided into seven configurations:

| Configuration | Features |
|---|---|
| `engagement_only` | Engagement |
| `interaction_only` | Interaction |
| `assessment_only` | Assessment |
| `engagement_interaction` | Engagement and interaction |
| `engagement_assessment` | Engagement and assessment |
| `interaction_assessment` | Interaction and assessment |
| `all_features` | Engagement, interaction and assessment |

This allows us to compare individual sources of information as well as different combinations of features.

## Regenerating the Combined Feature Dataset

Place the OULAD source files in `data/raw/`: `studentInfo.csv`, `courses.csv`,
`studentRegistration.csv`, `assessments.csv`, `studentAssessment.csv`,
`studentVle.csv`, and `vle.csv`. From the project root, install dependencies
and run the complete pipeline in order:

```bash
python -m pip install -r requirements.txt
python src/data_prep/preprocess.py
python src/data_prep/targets.py
python src/data_prep/assessment_features.py
python src/data_prep/engagement_interaction_features.py
```

This creates `data/processed/combined_features.csv`, along with intermediate
files `students_clean.csv`, `students_labeled.csv`, `assessment_features.csv`,
and `engagement_interaction_features.csv`. Keep the same source data when
resuming experiments that validate results against a dataset hash.

`src/data_prep/build_dataset.py` separately creates the assessment-focused
`student_features.csv`; it is not part of the `combined_features.csv` pipeline.

The combined dataset contains student enrollment features across the five
course cutoffs: 20%, 40%, 60%, 80%, and 100%.

## Classification Models

Five classification models were used for both binary and multiclass prediction:

- Logistic Regression (LR)
- Support Vector Machine (SVM)
- Naive Bayes (NB)
- Random Forest (RF)
- XGBoost (XGB)

The models are evaluated separately at each of the five course cutoffs to see how prediction performance changes as more student information becomes available.

The shared model implementation and feature group definitions are in `src/models/rf_xgboost_train.py`.

The binary experiment pipeline is in `src/models/binary_experiments.py`, while `src/models/fast_ablation_pipeline.py` supports the resumable feature group experiments.

### Cross-Validation

The final experiments use 25 trials of stratified 10-fold cross-validation. Each trial uses a different random seed to shuffle the data.

Missing values are handled using median imputation fitted on the training data. Feature scaling is used where needed, particularly for LR and SVM.

SMOTE is applied only to the training portion of each fold to address class imbalance. The validation data is not oversampled.

For experiments involving multiple course cutoffs in the same dataset, grouped cross-validation is supported to prevent records belonging to the same student enrollment from appearing in both training and validation sets.

The metrics used to evaluate the models are:

- Precision
- Recall
- F1-score
- ROC-AUC

Multiclass precision, recall and F1-score use macro averaging. Multiclass ROC-AUC uses a one-vs-rest approach.

The fold scores are averaged within each trial, and the mean and standard deviation across the 25 trials are reported.

### SVM Optimization

The final SVM experiments use a linear model with probability calibration.

The original SVM implementation was considerably slower than the other models, particularly when running the full feature group experiments. The optimized implementation uses `LinearSVC` to reduce training time while still supporting ROC-AUC evaluation through calibrated probabilities.

More details about the optimization and checkpointing approach can be found in `docs/SVM_OPTIMIZATION_AND_PIPELINE_DESIGN.md`.

## Experiment Results

### Binary Classification

The binary experiments were performed using all features across the five course cutoffs.

With five models and five cutoffs, this gives 25 experiment configurations.

Each configuration contains 25 trials of 10-fold cross-validation, giving a total of 6,250 fold evaluations.

The results are saved in `data/processed/binary_experiments/`.

| File | Description |
|---|---|
| `summary.csv` | Mean and standard deviation of the metrics for each model and cutoff |
| `all_trials.csv` | Results from all 25 trials for each configuration |
| `<model>_<cutoff>.csv` | Individual trial results for a model and cutoff |
| `<model>_<cutoff>_config.json` | Experiment settings used for that configuration |

### Multiclass Classification

For multiclass classification, we evaluated all seven feature configurations using the five models at each course cutoff.

This gives:

- 5 models
- 5 course cutoffs
- 7 feature configurations
- 175 experiment configurations
- 43,750 fold evaluations across the final experiment configurations

The results allow us to compare both model performance and the usefulness of different feature groups.

| File | Description |
|---|---|
| `data/processed/multiclass_all_ablation_summary.csv` | Combined multiclass results for all five models and seven feature configurations |
| `data/processed/multiclass_fast_ablation_summary.csv` | Summary produced by the resumable ablation pipeline |
| `data/processed/multiclass_rf_feature_importances.csv` | Random Forest feature importance results |
| `data/archives/multiclass_results_complete.tar.gz` | Archived experiment results, checkpoints and summaries |

### Experiment Checkpoints and Recovery

The resumable pipeline saves completed folds separately so that interrupted experiments can continue without repeating completed work.

During the final review of the multiclass results, we found that the individual fold records were missing for four configurations at the 20% cutoff using engagement and interaction features.

The affected models were LR, NB, RF and XGBoost.

We reran these four configurations using the original dataset fingerprint, random seeds and experiment settings. This regenerated 1,000 fold records.

The affected summary rows and Random Forest feature importance results were updated to match the regenerated records. The corresponding records in the archive were also updated.

Some of the regenerated scores differed slightly from the original aggregate scores, so the updated summaries use the regenerated results rather than the previous values.

## Temporal and Feature Group Analysis

The analysis uses the completed experiment summaries rather than training the models again.

### Temporal Analysis

`src/analysis/temporal_analysis.py` compares the performance of all five models across the five course cutoffs for both binary and multiclass classification using all features.

The analysis looks at:

- Performance at each cutoff.
- Overall improvement between the 20% and 100% cutoffs.
- Relative improvement in each metric.
- Performance changes between consecutive cutoffs.
- Whether performance consistently improves throughout the course.

The purpose is to understand how early useful predictions can be made, rather than only looking at performance at the end of the course.

### Feature Group Comparison

`src/analysis/feature_comparison.py` uses the 175 multiclass experiment configurations to compare individual and combined feature groups.

We compare average performance across models, identify the best feature configuration for each model and cutoff, and look at how feature group performance changes throughout the course.

We also compare the all-features configuration with configurations where one feature group has been removed. This helps us understand how much each group contributes to prediction performance.

The contribution of a feature group is calculated as:

    Contribution = Full feature score - Reduced feature score

A negative contribution means that removing the feature group improved performance for that particular configuration.

This is a comparison of predictive performance, not a measure of causation.

### Running the Analysis

From the repository root:

```bash
python src/analysis/temporal_analysis.py
python src/analysis/feature_comparison.py
```

The scripts read the existing binary and multiclass experiment summaries.

The generated files are saved in `data/processed/analysis/`.

| File | Description |
|---|---|
| `temporal_comparison.csv` | Model performance across the five cutoffs |
| `temporal_intervals.csv` | Performance changes between consecutive cutoffs |
| `feature_group_comparison.csv` | Average performance of each feature group |
| `feature_group_by_model.csv` | Best feature configurations for each model |
| `feature_group_cutoffs.csv` | Changes in feature group performance over time |
| `feature_contribution.csv` | Performance differences after removing feature groups |

### Main Findings

All five models improved as more course information became available when using all features.

XGBoost and Random Forest generally performed best, while Naive Bayes had the highest recall in binary classification but lower precision and F1-scores.

Assessment was the strongest individual feature group in the multiclass experiments. However, combining all three feature groups did not always give the best results. The usefulness of engagement and interaction features varied depending on the model and cutoff.

Although the highest scores were obtained at the 100% cutoff, predictions made earlier in the course are more useful for identifying students who may still benefit from intervention.

The detailed results, comparisons and limitations are discussed in `docs/temporal_and_feature_analysis.md`.

### Feature Importance

Random Forest feature importance results are saved in `data/processed/multiclass_rf_feature_importances.csv`.

These results can be used to examine the importance assigned to individual features across the different course cutoffs and feature configurations.

This differs from the feature group contribution analysis, which compares model performance after removing an entire group of features.

## Testing

Data validation tests are in `tests/test_data.py`.
Run the tests using:

```bash
python -m pytest tests/test_data.py -v
```

The tests check enrollment coverage, duplicate records, target labels, assessment counts, missing scores, score ranges, score changes, and assessment cutoff filtering.

Additional tests were added throughout the project as the preprocessing, model training and analysis pipelines were developed.

| Test File | Purpose |
|---|---|
| `test_data.py` | Data preparation and assessment feature validation |
| `test_engagement_interaction_features.py` | Engagement and interaction feature generation |
| `test_ablation_subsets.py` | Feature group definitions and subsets |
| `test_assignment_outputs.py` | Experiment output requirements |
| `test_classical_models.py` | Classical classification models |
| `test_rf_xgboost_train.py` | Random Forest and XGBoost training helpers |
| `test_binary_experiments.py` | Binary experiment pipeline |
| `test_fast_ablation_pipeline.py` | Resumable ablation pipeline |
| `test_group_isolation.py` | Student enrollment isolation during cross-validation |
| `test_shard_resume.py` | Checkpointing and experiment recovery |
| `test_multiclass_result_validation.py` | Completeness and validity of multiclass experiment results |
| `test_temporal_analysis.py` | Temporal performance and improvement calculations |
| `test_feature_comparison.py` | Feature group comparisons and contribution calculations |

The analysis tests use small datasets with known scores so that the expected results can be calculated independently.

They also check how the analysis scripts handle missing configurations, duplicate experiments and invalid metric values.

To run the analysis tests:

```bash
python -m pytest tests/test_temporal_analysis.py tests/test_feature_comparison.py -v
```

To run the full project test suite:

```bash
python -m pytest -q
```

### Manual workbench checks

The current app was exercised with both sample files and the project dataset using
Streamlit's app test harness. Browser rendering and the prediction result layout were
also checked manually:

| Workflow | Result |
|---|---|
| Upload `sample_student_cases.csv` | Accepted and loaded all 3 cases. |
| Run analysis for Demo-Steady | Completed with Random Forest and Logistic Regression; displayed a 22% average estimate, a 14%-30% model range, and the "Models are relatively consistent" verdict. |
| Upload `sample_invalid_cases.csv` | Rejected: missing required `id_student`, invalid text in `mean_score`, and unrecognized columns are reported. |
| Run predictions for all uploaded cases | Produced results for all three cases without analysis errors. |
| Enter a case in the form, then run analysis | The form collapses when analysis starts; estimates and evidence are displayed by case. |

These are functional checks of the sample workflow, not a substitute for running the
automated project test suite above. The invalid example is intentionally malformed.

## Final Project Status

The research workflows, result summaries, and temporal and feature-group analyses are
complete. The browser workbench and terminal demo provide lightweight ways to explore
binary risk predictions. Final reported research metrics come from the documented
25-trial, 10-fold cross-validation experiments; the workbench uses its separate,
lighter training configuration. The raw OULAD source files are not distributed in
this repository.

## Known Issues and Limitations

- The workbench requires `data/processed/combined_features.csv` to be present locally;
  it does not recreate the dataset from raw files.
- XGBoost is optional and unavailable until installed separately in the lightweight
  environment.
- App estimates and the terminal demo are exploratory model outputs. They are not
  calibrated guarantees, diagnoses, or automated decisions about students.
- The uploaded CSV must include a unique, non-empty `id_student` column and numeric
  recognized model features. Values outside supported input ranges or unexpected
  columns are rejected.
- Students without sufficient assessment history are included in binary app training;
  multiclass labels with insufficient history remain excluded from multiclass model
  training as documented above.

## Documentation

Further details about the implementation, methodology and results can be found in the following files:

- `docs/feature_engineering_methodology_and_tradeoffs.md` — feature engineering decisions, methodology and tradeoffs.
- `docs/feature_group_and_validation_methodology.md` — feature group definitions, cross-validation and data leakage prevention.
- `docs/SVM_OPTIMIZATION_AND_PIPELINE_DESIGN.md` — SVM optimization, experiment checkpointing and pipeline design.
- `docs/temporal_and_feature_analysis.md` — temporal prediction results, feature group comparisons, findings and limitations.

## Project Structure

```text
students-risk-prediction/
├── data/
│   ├── raw/                                  # Original OULAD CSVs (not committed)
│   ├── archives/                             # Archived experiment results
│   ├── runs/                                 # Checkpoints and fold results
│   └── processed/
│       ├── combined_features.csv             # Dataset used by app and experiments
│       ├── binary_experiments/               # Binary experiment summaries
│       ├── analysis/                         # Temporal and feature comparisons
│       ├── multiclass_all_ablation_summary.csv
│       ├── multiclass_fast_ablation_summary.csv
│       └── multiclass_rf_feature_importances.csv
├── docs/                                     # Methodology and results
├── src/
│   ├── data_prep/                            # Data preparation pipeline
│   ├── analysis/                             # Temporal and feature analyses
│   └── models/                               # Training and experiment pipelines
├── tests/                                    # Unit and pipeline tests
├── student_risk_app.py                       # Streamlit case review workbench
├── sample_student_cases.csv                  # Three valid example cases
├── sample_invalid_cases.csv                  # Intentionally invalid upload example
├── demo_student_prediction.py                # Single-case terminal demo
├── run_fast_resume.py                        # Resumable experiment runner
├── requirements.txt                          # Full research dependencies
├── .gitignore                                # Ignores environments, raw data, logs
└── README.md
```
