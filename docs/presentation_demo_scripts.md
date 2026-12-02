# Automated Project Demo Presentation

The project has two short, staged demos designed to run for about 30–45 seconds each. Run this once from the repository root:

```powershell
python -m src.analysis.presentation_demo
```

The script reads the saved experiment CSVs, creates `reports/presentation_demo/index.html`, and opens it in your default browser. Playback starts after a short countdown and reveals the chart series one at a time. Use **Pause**, **Next reveal**, and **Restart**, or press **Space**, **Right Arrow**, and **Left Arrow**. The demo uses completed results and does not retrain models.

## Demo 1: Binary at-risk performance by course cutoff

**Target length:** about 30–35 seconds

**Input:** `data/processed/binary_experiments/summary.csv`

**Result:** Binary at-risk F1 across five course cutoffs and five models.

### Narration

> This chart compares how well the models identify students at risk at different points in the course. The horizontal axis is course completion, and the vertical axis is F1 for the at-risk class. For XGBoost, F1 is about 0.782 at 20% completion and 0.939 at 100%. Each score summarizes 25 experiment trials. More course information improves performance, while earlier estimates leave more time for support. This chart uses saved results, so the demo does not retrain the models.

The XGBoost and other model lines appear one at a time. The two endpoint scores fade in after the model comparison.

## Demo 2: Multiclass feature-group comparison

**Target length:** about 30–40 seconds

**Input:** `data/processed/analysis/feature_group_comparison.csv`, generated from `data/processed/multiclass_all_ablation_summary.csv`

**Result:** Multiclass macro F1 by feature group and course cutoff, averaged across the five models.

### Narration

> This chart compares multiclass macro F1 across seven feature groups at five course cutoffs. Each line represents a feature group, averaged across the five models. At 20% completion, the assessment-only group averages about 0.649 macro F1, compared with about 0.449 for interaction-only. In this dataset, assessment history is more informative early on, though the best feature group can vary by model and cutoff. These are cross-validation results, not a guarantee about individual students.

The seven feature-group lines appear one at a time. The early-cutoff assessment and interaction scores fade in after the comparison.

## Simpler alternative: one held-out student prediction

If a concrete example is easier to present, use this demo instead of the multiclass feature-group comparison:

```powershell
python -m src.analysis.student_risk_demo
```

It reproducibly samples one held-out enrollment from the 20% cutoff, trains a lightweight Logistic Regression model on up to 5,000 training rows from different student IDs, and opens a browser presentation. Imputation, scaling, and SMOTE use training rows only. No student ID is displayed. The model score and flag appear first; the held-out final outcome is revealed afterward. Model fitting takes a short moment before the browser opens.

**Target length:** about 30–40 seconds

**Input:** `data/processed/combined_features.csv`

### Narration

> Here is one anonymized enrollment at 20% course completion. The model has not seen this student ID during training; it uses only course information available so far. In this example, it flags the student as at risk with a 59% score. We then reveal the held-out final outcome: not at risk. That false positive shows why a risk flag should prompt human review, not be treated as a verdict.

The presentation opens automatically and reveals the feature snapshot, risk score, prediction, and final outcome in stages. To create the page without opening a browser, run `python -m src.analysis.student_risk_demo --no-open`.

## Presenter notes

- The binary and multiclass F1 scores describe different tasks; do not compare their values directly.
- The multiclass feature-group chart averages model results and is useful for the overall pattern. Individual model and cutoff combinations can differ.
- Use the held-out student demo when you want a direct prediction example; its model fits briefly before opening the page.
- To build the presentation without opening a browser, run `python -m src.analysis.presentation_demo --no-open`.
- To choose another output location, pass `--output path/to/demo.html`.
