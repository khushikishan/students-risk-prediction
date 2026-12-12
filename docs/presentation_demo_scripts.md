# Short Project Demo Scripts

These two demos are designed to take about 30–45 seconds each. They use the project's saved experiment results, so the video does not need to wait for model training.

## Demo 1: Binary at-risk performance by course cutoff

**Target length:** about 35 seconds  
**What this demonstrates:** Binary model evaluation as more course activity becomes available.

### Show on screen

1. Open `src/analysis/plot_model_performance.py` and point out that it reads saved experiment summaries and creates the plots.
2. Briefly show `data/processed/binary_experiments/summary.csv` as the input results table.
3. Display `figures/binary/f1_across_cutoffs.png` while speaking.

### Narration

> This chart compares how well the models identify students at risk at different points in the course. The horizontal axis is course completion, and the vertical axis is F1 for the at-risk class. For XGBoost, F1 is about 0.782 at 20% completion and 0.939 at 100%. Each score summarizes 25 experiment trials. More course information improves performance, while earlier estimates leave more time for support. This chart uses saved results, so the demo does not retrain the models.

### Regenerate the analysis figure

From the repository root, run:

```powershell
python -m src.analysis.plot_model_performance
```

## Demo 2: Multiclass feature-group comparison

**Target length:** about 35 seconds  
**What this demonstrates:** Comparing the predictive value of assessment, engagement, and interaction feature groups for multiclass classification.

### Show on screen

1. Open `src/analysis/feature_comparison.py` and point to `data/processed/multiclass_all_ablation_summary.csv`, its saved multiclass results input.
2. Briefly show `data/processed/analysis/feature_group_comparison.csv` as the aggregated comparison used for the chart. The plotting script also reads `feature_group_by_model.csv` and `feature_group_cutoffs.csv` from the same folder.
3. Display `figures/feature_groups/feature_group_performance.png` while speaking.

### Narration

> This chart compares multiclass macro F1 across seven feature groups at five course cutoffs. Each line represents a feature group, averaged across the five models. At 20% completion, the assessment-only group averages about 0.649 macro F1, compared with about 0.449 for interaction-only. In this dataset, assessment history is more informative early on, though the best feature group can vary by model and cutoff. These are cross-validation results, not a guarantee about individual students.

### Regenerate the comparison and figure

From the repository root, run:

```powershell
python -m src.analysis.feature_comparison
python -m src.analysis.plot_feature_groups
```

## Recording notes

- Keep the results chart visible while delivering each narration; avoid switching between many files.
- If showing code, highlight only the input-loading and output-generation portions.
- Do not run the model training pipeline during the recording. The commands above regenerate analysis outputs from saved results.
- Explain that binary at-risk F1 and multiclass macro F1 describe different tasks and should not be compared as if they were the same metric.
