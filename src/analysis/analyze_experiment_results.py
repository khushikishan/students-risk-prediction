"""Generate a reproducible combined report for binary and multiclass results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from src.analysis.analyze_multiclass_results import (
    ARCHIVE_DEFAULT,
    IMPORTANCE_DEFAULT,
    MODEL_LABELS,
    SUMMARY_DEFAULT,
    audit_archive,
    build_report as build_multiclass_report,
    load_archive,
    markdown_table,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "reports/experiment_performance_analysis/source/binary_experiments"
BINARY_SUMMARY = SOURCE_DIR / "summary.csv"
BINARY_TRIALS = SOURCE_DIR / "all_trials.csv"
BINARY_FOLD_METRICS = ROOT / "data/processed/binary_importance/fold_metrics.csv"
BINARY_PERMUTATION = ROOT / "data/processed/binary_importance/permutation_importances.csv"
BINARY_PERMUTATION_SUMMARY = ROOT / "data/processed/binary_importance/permutation_importances_summary.csv"
BINARY_NATIVE_SUMMARY = ROOT / "data/processed/binary_importance/native_importances_summary.csv"
OUTPUT_DIR = ROOT / "reports/experiment_performance_analysis"
FIGURE_DIR = OUTPUT_DIR / "figures"
BINARY_MODELS = {
    "lr": "Logistic Regression",
    "nb": "Gaussian Naive Bayes",
    "rf": "Random Forest",
    "svm": "Linear SVM",
    "xgb": "XGBoost",
}
METRICS = ("precision", "recall", "f1", "roc_auc")
SOURCE_BINARY_COMMIT = "af2c4b292eb6c737dba1962da21118d744d20a1c"
ANALYSIS_COMMIT = "d09c099"
SOURCE_IMPORTANCE_COMMIT = "0f18b187d7061fe4ea2eecde2ec9ce49a079941d"


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def load_binary_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and cross-check binary aggregate rows against their 25 trial means."""
    summary = pd.read_csv(BINARY_SUMMARY)
    trials = pd.read_csv(BINARY_TRIALS)
    expected_models = set(BINARY_MODELS)
    expected_cutoffs = {20, 40, 60, 80, 100}
    if summary.duplicated(["model", "cutoff"]).any():
        raise ValueError("Binary summary has duplicate model/cutoff rows")
    if set(summary["model"]) != expected_models or set(summary["cutoff"]) != expected_cutoffs:
        raise ValueError("Binary summary does not contain the expected five models and cutoffs")
    if trials.duplicated(["model", "cutoff", "trial"]).any():
        raise ValueError("Binary trial file has duplicate model/cutoff/trial rows")
    counts = trials.groupby(["model", "cutoff"]).size()
    if not counts.eq(25).all() or len(trials) != 625:
        raise ValueError("Expected 25 trial-level rows for each of 25 binary configurations")

    trial_summary = trials.groupby(["model", "cutoff"]).agg(
        **{f"{metric}_mean": (metric, "mean") for metric in METRICS},
        **{f"{metric}_std": (metric, lambda values: values.std(ddof=0)) for metric in METRICS},
    ).reset_index()
    merged = summary.merge(trial_summary, on=["model", "cutoff"], suffixes=("_saved", "_trials"))
    for metric in METRICS:
        for kind in ("mean", "std"):
            error = (merged[f"{metric}_{kind}_saved"] - merged[f"{metric}_{kind}_trials"]).abs().max()
            if error > 1e-10:
                raise ValueError(f"Binary summary mismatch for {metric}_{kind}: {error}")
    return summary, trials


def load_binary_importances(trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Validate the fold records, permutation importance, and their coverage."""
    fold_metrics = pd.read_csv(BINARY_FOLD_METRICS)
    fold_keys = ["model", "cutoff", "trial", "fold"]
    if len(fold_metrics) != 6250 or fold_metrics.duplicated(fold_keys).any():
        raise ValueError("Binary fold metrics must contain 6,250 unique fold records")
    fold_counts = fold_metrics.groupby(["model", "cutoff", "trial"]).size()
    if len(fold_counts) != 625 or not fold_counts.eq(10).all():
        raise ValueError("Expected ten binary fold metrics for every model/cutoff/trial")
    fold_means = fold_metrics.groupby(["model", "cutoff", "trial"], as_index=False)[list(METRICS)].mean()
    merged = fold_means.merge(trials, on=["model", "cutoff", "trial"], suffixes=("_folds", "_trials"))
    max_fold_metric_error = max(
        (merged[f"{metric}_folds"] - merged[f"{metric}_trials"]).abs().max()
        for metric in METRICS
    )
    if max_fold_metric_error > 1e-10:
        raise ValueError(f"Binary fold metrics do not reconcile with all_trials.csv: {max_fold_metric_error}")

    importance = pd.read_csv(BINARY_PERMUTATION_SUMMARY)
    expected_rows = len(BINARY_MODELS) * 5 * 36
    if len(importance) != expected_rows or importance.duplicated(["model", "cutoff", "feature"]).any():
        raise ValueError("Binary permutation summary has missing or duplicate model/cutoff/feature rows")
    if set(importance["model"]) != set(BINARY_MODELS) or set(importance["cutoff"]) != {20, 40, 60, 80, 100}:
        raise ValueError("Binary permutation summary does not cover all models and cutoffs")
    if not importance["complete"].astype(str).str.lower().eq("true").all() or not importance["n_folds"].eq(250).all():
        raise ValueError("Binary permutation importance is incomplete for one or more configurations")
    if importance["feature_group"].ne("all_features").any():
        raise ValueError("Binary permutation importance must use the all_features group")

    raw_importance = pd.read_csv(BINARY_PERMUTATION)
    raw_keys = ["model", "cutoff", "trial", "fold", "feature"]
    if len(raw_importance) != expected_rows * 250 or raw_importance.duplicated(raw_keys).any():
        raise ValueError("Binary fold-level permutation file has missing or duplicate records")
    if set(raw_importance["n_repeats"]) != {3}:
        raise ValueError("Expected three permutations per feature and validation fold")
    raw_summary = raw_importance.groupby(
        ["model", "cutoff", "feature_group", "feature"], as_index=False
    )["importance_mean"].agg(raw_mean="mean", raw_std="std", raw_folds="count")
    checked = importance.merge(raw_summary, on=["model", "cutoff", "feature_group", "feature"])
    if len(checked) != len(importance) or not checked["raw_folds"].eq(250).all():
        raise ValueError("Fold-level permutation records do not cover every summary row")
    perm_error = max(
        (checked["importance_mean"] - checked["raw_mean"]).abs().max(),
        (checked["importance_std"] - checked["raw_std"]).abs().max(),
    )
    if perm_error > 1e-10:
        raise ValueError(f"Permutation summary does not reconcile with fold records: {perm_error}")

    # Keep native tree importances as a separate artifact; they are not comparable across model families.
    native = pd.read_csv(BINARY_NATIVE_SUMMARY)
    if (
        len(native) != 2 * 5 * 36
        or set(native["model"]) != {"rf", "xgb"}
        or not native["complete"].astype(str).str.lower().eq("true").all()
        or not native["n_folds"].eq(250).all()
    ):
        raise ValueError("Expected complete native importance results for binary RF and XGBoost")
    return importance, native, float(max_fold_metric_error)


def save_binary_figures(summary: pd.DataFrame, importance: pd.DataFrame) -> dict[str, Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Path] = {}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model in BINARY_MODELS:
        rows = summary.loc[summary["model"] == model].sort_values("cutoff")
        ax.errorbar(
            rows["cutoff"], rows["f1_mean"], yerr=rows["f1_std"],
            marker="o", capsize=3, linewidth=1.7, label=BINARY_MODELS[model],
        )
    ax.set(title="At-risk-class F1 by course cutoff",
           xlabel="Course progress cutoff (%)", ylabel="F1 (mean ± SD across 25 trials)")
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    figures["binary_f1"] = FIGURE_DIR / "binary_f1_by_cutoff.png"
    fig.savefig(figures["binary_f1"], dpi=180)
    plt.close(fig)

    matrix = summary.pivot(index="model", columns="cutoff", values="f1_mean").reindex(BINARY_MODELS)
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    image = ax.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), [str(x) for x in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), [BINARY_MODELS[x] for x in matrix.index])
    ax.set_xlabel("Course progress cutoff (%)")
    ax.set_ylabel("Model")
    ax.set_title("At-risk-class F1 across model and cutoff")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.iloc[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, label="F1")
    fig.tight_layout()
    figures["binary_heatmap"] = FIGURE_DIR / "binary_f1_model_cutoff_heatmap.png"
    fig.savefig(figures["binary_heatmap"], dpi=180)
    plt.close(fig)

    averaged = importance.groupby(["model", "feature"], as_index=False)["importance_mean"].mean()
    matrix = averaged.pivot(index="feature", columns="model", values="importance_mean")
    matrix = matrix.reindex(columns=list(BINARY_MODELS))
    top_features = averaged.groupby("feature")["importance_mean"].mean().nlargest(5 * len(BINARY_MODELS)).index
    matrix = matrix.loc[matrix.index.intersection(top_features)]
    matrix = matrix.loc[matrix.mean(axis=1).sort_values().index]
    low = min(float(matrix.min().min()), -1e-8)
    high = max(float(matrix.max().max()), 1e-8)
    fig, ax = plt.subplots(figsize=(9, max(5.2, .31 * len(matrix))))
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", norm=TwoSlopeNorm(vmin=low, vcenter=0, vmax=high), aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), [BINARY_MODELS[m] for m in matrix.columns], rotation=20, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_xlabel("Model")
    ax.set_ylabel("Feature")
    ax.set_title("Binary permutation importance (mean ROC-AUC drop across cutoffs)")
    fig.colorbar(image, ax=ax, label="Validation ROC-AUC decrease after permutation")
    fig.tight_layout()
    figures["binary_permutation"] = FIGURE_DIR / "binary_permutation_importance_by_model.png"
    fig.savefig(figures["binary_permutation"], dpi=180)
    plt.close(fig)
    return figures


def make_binary_tables(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    overall = summary.groupby("model", as_index=False).agg(
        **{f"Mean {metric}": (f"{metric}_mean", "mean") for metric in METRICS},
        **{"Mean trial SD (F1)": ("f1_std", "mean")},
    )
    overall["Model"] = overall.pop("model").map(BINARY_MODELS)
    overall = overall[["Model", *[f"Mean {m}" for m in METRICS], "Mean trial SD (F1)"]]
    overall = overall.rename(columns={
        "Mean precision": "Mean precision",
        "Mean recall": "Mean recall",
        "Mean f1": "Mean at-risk F1",
        "Mean roc_auc": "Mean ROC-AUC",
    }).sort_values("Mean at-risk F1", ascending=False)

    f1 = summary.pivot(index="cutoff", columns="model", values=["f1_mean", "f1_std"])
    cutoff_tables: dict[str, pd.DataFrame] = {}
    for metric in METRICS:
        values = summary.pivot(index="cutoff", columns="model", values=[f"{metric}_mean", f"{metric}_std"])
        rows = []
        for cutoff in sorted(summary["cutoff"].unique()):
            row: dict[str, object] = {"Cutoff (%)": int(cutoff)}
            for model in BINARY_MODELS:
                row[BINARY_MODELS[model]] = (
                    f"{values.loc[cutoff, (f'{metric}_mean', model)]:.3f} ± "
                    f"{values.loc[cutoff, (f'{metric}_std', model)]:.3f}"
                )
            rows.append(row)
        cutoff_tables[metric] = pd.DataFrame(rows)

    winners = summary.loc[summary.groupby("cutoff")["f1_mean"].idxmax(), ["cutoff", "model", "f1_mean"]]
    winners = winners.rename(columns={"cutoff": "Cutoff (%)", "model": "Top model", "f1_mean": "Mean at-risk F1"})
    winners["Top model"] = winners["Top model"].map(BINARY_MODELS)
    return overall, cutoff_tables["f1"], winners, cutoff_tables


def make_multiclass_tables(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    overall = summary.groupby("model", as_index=False).agg(
        **{f"Mean {metric}": (f"{metric}_mean", "mean") for metric in METRICS},
        **{"Mean trial SD (F1)": ("f1_std", "mean")},
    )
    overall["Model"] = overall.pop("model").map(MODEL_LABELS)
    overall = overall[["Model", *[f"Mean {m}" for m in METRICS], "Mean trial SD (F1)"]]
    overall = overall.rename(columns={"Mean f1": "Mean macro F1", "Mean roc_auc": "Mean ROC-AUC"})
    overall = overall.sort_values("Mean macro F1", ascending=False)

    importance = pd.read_csv(IMPORTANCE_DEFAULT)
    full = importance.loc[importance["feature_group"] == "all_features"].copy()
    ranks = full.groupby("feature").agg(
        mean_importance=("importance_mean", "mean"),
        across_cutoff_sd=("importance_mean", "std"),
        top10_cutoff_share=("importance_mean", lambda values: 0.0),
    )
    rank_order = full.assign(rank=full.groupby("cutoff")["importance_mean"].rank(ascending=False, method="min"))
    top10 = rank_order.assign(top10=rank_order["rank"] <= 10).groupby("feature")["top10"].mean()
    ranks["top10_cutoff_share"] = top10
    ranks = ranks.sort_values("mean_importance", ascending=False).reset_index()
    fi_table = pd.DataFrame({
        "Feature": ranks["feature"],
        "Mean importance (%)": ranks["mean_importance"] * 100,
        "Across-cutoff SD (pp)": ranks["across_cutoff_sd"] * 100,
        "Top-10 cutoffs": ranks["top10_cutoff_share"],
    })
    group_rows = []
    for feature_group, part in importance.groupby("feature_group"):
        top = part.groupby("feature")["importance_mean"].mean().nlargest(3)
        group_rows.append({
            "Feature group": feature_group,
            "Top RF features across cutoffs": ", ".join(f"{name} ({value:.1%})" for name, value in top.items()),
        })
    return overall, fi_table, pd.DataFrame(group_rows)


def build_report() -> Path:
    binary, trials = load_binary_results()
    binary_importance, binary_native, fold_reconciliation_error = load_binary_importances(trials)
    multiclass = pd.read_csv(SUMMARY_DEFAULT)
    required = {"task", "cutoff", "feature_group", "model", "f1_mean", "f1_std", "roc_auc_mean", "roc_auc_std"}
    if not required.issubset(multiclass.columns) or multiclass.duplicated(["task", "cutoff", "feature_group", "model"]).any():
        raise ValueError("Multiclass summary is missing required fields or has duplicate contexts")

    # Refresh the detailed archive audit and feature-importance report from the fixed archive.
    detail_report = build_multiclass_report(SUMMARY_DEFAULT, IMPORTANCE_DEFAULT, ARCHIVE_DEFAULT,
                                            ROOT / "reports/multiclass_results_analysis")
    progress, folds, archive_stats = load_archive(ARCHIVE_DEFAULT)
    audit, missing = audit_archive(progress, folds)
    binary_overall, binary_f1, binary_winners, binary_cutoff_tables = make_binary_tables(binary)
    multiclass_overall, fi_table, group_fi = make_multiclass_tables(multiclass)
    figures = save_binary_figures(binary, binary_importance)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    binary_overall.to_csv(OUTPUT_DIR / "binary_model_performance.csv", index=False)
    multiclass_overall.to_csv(OUTPUT_DIR / "multiclass_model_performance.csv", index=False)
    fi_table.to_csv(OUTPUT_DIR / "multiclass_rf_feature_importance_ranked.csv", index=False)
    group_fi.to_csv(OUTPUT_DIR / "multiclass_rf_feature_importance_by_group.csv", index=False)

    ranked_perm = binary_importance.groupby(["model", "feature"], as_index=False).agg(
        mean_auc_drop=("importance_mean", "mean"),
        across_cutoff_sd=("importance_mean", "std"),
    )
    ranks = binary_importance.assign(
        rank=binary_importance.groupby(["model", "cutoff"])["importance_mean"].rank(ascending=False, method="min")
    )
    top10_share = ranks.assign(top10=ranks["rank"] <= 10).groupby(["model", "feature"])["top10"].mean()
    ranked_perm = ranked_perm.merge(top10_share.rename("top10_cutoff_share"), on=["model", "feature"])
    ranked_perm["model_label"] = ranked_perm["model"].map(BINARY_MODELS)
    ranked_perm = ranked_perm.sort_values(["model", "mean_auc_drop"], ascending=[True, False])
    ranked_perm.to_csv(OUTPUT_DIR / "binary_permutation_importance_ranked.csv", index=False)
    binary_native.to_csv(OUTPUT_DIR / "binary_native_tree_importance_summary.csv", index=False)

    def rounded_table(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        output = frame.copy()
        for col in columns:
            output[col] = output[col].map(lambda value: fmt(float(value)))
        return output

    binary_overall_md = rounded_table(binary_overall, [c for c in binary_overall if c.startswith("Mean ")])
    multiclass_overall_md = rounded_table(multiclass_overall, [c for c in multiclass_overall if c.startswith("Mean ")])
    imp_display = fi_table.head(15).copy()
    imp_display["Mean importance (%)"] = imp_display["Mean importance (%)"].map(lambda x: fmt(float(x), 2))
    imp_display["Across-cutoff SD (pp)"] = imp_display["Across-cutoff SD (pp)"].map(lambda x: fmt(float(x), 2))
    imp_display["Top-10 cutoffs"] = imp_display["Top-10 cutoffs"].map(lambda x: f"{float(x):.0%}")
    perm_top = ranked_perm.groupby("model", sort=False).head(5).copy()
    perm_top["Model"] = perm_top["model_label"]
    perm_top = perm_top.rename(columns={
        "feature": "Feature",
        "mean_auc_drop": "Mean ROC-AUC drop",
        "across_cutoff_sd": "Across-cutoff SD",
        "top10_cutoff_share": "Top-10 cutoff share",
    })[["Model", "Feature", "Mean ROC-AUC drop", "Across-cutoff SD", "Top-10 cutoff share"]]
    for col in ("Mean ROC-AUC drop", "Across-cutoff SD"):
        perm_top[col] = perm_top[col].map(lambda x: fmt(float(x), 4))
    perm_top["Top-10 cutoff share"] = perm_top["Top-10 cutoff share"].map(lambda x: f"{float(x):.0%}")

    nfolds_expected = int(progress["folds_expected"].sum())
    max_audit_gap = int((audit["folds_expected"] - audit["fold_files"]).clip(lower=0).sum())
    best_binary = binary_overall.iloc[0]
    best_multi = multiclass_overall.iloc[0]
    content = f"""# Binary and Multiclass Performance and Feature Importance

## Scope and source data

This report combines the completed binary experiments with the complete multiclass ablation results. Binary summary and trial records are copied from `origin/feature/binary-experiments` at `{SOURCE_BINARY_COMMIT}`. Fold metrics and permutation-importance files were added by teammate commit `{SOURCE_IMPORTANCE_COMMIT}`. Multiclass summaries and Random Forest feature importances come from the current `main` result files, with the regenerated archive fix `{ANALYSIS_COMMIT}`.

Binary results cover 5 models × 5 cutoffs, with 25 repeated stratified 10-fold trials per context. Binary precision, recall, and F1 are for the at-risk class (`at_risk=1`, fail or withdraw); ROC-AUC uses at-risk scores. Each reported trial is a mean over its 10 validation folds. Multiclass results cover {multiclass['cutoff'].nunique()} cutoffs × {multiclass['feature_group'].nunique()} feature groups × {multiclass['model'].nunique()} models, with 25 trials × 10 folds per context; precision, recall, and F1 are macro-averaged, and ROC-AUC is macro one-vs-rest. The two tasks are reported separately because their target classes and F1 averaging differ.

## Binary performance

The binary runner predicts `at_risk=1` for students who fail or withdraw. It uses the all-features group at all five cutoffs. Across those cutoff contexts, **{best_binary['Model']}** has the highest mean at-risk-class F1 ({best_binary['Mean at-risk F1']:.3f}). The table averages the five cutoff means equally; `Mean trial SD (F1)` is the mean of the within-context standard deviations across 25 trial-level CV means.

{markdown_table(binary_overall_md)}

### Binary metrics by cutoff

Values show mean ± standard deviation across 25 trial-level CV means.

#### At-risk-class F1

{markdown_table(binary_f1)}

#### Precision

{markdown_table(binary_cutoff_tables['precision'])}

#### Recall

{markdown_table(binary_cutoff_tables['recall'])}

#### ROC-AUC

{markdown_table(binary_cutoff_tables['roc_auc'])}

Top at-risk-class F1 model by cutoff:

{markdown_table(binary_winners.assign(**{"Mean at-risk F1": binary_winners["Mean at-risk F1"].map(lambda x: fmt(float(x)))}))}

![At-risk-class F1 by cutoff](figures/{figures['binary_f1'].name})

![Binary F1 heatmap by model and cutoff](figures/{figures['binary_heatmap'].name})

The binary trial file contains {len(trials)} rows, with 25 trial means for each of 25 model/cutoff contexts. Its aggregate means and population standard deviations match `summary.csv` within 1e-10. The new fold file contains 6,250 records; averaging its ten folds within each trial reproduces `all_trials.csv` with maximum metric difference {fold_reconciliation_error:.2e}.

## Multiclass performance

Across the 35 cutoff/feature-group contexts, **{best_multi['Model']}** has the highest mean macro F1 ({best_multi['Mean macro F1']:.3f}). The detailed cutoff, feature-group, and model comparisons are in [the multiclass report](../multiclass_results_analysis/report.md).

{markdown_table(multiclass_overall_md)}

## Feature importance

The binary teammate update provides fold-level permutation importance for all five models: 36 features × 5 cutoffs × 250 folds per model/cutoff, using three permutations on each held-out fold and ROC-AUC decrease as the importance measure. The table below averages importance equally across the five cutoffs; top-10 cutoff share summarizes ranking consistency. Positive values indicate ROC-AUC loss when a feature is shuffled; near-zero or negative values indicate little incremental contribution in this setup.

{markdown_table(perm_top)}

![Binary permutation importance across models](figures/{figures['binary_permutation'].name})

The across-cutoff rankings are available in `binary_permutation_importance_ranked.csv`; per-cutoff summaries and fold-level permutation records are retained in `data/processed/binary_importance/permutation_importances_summary.csv` and `data/processed/binary_importance/permutation_importances.csv`. Native importance summaries are also available for binary RF and XGBoost, but those model-specific scores are not used for cross-model comparison. The multiclass ranking below uses the `all_features` group and averages RF impurity importance across five cutoffs.

{markdown_table(imp_display)}

Top RF features by feature group:

{markdown_table(group_fi)}

See the [detailed multiclass feature-importance analysis](../multiclass_results_analysis/report.md#random-forest-feature-importance) for rankings within each cutoff and feature group. Impurity importance is descriptive, may split or inflate scores among correlated predictors, and is not causal.

## Multiclass fold archive audit

- Summary: {len(multiclass)} rows; {multiclass.duplicated(['task', 'cutoff', 'feature_group', 'model']).sum()} duplicate context keys.
- Archive progress: {archive_stats['progress_complete']}/{archive_stats['progress_rows']} configurations marked complete.
- Fold records: {archive_stats['fold_rows']:,} valid records; {nfolds_expected:,} expected; {max_audit_gap:,} missing.
- Configurations with missing fold records: {len(missing)}.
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
"""
    report_path = OUTPUT_DIR / "report.md"
    report_path.write_text(content, encoding="utf-8")
    print(f"Updated {detail_report}")
    print(f"Wrote {report_path}")
    print(f"Multiclass folds: {archive_stats['fold_rows']:,}/{nfolds_expected:,}; gaps={max_audit_gap:,}")
    return report_path


if __name__ == "__main__":
    build_report()
