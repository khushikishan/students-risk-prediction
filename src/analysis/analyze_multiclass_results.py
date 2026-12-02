"""Build a reproducible performance and feature-importance report."""
from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_DEFAULT = ROOT / "data/processed/multiclass_all_ablation_summary.csv"
IMPORTANCE_DEFAULT = ROOT / "data/processed/multiclass_rf_feature_importances.csv"
ARCHIVE_DEFAULT = ROOT / "data/archives/multiclass_results_complete.tar.gz"
OUTPUT_DEFAULT = ROOT / "reports/multiclass_results_analysis"
KEYS = ["task", "cutoff", "feature_group", "model"]
METRICS = ["precision", "recall", "f1", "roc_auc"]
MODEL_LABELS = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lr": "Logistic Regression",
    "nb": "Gaussian Naive Bayes",
    "svm_linear": "Linear SVM",
}


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small, dependency-free Markdown table."""
    values = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in values)
    return "\n".join(lines)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def load_archive(archive_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read progress and valid fold records directly from the compressed archive."""
    with tarfile.open(archive_path, mode="r:gz") as archive:
        progress_member = next(
            (member for member in archive if member.name.endswith("/progress.csv")),
            None,
        )
        if progress_member is None:
            raise ValueError(f"Archive is missing progress.csv: {archive_path}")
        progress_file = archive.extractfile(progress_member)
        if progress_file is None:
            raise ValueError("Could not read progress.csv from the run archive")
        progress = pd.read_csv(progress_file)

    fold_rows: list[dict] = []
    fold_pattern = re.compile(
        r"(?:^|/)parts/c(?P<cutoff>\d+)/(?P<group>[^/]+)/"
        r"(?P<model>[^/]+)/t(?P<trial>\d+)_f(?P<fold>\d+)\.json$"
    )
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or Path(member.name).name.startswith("._"):
                continue
            match = fold_pattern.search(member.name)
            if match is None:
                continue
            file_obj = archive.extractfile(member)
            if file_obj is None:
                continue
            try:
                row = json.load(file_obj)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if row.get("complete") is True:
                fold_rows.append(row)

    folds = pd.DataFrame(fold_rows)
    audit = {
        "progress_rows": len(progress),
        "progress_complete": int(progress["complete"].astype(str).str.lower().eq("true").sum()),
        "fold_rows": len(folds),
    }
    return progress, folds, audit


def audit_archive(progress: pd.DataFrame, folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check archived fold files against every expected trial/fold pair."""
    required_progress = set(KEYS + ["n_trials", "n_splits", "folds_expected"])
    missing_progress = sorted(required_progress - set(progress.columns))
    if missing_progress:
        raise ValueError(f"Archive progress is missing columns: {missing_progress}")
    if progress.duplicated(KEYS).any():
        raise ValueError("Archive progress contains duplicate configuration rows")

    required_folds = set(KEYS + ["trial", "fold"])
    missing_fold_columns = sorted(required_folds - set(folds.columns))
    if not folds.empty and missing_fold_columns:
        raise ValueError(f"Archived folds are missing columns: {missing_fold_columns}")

    fold_pairs: dict[tuple[str, int, str, str], Counter] = {}
    for row in folds.itertuples(index=False):
        key = (str(row.task), int(row.cutoff), str(row.feature_group), str(row.model))
        pair = (int(row.trial), int(row.fold))
        fold_pairs.setdefault(key, Counter())[pair] += 1

    expected_rows = []
    for row in progress.itertuples(index=False):
        key = (str(row.task), int(row.cutoff), str(row.feature_group), str(row.model))
        expected_trials, expected_splits = int(row.n_trials), int(row.n_splits)
        expected_pairs = {
            (trial, fold)
            for trial in range(1, expected_trials + 1)
            for fold in range(1, expected_splits + 1)
        }
        pair_counts = fold_pairs.get(key, Counter())
        actual_pairs = set(pair_counts)
        duplicate_pairs = sum(count > 1 for count in pair_counts.values())
        missing_pairs = expected_pairs - actual_pairs
        unexpected_pairs = actual_pairs - expected_pairs
        expected = int(row.folds_expected)
        actual = sum(pair_counts.values())
        pair_complete = not duplicate_pairs and not missing_pairs and not unexpected_pairs
        expected_rows.append({
            "task": key[0],
            "cutoff": key[1],
            "feature_group": key[2],
            "model": key[3],
            "folds_expected": expected,
            "fold_files": actual,
            "duplicate_trial_folds": duplicate_pairs,
            "missing_trial_folds": len(missing_pairs),
            "unexpected_trial_folds": len(unexpected_pairs),
            "progress_complete": str(row.complete).lower() == "true",
            "archive_complete": actual == expected and pair_complete,
        })
    audit_frame = pd.DataFrame(expected_rows)
    return audit_frame, audit_frame.loc[~audit_frame["archive_complete"]].copy()


def validate_fold_metrics(summary: pd.DataFrame, folds: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Recompute metrics, requiring fold records for every summary configuration."""
    required = set(KEYS + ["trial"] + METRICS)
    if not folds.empty and not required.issubset(folds.columns):
        missing = sorted(required - set(folds.columns))
        raise ValueError(f"Archived folds are missing columns: {missing}")
    if summary.duplicated(KEYS).any():
        raise ValueError("Summary contains duplicate configuration keys")

    compare_cols = [f"{metric}_{kind}" for metric in METRICS for kind in ("mean", "std")]
    records = []
    if not folds.empty:
        trial_means = folds.groupby(KEYS + ["trial"], as_index=False)[METRICS].mean()
        for key, group in trial_means.groupby(KEYS):
            record = dict(zip(KEYS, key))
            for metric in METRICS:
                record[f"{metric}_mean"] = group[metric].mean()
                record[f"{metric}_std"] = group[metric].std(ddof=1)
            records.append(record)
    recomputed = pd.DataFrame(records, columns=KEYS + compare_cols)
    expected_keys = set(summary[KEYS].itertuples(index=False, name=None))
    observed_keys = set(recomputed[KEYS].itertuples(index=False, name=None))
    missing_keys = sorted(expected_keys - observed_keys)
    unexpected_keys = sorted(observed_keys - expected_keys)
    if missing_keys or unexpected_keys:
        raise ValueError(
            "Fold metric configurations do not match the processed summary; "
            f"missing from folds={missing_keys[:5]}, unexpected in folds={unexpected_keys[:5]}"
        )

    merged = summary[KEYS + compare_cols].merge(
        recomputed[KEYS + compare_cols],
        on=KEYS,
        how="inner",
        suffixes=("_summary", "_folds"),
    )
    errors = []
    for column in compare_cols:
        errors.extend(
            np.abs(merged[f"{column}_summary"] - merged[f"{column}_folds"])
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .tolist()
        )
    return merged, max(errors, default=float("nan"))


def make_figures(
    summary: pd.DataFrame,
    importance: pd.DataFrame,
    folds: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Path]:
    """Create labeled plots for performance, feature groups, importances, and fit time."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Path] = {}

    full = summary.loc[summary["feature_group"] == "all_features"].copy()
    fig, ax = plt.subplots(figsize=(8.4, 5.1))
    for model, group in full.groupby("model", sort=False):
        group = group.sort_values("cutoff")
        ax.errorbar(
            group["cutoff"],
            group["f1_mean"],
            yerr=group["f1_std"],
            marker="o",
            capsize=3,
            linewidth=1.7,
            label=MODEL_LABELS.get(model, model),
        )
    ax.set(title="Macro F1 by course cutoff using all features",
           xlabel="Course progress cutoff (%)", ylabel="Macro F1 (mean ± trial SD)")
    ax.set_xticks(sorted(full["cutoff"].unique()))
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Model", fontsize=8)
    fig.tight_layout()
    figures["f1_by_cutoff"] = out_dir / "f1_by_cutoff_all_features.png"
    fig.savefig(figures["f1_by_cutoff"], dpi=180)
    plt.close(fig)

    matrix = summary.pivot_table(
        index="feature_group", columns="model", values="f1_mean", aggfunc="mean"
    )
    matrix = matrix.reindex(columns=[m for m in MODEL_LABELS if m in matrix.columns])
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    image = ax.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), [MODEL_LABELS.get(m, m) for m in matrix.columns], rotation=25, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title("Mean macro F1 by model and feature group")
    ax.set_xlabel("Model")
    ax.set_ylabel("Feature group")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.iloc[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Mean macro F1 across five cutoffs")
    fig.tight_layout()
    figures["f1_by_group"] = out_dir / "f1_by_feature_group_and_model.png"
    fig.savefig(figures["f1_by_group"], dpi=180)
    plt.close(fig)

    global_importance = importance.loc[importance["feature_group"] == "all_features"].copy()
    importance_summary = global_importance.groupby("feature").agg(
        mean_importance=("importance_mean", "mean"),
        cutoff_sd=("importance_mean", "std"),
    )
    ranks = global_importance.assign(
        rank=global_importance.groupby("cutoff")["importance_mean"].rank(ascending=False, method="min")
    )
    top_frequency = ranks.assign(top10=ranks["rank"] <= 10).groupby("feature")["top10"].mean()
    importance_summary["top10_cutoff_share"] = top_frequency
    top = importance_summary.sort_values("mean_importance").tail(15)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(top.index, top["mean_importance"] * 100, color="#527a9b")
    ax.errorbar(
        top["mean_importance"] * 100,
        top.index,
        xerr=top["cutoff_sd"].fillna(0) * 100,
        fmt="none",
        ecolor="#263746",
        capsize=2,
    )
    ax.set_title("Top Random Forest features in the all-features group")
    ax.set_xlabel("Mean impurity importance across five cutoffs (%)")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    figures["top_features"] = out_dir / "rf_top_features_all_features.png"
    fig.savefig(figures["top_features"], dpi=180)
    plt.close(fig)

    if not folds.empty and "fit_seconds" in folds:
        order = [model for model in MODEL_LABELS if model in set(folds["model"])]
        samples = [folds.loc[folds["model"] == model, "fit_seconds"].dropna().to_numpy() for model in order]
        fig, ax = plt.subplots(figsize=(8.4, 5.1))
        ax.boxplot(samples, tick_labels=[MODEL_LABELS[m] for m in order], showfliers=False)
        ax.set_title("Per-fold preprocessing, fit, and scoring time")
        ax.set_xlabel("Model")
        ax.set_ylabel("Seconds per archived fold")
        ax.tick_params(axis="x", labelrotation=18)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        figures["fit_time"] = out_dir / "per_fold_fit_time_by_model.png"
        fig.savefig(figures["fit_time"], dpi=180)
        plt.close(fig)
    return figures


def build_report(
    summary_path: Path,
    importance_path: Path,
    archive_path: Path,
    out_dir: Path,
) -> Path:
    summary = pd.read_csv(summary_path)
    importance = pd.read_csv(importance_path)
    required_summary = set(KEYS + [f"{m}_{k}" for m in METRICS for k in ("mean", "std")])
    missing_cols = sorted(required_summary - set(summary.columns))
    if missing_cols:
        raise ValueError(f"Summary is missing columns: {missing_cols}")
    if summary.duplicated(KEYS).any():
        raise ValueError("Summary contains duplicate task/cutoff/group/model rows")

    progress, folds, archive_stats = load_archive(archive_path)
    archive_audit, missing_folds = audit_archive(progress, folds)
    recon, max_reconciliation_error = validate_fold_metrics(summary, folds)

    groups = summary.groupby("model", sort=False)
    overall_rows = []
    for model, frame in groups:
        overall_rows.append({
            "Model": MODEL_LABELS.get(model, model),
            "Mean precision": frame["precision_mean"].mean(),
            "Mean recall": frame["recall_mean"].mean(),
            "Mean macro F1": frame["f1_mean"].mean(),
            "Mean ROC-AUC": frame["roc_auc_mean"].mean(),
            "Mean trial SD (F1)": frame["f1_std"].mean(),
            "Lowest context F1": frame["f1_mean"].min(),
            "Highest context F1": frame["f1_mean"].max(),
        })
    overall = pd.DataFrame(overall_rows).sort_values("Mean macro F1", ascending=False)

    wins = []
    for metric, label in (("f1", "Macro F1"), ("roc_auc", "ROC-AUC")):
        winners = summary.loc[summary.groupby(["cutoff", "feature_group"])[f"{metric}_mean"].idxmax()]
        counts = winners["model"].value_counts()
        wins.append({"Metric": label, **{MODEL_LABELS.get(model, model): int(counts.get(model, 0)) for model in MODEL_LABELS}})
    win_table = pd.DataFrame(wins).fillna(0)

    by_group = summary.groupby(["feature_group", "model"], as_index=False)[["f1_mean", "roc_auc_mean"]].mean()
    f1_matrix = by_group.pivot(index="feature_group", columns="model", values="f1_mean")
    f1_matrix = f1_matrix.reindex(columns=[m for m in MODEL_LABELS if m in f1_matrix.columns])

    full = summary.loc[summary["feature_group"] == "all_features"]
    f1_cutoff = full.pivot(index="cutoff", columns="model", values=["f1_mean", "f1_std"])
    auc_cutoff = full.pivot(index="cutoff", columns="model", values=["roc_auc_mean", "roc_auc_std"])
    model_order = [m for m in MODEL_LABELS if m in set(summary["model"])]
    cutoff_rows = []
    for cutoff in sorted(summary["cutoff"].unique()):
        row = {"Cutoff (%)": int(cutoff)}
        for model in model_order:
            row[MODEL_LABELS[model]] = (
                f"{f1_cutoff.loc[cutoff, ('f1_mean', model)]:.3f} ± "
                f"{f1_cutoff.loc[cutoff, ('f1_std', model)]:.3f}"
            )
        cutoff_rows.append(row)
    cutoff_table = pd.DataFrame(cutoff_rows)

    auc_rows = []
    for cutoff in sorted(summary["cutoff"].unique()):
        row = {"Cutoff (%)": int(cutoff)}
        for model in model_order:
            row[MODEL_LABELS[model]] = (
                f"{auc_cutoff.loc[cutoff, ('roc_auc_mean', model)]:.3f} ± "
                f"{auc_cutoff.loc[cutoff, ('roc_auc_std', model)]:.3f}"
            )
        auc_rows.append(row)
    auc_table = pd.DataFrame(auc_rows)

    group_best = by_group.loc[by_group.groupby("model")["f1_mean"].idxmax()].copy()
    group_best["model"] = group_best["model"].map(lambda m: MODEL_LABELS.get(m, m))
    group_best = group_best.rename(columns={"feature_group": "Best mean-F1 group", "model": "Model", "f1_mean": "Mean macro F1", "roc_auc_mean": "Mean ROC-AUC"})

    global_importance = importance.loc[importance["feature_group"] == "all_features"].copy()
    imp_summary = global_importance.groupby("feature").agg(
        contexts=("cutoff", "nunique"),
        mean_importance=("importance_mean", "mean"),
        across_cutoff_sd=("importance_mean", "std"),
        mean_reported_fold_sd=("importance_std", "mean"),
    )
    ranks = global_importance.assign(
        rank=global_importance.groupby("cutoff")["importance_mean"].rank(ascending=False, method="min")
    )
    top10_share = ranks.assign(top10=ranks["rank"] <= 10).groupby("feature")["top10"].mean()
    imp_summary["top10_cutoff_share"] = top10_share
    imp_top = imp_summary.sort_values("mean_importance", ascending=False).head(15).reset_index()
    imp_table = pd.DataFrame({
        "Feature": imp_top["feature"],
        "Mean importance (%)": (imp_top["mean_importance"] * 100).map(lambda x: fmt(x, 2)),
        "Across-cutoff SD (pp)": (imp_top["across_cutoff_sd"] * 100).map(lambda x: fmt(x, 2)),
        "Top-10 cutoffs": imp_top["top10_cutoff_share"].map(lambda x: f"{x:.0%}"),
    })
    cutoff_top_rows = []
    for cutoff, part in global_importance.groupby("cutoff"):
        best = part.nlargest(3, "importance_mean")
        cutoff_top_rows.append({"Cutoff (%)": int(cutoff), "Top 3 RF features": ", ".join(best["feature"].tolist())})
    cutoff_top = pd.DataFrame(cutoff_top_rows)
    group_importance_rows = []
    for group_name, frame in importance.groupby("feature_group"):
        ranked = frame.groupby("feature")["importance_mean"].mean().sort_values(ascending=False).head(3)
        group_importance_rows.append({
            "Feature group": group_name,
            "Top 3 RF features (mean importance across cutoffs)": ", ".join(
                f"{feature} ({value:.1%})" for feature, value in ranked.items()
            ),
        })
    group_importance_table = pd.DataFrame(group_importance_rows)

    runtime_table = pd.DataFrame()
    if not folds.empty and "fit_seconds" in folds:
        runtime_table = folds.groupby("model")["fit_seconds"].agg(
            folds="count", mean_seconds="mean", median_seconds="median", p90_seconds=lambda x: x.quantile(.9)
        ).reset_index()
        runtime_table["model"] = runtime_table["model"].map(lambda m: MODEL_LABELS.get(m, m))
        runtime_table = runtime_table.rename(columns={
            "model": "Model", "folds": "Archived folds", "mean_seconds": "Mean seconds",
            "median_seconds": "Median seconds", "p90_seconds": "90th percentile seconds",
        })

    figures = make_figures(summary, importance, folds, out_dir / "figures")
    expected_cutoffs = sorted(summary["cutoff"].unique())
    expected_groups = sorted(summary["feature_group"].unique())
    expected_models = sorted(summary["model"].unique())
    best_f1 = overall.iloc[0]
    best_auc = overall.sort_values("Mean ROC-AUC", ascending=False).iloc[0]
    best_context = summary.loc[summary["f1_mean"].idxmax()]
    group_overall = summary.groupby("feature_group")["f1_mean"].mean()
    all_features_mean = float(group_overall["all_features"])
    single_groups = group_overall.loc[["engagement_only", "interaction_only", "assessment_only"]]
    best_single_name = str(single_groups.idxmax())
    best_single_mean = float(single_groups.max())
    delta_all = all_features_mean - best_single_mean
    missing_lines = "\n".join(
        f"- cutoff {r.cutoff}%, `{r.feature_group}`, `{r.model}`: "
        f"{r.fold_files}/{r.folds_expected} fold files, {r.missing_trial_folds} missing trial/fold pairs, "
        f"{r.duplicate_trial_folds} duplicate pairs, {r.unexpected_trial_folds} unexpected pairs "
        f"(progress marks complete={r.progress_complete})"
        for r in missing_folds.itertuples(index=False)
    ) or "- All expected fold records are present."
    archive_detail = (
        "All expected fold records are present, so the archive supports fold-level reanalysis for every configuration."
        if missing_folds.empty
        else "The processed aggregate summary still includes all configurations, but missing fold shards limit paired fold-level reanalysis."
    )
    archive_limitation = (
        "- Missing fold shards limit fold-level auditing and runtime comparisons.\n"
        if not missing_folds.empty
        else ""
    )

    overall_display = overall.copy()
    for column in overall_display.columns[1:]:
        overall_display[column] = overall_display[column].map(lambda value: fmt(float(value)))
    win_display = win_table.copy()
    for column in win_display.columns[1:]:
        win_display[column] = win_display[column].astype(int)
    group_display = f1_matrix.reset_index().rename(columns={"feature_group": "Feature group"})
    group_display.columns = ["Feature group"] + [MODEL_LABELS.get(c, c) for c in group_display.columns[1:]]
    for column in group_display.columns[1:]:
        group_display[column] = group_display[column].map(lambda value: fmt(float(value)))

    recon_text = (
        f"Fold-level metric means and trial standard deviations reconcile with the processed summary "
        f"for {len(recon)} archived configurations; maximum absolute difference: {max_reconciliation_error:.2e}."
        if len(recon) and np.isfinite(max_reconciliation_error)
        else "Fold-level metrics were not available for reconciliation."
    )
    metric_rows = len(summary)
    content = f"""# Multiclass Model Performance and Feature Importance

## Executive summary

- The processed summary contains **{metric_rows} unique configurations**: {len(expected_cutoffs)} cutoffs × {len(expected_groups)} feature groups × {len(expected_models)} models. The recorded cutoffs are {', '.join(map(str, expected_cutoffs))}%; feature groups: {', '.join(f'`{x}`' for x in expected_groups)}.
- Across the 35 cutoff/feature-group contexts, **{best_f1['Model']}** has the highest unweighted mean macro F1 ({best_f1['Mean macro F1']:.3f}); **{best_auc['Model']}** has the highest mean ROC-AUC ({best_auc['Mean ROC-AUC']:.3f}).
- The strongest individual context is cutoff {int(best_context['cutoff'])}%, `{best_context['feature_group']}`, `{best_context['model']}` (mean macro F1 {best_context['f1_mean']:.3f}).
- Averaged equally over all model/cutoff rows, `all_features` is {delta_all:+.3f} macro F1 relative to the best single-source group (`{best_single_name}`, {best_single_mean:.3f}).
- This overall difference masks model-specific patterns: all features is the best group for RF, XGBoost, Logistic Regression, and Linear SVM; Naive Bayes performs best on assessments alone.
- The result set includes **{metric_rows} model/configuration rows** across all five model tracks.

## Experiment and metric interpretation

The source summary records 25 trials of stratified 10-fold cross-validation at each cutoff and feature group. Precision, recall, and F1 are macro-averaged across classes within each fold; multiclass ROC-AUC uses one-vs-rest macro averaging. The reported `*_std` values are standard deviations across the 25 trial-level means. Rows are averaged equally across cutoff/feature-group contexts in this report; they are not pooled predictions or independent observations.

The summary files report {summary['n_trials'].nunique()} distinct trial count(s) ({', '.join(map(str, sorted(summary['n_trials'].unique())))}), {summary['n_splits'].nunique()} distinct fold count(s) ({', '.join(map(str, sorted(summary['n_splits'].unique())))}). Where applicable, archived fold records carry `n_estimators={', '.join(map(str, sorted(folds['n_estimators'].dropna().unique())) )}`. Model rows are `{', '.join(expected_models)}`.

## Overall model performance

Each model’s row below averages its 35 reported context means. `Mean trial SD (F1)` averages the per-context standard deviations across trial-level F1 means; context minima and maxima show how performance varies across cutoffs and feature groups.

{markdown_table(overall_display)}

Model wins across the 35 contexts:

{markdown_table(win_display)}

## Performance by cutoff with all features

Values are mean ± standard deviation across the 25 trial-level means.

### Macro F1

{markdown_table(cutoff_table)}

### ROC-AUC

{markdown_table(auc_table)}

![Macro F1 by cutoff for the all-features group](figures/{figures['f1_by_cutoff'].name})

The error bars are the reported trial standard deviations, not confidence intervals for independent test samples.

## Feature-group comparison

Mean macro F1 by feature group and model, averaged equally across the five cutoffs:

{markdown_table(group_display)}

Best mean-F1 feature group for each model:

{markdown_table(pd.DataFrame({
    'Model': group_best['Model'],
    'Best mean-F1 group': group_best['Best mean-F1 group'],
    'Mean macro F1': group_best['Mean macro F1'].map(lambda x: fmt(float(x))),
    'Mean ROC-AUC': group_best['Mean ROC-AUC'].map(lambda x: fmt(float(x))),
}))}

![Mean macro F1 by model and feature group](figures/{figures['f1_by_group'].name})

The feature groups are intentionally overlapping. In particular, `engagement_only` includes broad VLE aggregates such as `total_vle_clicks`, `vle_event_count`, and `active_vle_days`, which include forum and collaborative activity. It is therefore not a purely non-interaction signal.

## Random Forest feature importance

To make feature scores comparable, the global ranking below uses only the `all_features` group and averages each feature’s RF impurity importance across the five cutoffs. Across-cutoff SD describes sensitivity to course cutoff; `Top-10 cutoffs` counts how often the feature is among the ten largest importances.

{markdown_table(imp_table)}

Top three full-model RF features by cutoff:

{markdown_table(cutoff_top)}

Top three RF features within each feature group, averaged across cutoffs:

{markdown_table(group_importance_table)}

![Top Random Forest features in the all-features group](figures/{figures['top_features'].name})

Impurity-based importance is descriptive, can distribute or inflate importance among correlated predictors, and does not establish that a feature causes risk. The ranking is conditional on the RF model, feature set, and this dataset.

## Fold archive and consistency audit

- Processed summary: {len(summary)} rows, {summary.duplicated(KEYS).sum()} duplicate configuration keys.
- Archive progress: {archive_stats['progress_complete']}/{archive_stats['progress_rows']} configurations marked complete.
- Valid fold JSON records present: {archive_stats['fold_rows']:,}. The progress file expects {int(progress['folds_expected'].sum()):,} fold records.
- {recon_text}
- Fold shard completeness:
{missing_lines}

{archive_detail} Fold-level metric reconciliation and runtime summaries use the archived records.

## Per-fold runtime

`fit_seconds` measures each fold’s preprocessing, fit, and scoring work as recorded by the runner. These are per-fold durations, not total experiment wall time; parallel fold tasks overlap. Runtime statistics use only fold records present in the archive.

{markdown_table(runtime_table.assign(**{
    col: runtime_table[col].map(lambda x: fmt(float(x), 2))
    for col in ['Mean seconds', 'Median seconds', '90th percentile seconds']
}) if not runtime_table.empty else runtime_table)}

![Per-fold processing and model time by model](figures/{figures['fit_time'].name})

## Limitations

- These results are repeated cross-validation estimates on one processed dataset; they do not measure performance on an external cohort or deployment setting.
- The standard deviations summarize trial-level CV means. No significance tests are reported; repeated splits share observations and should not be treated as independent samples.
{archive_limitation}- RF impurity importance is not causal and can be unstable under correlated features.

## Reproduce this report

From the repository root, run:

```powershell
python -m src.analysis.analyze_multiclass_results
```

Optional input/output paths are available through `--summary`, `--importance`, `--archive`, and `--out-dir`.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.md"
    report_path.write_text(content, encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=SUMMARY_DEFAULT)
    parser.add_argument("--importance", type=Path, default=IMPORTANCE_DEFAULT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = build_report(args.summary, args.importance, args.archive, args.out_dir)
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
