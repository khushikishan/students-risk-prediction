from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.analysis.temporal_analysis import (
    load_results,
    validate_results,
    cutoffs,
    models,
    metrics
)


root = Path(__file__).resolve().parents[2]
output = root / "figures"

model_labels = {
    "lr": "Logistic Regression",
    "svm": "SVM",
    "nb": "Naive Bayes",
    "rf": "Random Forest",
    "xgb": "XGBoost"
}

metric_labels = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC"
}


# plotting one metric for all models
def plot_metric(results, task, metric):

    data = results[results["task"] == task]
    folder = output / task
    folder.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for model in models:

        subset = data[data["model"] == model].sort_values("cutoff")

        ax.plot(
            subset["cutoff"],
            subset[f"{metric}_mean"],
            marker="o",
            linewidth=2,
            label=model_labels[model]
        )

    ax.set_title(f"{task.capitalize()} Classification - {metric_labels[metric]}")
    ax.set_xlabel("Course Completion (%)")
    ax.set_ylabel(metric_labels[metric])
    ax.set_xticks(cutoffs)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    path = folder / f"{metric}_across_cutoffs.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


# plotting all four metrics together
def plot_all_metrics(results, task):

    data = results[results["task"] == task]
    folder = output / task
    folder.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        sharex=True,
        sharey=True
    )

    for ax, metric in zip(axes.flat, metrics):

        for model in models:

            subset = data[data["model"] == model].sort_values("cutoff")

            ax.plot(
                subset["cutoff"],
                subset[f"{metric}_mean"],
                marker="o",
                linewidth=2,
                label=model_labels[model]
            )

        ax.set_title(metric_labels[metric])
        ax.set_xlabel("Course Completion (%)")
        ax.set_ylabel(metric_labels[metric])
        ax.set_xticks(cutoffs)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.01)
    )

    fig.suptitle(
        f"{task.capitalize()} Classification - Model Performance",
        fontsize=15
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.95])

    path = folder / "all_metrics.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


def main():

    results = load_results()
    validate_results(results)

    for task in ["binary", "multiclass"]:

        for metric in metrics:
            plot_metric(results, task, metric)

        plot_all_metrics(results, task)

    print("\nAll model performance figures generated.")


if __name__ == "__main__":
    main()
