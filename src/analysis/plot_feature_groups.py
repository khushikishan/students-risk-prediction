from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis.temporal_analysis import cutoffs, models


root = Path(__file__).resolve().parents[2]
data_folder = root / "data" / "processed" / "analysis"
output = root / "figures" / "feature_groups"

feature_labels = {
    "engagement_only": "Engagement",
    "interaction_only": "Interaction",
    "assessment_only": "Assessment",
    "engagement_interaction": "Engagement + Interaction",
    "engagement_assessment": "Engagement + Assessment",
    "interaction_assessment": "Interaction + Assessment",
    "all_features": "All Features"
}

model_labels = {
    "lr": "LR",
    "svm": "SVM",
    "nb": "NB",
    "rf": "RF",
    "xgb": "XGBoost"
}


# comparing average F1-score across course cutoffs
def plot_feature_group_performance(data):

    fig, ax = plt.subplots(figsize=(10, 6))

    for feature, label in feature_labels.items():

        subset = data[
            data["feature_group"] == feature
        ].sort_values("cutoff")

        ax.plot(
            subset["cutoff"],
            subset["f1_mean"],
            marker="o",
            linewidth=2,
            label=label
        )

    ax.set_title("Feature Group Performance Across Course Cutoffs")
    ax.set_xlabel("Course Completion (%)")
    ax.set_ylabel("Mean Macro F1-score")
    ax.set_xticks(cutoffs)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()

    path = output / "feature_group_performance.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


# comparing feature groups for each model at 20%
def plot_feature_group_heatmap(data):

    data = data[data["metric"] == "f1"]

    table = data.pivot(
        index="model",
        columns="feature_group",
        values="cutoff_20"
    )

    table = table.reindex(
        index=models,
        columns=list(feature_labels)
    )

    assert not table.isna().any().any()

    fig, ax = plt.subplots(figsize=(12, 5.5))

    image = ax.imshow(table.values, cmap="Blues", aspect="auto")

    ax.set_xticks(range(len(feature_labels)))
    ax.set_xticklabels(
        feature_labels.values(),
        rotation=35,
        ha="right"
    )

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([model_labels[m] for m in models])

    ax.set_title("Feature Group F1-score by Model at 20% Course Completion")

    for i in range(len(models)):
        for j in range(len(feature_labels)):

            score = table.iloc[i, j]

            ax.text(
                j, i,
                f"{score:.3f}",
                ha="center",
                va="center",
                color="white" if score > 0.65 else "black",
                fontsize=9
            )

    fig.colorbar(image, ax=ax, label="Macro F1-score")
    fig.tight_layout()

    path = output / "feature_group_heatmap.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


# counting the best feature group across models and cutoffs
def plot_best_feature_groups(data):

    data = data[data["metric"] == "f1"]

    counts = data["best_overall"].value_counts()

    labels = list(feature_labels)
    values = [counts.get(feature, 0) for feature in labels]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.barh(
        [feature_labels[feature] for feature in labels],
        values
    )

    ax.invert_yaxis()
    ax.set_title("Best Feature Groups Across Models and Cutoffs")
    ax.set_xlabel("Number of Times Best (out of 25)")
    ax.set_xlim(0, max(values) + 2)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            value + 0.2,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center"
        )

    fig.tight_layout()

    path = output / "best_feature_groups.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


def main():

    output.mkdir(parents=True, exist_ok=True)

    comparison = pd.read_csv(
        data_folder / "feature_group_comparison.csv"
    )

    by_model = pd.read_csv(
        data_folder / "feature_group_by_model.csv"
    )

    group_cutoffs = pd.read_csv(
        data_folder / "feature_group_cutoffs.csv"
    )

    assert len(comparison) == 35
    assert len(by_model) == 100
    assert len(group_cutoffs) == 140

    plot_feature_group_performance(comparison)
    plot_feature_group_heatmap(group_cutoffs)
    plot_best_feature_groups(by_model)

    print("\nAll feature group figures generated.")


if __name__ == "__main__":
    main()
