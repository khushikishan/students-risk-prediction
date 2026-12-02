from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis.temporal_analysis import cutoffs, models


root = Path(__file__).resolve().parents[2]
data_file = root / "data" / "processed" / "analysis" / "feature_group_cutoffs.csv"
output = root / "figures" / "feature_contribution"

feature_groups = {
    "Assessment": "engagement_interaction",
    "Engagement": "interaction_assessment",
    "Interaction": "engagement_assessment"
}

model_labels = {
    "lr": "LR",
    "svm": "SVM",
    "nb": "NB",
    "rf": "RF",
    "xgb": "XGBoost"
}


# calculating contribution by removing one feature group
def calculate_contributions(data):

    data = data[data["metric"] == "f1"]
    rows = []

    for model in models:

        model_data = data[data["model"] == model].set_index("feature_group")

        for cutoff in cutoffs:

            column = f"cutoff_{cutoff}"
            all_score = model_data.loc["all_features", column]

            for feature, without_group in feature_groups.items():

                score_without = model_data.loc[without_group, column]

                rows.append({
                    "model": model,
                    "cutoff": cutoff,
                    "feature_group": feature,
                    "contribution": (all_score - score_without) * 100
                })

    return pd.DataFrame(rows)


# average contribution across course cutoffs
def plot_average_contribution(data):

    average = data.groupby(
        ["cutoff", "feature_group"]
    )["contribution"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for feature in feature_groups:

        subset = average[
            average["feature_group"] == feature
        ].sort_values("cutoff")

        ax.plot(
            subset["cutoff"],
            subset["contribution"],
            marker="o",
            linewidth=2,
            label=feature
        )

    ax.axhline(0, color="gray", linewidth=1)
    ax.set_title("Average Feature Group Contribution")
    ax.set_xlabel("Course Completion (%)")
    ax.set_ylabel("Change in Macro F1-score (percentage points)")
    ax.set_xticks(cutoffs)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    path = output / "average_feature_contribution.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


# comparing contributions between models
def plot_model_contribution(data, cutoff):

    subset = data[data["cutoff"] == cutoff]

    table = subset.pivot(
        index="model",
        columns="feature_group",
        values="contribution"
    )

    table = table.reindex(
        index=models,
        columns=list(feature_groups)
    )

    assert not table.isna().any().any()

    fig, ax = plt.subplots(figsize=(8, 5.5))

    limit = max(abs(table.values.min()), abs(table.values.max()))

    image = ax.imshow(
        table.values,
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    ax.set_xticks(range(len(feature_groups)))
    ax.set_xticklabels(feature_groups.keys())

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([model_labels[m] for m in models])

    ax.set_title(f"Feature Group Contribution at {cutoff}% Course Completion")

    for i in range(len(models)):
        for j in range(len(feature_groups)):

            ax.text(
                j, i,
                f"{table.iloc[i, j]:+.2f}",
                ha="center",
                va="center",
                fontsize=10
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Change in Macro F1-score (percentage points)"
    )

    fig.tight_layout()

    path = output / f"feature_contribution_{cutoff}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


def main():

    output.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(data_file)

    assert len(data) == 140

    contributions = calculate_contributions(data)

    assert len(contributions) == 75
    assert not contributions.isna().any().any()

    plot_average_contribution(contributions)
    plot_model_contribution(contributions, 20)
    plot_model_contribution(contributions, 100)

    print("\nAll feature contribution figures generated.")


if __name__ == "__main__":
    main()
