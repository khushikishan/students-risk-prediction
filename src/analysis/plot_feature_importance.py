from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


root = Path(__file__).resolve().parents[2]
data_file = root / "data" / "processed" / "binary_importance" / "permutation_importances_summary.csv"
output = root / "figures" / "feature_importance"

models = {
    "lr": "Logistic Regression",
    "svm": "SVM",
    "nb": "Naive Bayes",
    "rf": "Random Forest",
    "xgb": "XGBoost"
}


# plotting the most important features at 20% and 100%
def plot_model_importance(data, model):

    model_data = data[data["model"] == model]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)

    for ax, cutoff in zip(axes, [20, 100]):

        subset = model_data[
            model_data["cutoff"] == cutoff
        ].copy()

        top_features = subset.nlargest(
            10, "importance_mean"
        ).sort_values("importance_mean")

        ax.barh(
            top_features["feature"],
            top_features["importance_mean"]
        )

        ax.axvline(0, color="gray", linewidth=1)
        ax.set_title(f"{cutoff}% Course Completion")
        ax.set_xlabel("Mean Decrease in ROC-AUC")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)

    fig.suptitle(
        f"{models[model]} - Permutation Feature Importance",
        fontsize=15
    )

    fig.tight_layout()

    path = output / f"{model}_feature_importance.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved {path}")


def main():

    output.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(data_file)

    assert len(data) == 900
    assert data["complete"].all()
    assert data["n_folds"].eq(250).all()
    assert not data["importance_mean"].isna().any()

    for model in models:

        model_data = data[data["model"] == model]

        assert len(model_data) == 180

        plot_model_importance(data, model)

    print("\nAll feature importance figures generated.")


if __name__ == "__main__":
    main()
