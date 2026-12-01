import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[2]
processed = root / "data" / "processed"
output = processed / "analysis"

models = ["lr", "svm", "nb", "rf", "xgb"]
cutoffs = [20, 40, 60, 80, 100]
metrics = ["precision", "recall", "f1", "roc_auc"]

individual = [
    "engagement_only",
    "interaction_only",
    "assessment_only"
]

combined = [
    "engagement_interaction",
    "engagement_assessment",
    "interaction_assessment"
]

groups = individual + combined + ["all_features"]


def load_results():
    df = pd.read_csv(processed / "multiclass_all_ablation_summary.csv")
    df = df[df["task"] == "multiclass"].copy()
    df["model"] = df["model"].replace("svm_linear", "svm")

    # checking that all experiments are present
    assert len(df) == 175
    assert not df.duplicated(["model", "cutoff", "feature_group"]).any()
    assert df["n_trials"].eq(25).all()
    assert df["n_splits"].eq(10).all()

    for model in models:
        for cutoff in cutoffs:
            subset = df[(df["model"] == model) & (df["cutoff"] == cutoff)]
            assert set(subset["feature_group"]) == set(groups)

    for metric in metrics:
        assert df[f"{metric}_mean"].between(0, 1).all()
        assert df[f"{metric}_std"].between(0, 1).all()

    print(f"{len(df)} feature configurations validated")
    return df


def compare_groups(df):
    # average scores across all five models
    columns = [metric + "_mean" for metric in metrics]

    results = df.groupby(["cutoff", "feature_group"])[columns].mean()
    results = results.reset_index()

    for metric in metrics:
        results[metric + "_rank"] = results.groupby("cutoff")[
            metric + "_mean"
        ].rank(ascending=False, method="min").astype(int)

    return results


def compare_models(df):
    rows = []

    for model in models:
        for cutoff in cutoffs:
            subset = df[(df["model"] == model) & (df["cutoff"] == cutoff)]
            subset = subset.set_index("feature_group")

            for metric in metrics:
                scores = subset[metric + "_mean"]

                best_individual = scores.loc[individual].idxmax()
                best_combined = scores.loc[combined].idxmax()
                best_overall = scores.idxmax()

                single_score = scores[best_individual]
                combined_score = scores[best_combined]
                all_score = scores["all_features"]

                rows.append({
                    "model": model,
                    "cutoff": cutoff,
                    "metric": metric,
                    "best_individual": best_individual,
                    "individual_score": single_score,
                    "best_combined": best_combined,
                    "combined_score": combined_score,
                    "all_features_score": all_score,
                    "best_overall": best_overall,
                    "best_overall_score": scores[best_overall],
                    "combined_vs_individual": combined_score - single_score,
                    "all_vs_individual": all_score - single_score,
                    "all_vs_combined": all_score - combined_score
                })

    return pd.DataFrame(rows)


def compare_cutoffs(df):
    rows = []

    for model in models:
        for group in groups:
            subset = df[
                (df["model"] == model) &
                (df["feature_group"] == group)
            ].sort_values("cutoff")

            for metric in metrics:
                scores = subset[metric + "_mean"].tolist()

                rows.append({
                    "model": model,
                    "feature_group": group,
                    "metric": metric,
                    "cutoff_20": scores[0],
                    "cutoff_40": scores[1],
                    "cutoff_60": scores[2],
                    "cutoff_80": scores[3],
                    "cutoff_100": scores[4],
                    "improvement": scores[4] - scores[0],
                    "consistent_improvement": all(
                        scores[i] > scores[i - 1]
                        for i in range(1, len(scores))
                    )
                })

    return pd.DataFrame(rows)


def compare_contribution(df):
    rows = []

    # feature groups remaining after removing one source
    remaining = {
        "engagement": "interaction_assessment",
        "interaction": "engagement_assessment",
        "assessment": "engagement_interaction"
    }

    for model in models:
        for cutoff in cutoffs:
            subset = df[(df["model"] == model) & (df["cutoff"] == cutoff)]
            subset = subset.set_index("feature_group")

            for group in remaining:
                row = {
                    "model": model,
                    "cutoff": cutoff,
                    "removed_group": group,
                    "remaining_features": remaining[group]
                }

                for metric in metrics:
                    column = metric + "_mean"
                    full = subset.loc["all_features", column]
                    reduced = subset.loc[remaining[group], column]

                    row[metric + "_contribution"] = full - reduced

                rows.append(row)

    return pd.DataFrame(rows)


def main():
    output.mkdir(parents=True, exist_ok=True)

    df = load_results()

    group_results = compare_groups(df)
    model_results = compare_models(df)
    cutoff_results = compare_cutoffs(df)
    contribution = compare_contribution(df)

    print("\nAVERAGE F1 BY FEATURE GROUP")
    print(group_results.pivot(
        index="feature_group",
        columns="cutoff",
        values="f1_mean"
    ).round(4).to_string())

    print("\nBEST FEATURE GROUP AT EACH CUTOFF")
    best = group_results[group_results["f1_rank"] == 1]
    print(best[["cutoff", "feature_group", "f1_mean"]]
          .round(4).to_string(index=False))

    print("\nBEST FEATURE GROUP BY MODEL")
    f1 = model_results[model_results["metric"] == "f1"]
    print(f1[[
        "model", "cutoff", "best_individual",
        "best_combined", "best_overall", "best_overall_score"
    ]].round(4).to_string(index=False))

    print("\nAVERAGE F1 IMPROVEMENT BY FEATURE GROUP")
    f1 = cutoff_results[cutoff_results["metric"] == "f1"]
    print(f1.groupby("feature_group")["improvement"]
          .mean().sort_values(ascending=False).round(4).to_string())

    print("\nAVERAGE F1 CONTRIBUTION BY FEATURE SOURCE")
    print(contribution.pivot_table(
        index="removed_group",
        columns="cutoff",
        values="f1_contribution",
        aggfunc="mean"
    ).round(4).to_string())

    group_results.to_csv(output / "feature_group_comparison.csv", index=False)
    model_results.to_csv(output / "feature_group_by_model.csv", index=False)
    cutoff_results.to_csv(output / "feature_group_cutoffs.csv", index=False)
    contribution.to_csv(output / "feature_contribution.csv", index=False)

    print("\nSaved feature_group_comparison.csv")
    print("Saved feature_group_by_model.csv")
    print("Saved feature_group_cutoffs.csv")
    print("Saved feature_contribution.csv")


if __name__ == "__main__":
    main()
