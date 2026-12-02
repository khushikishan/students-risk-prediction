import pandas as pd
import pytest

from src.analysis import feature_comparison as fc


@pytest.fixture
def results():
    rows = []

    scores = {
        "engagement_only": 0.40,
        "interaction_only": 0.30,
        "assessment_only": 0.65,
        "engagement_interaction": 0.50,
        "engagement_assessment": 0.75,
        "interaction_assessment": 0.70,
        "all_features": 0.80
    }

    # known scores with different values for each model and cutoff
    for i, model in enumerate(fc.models):
        for j, cutoff in enumerate(fc.cutoffs):
            for group, score in scores.items():
                f1 = score + i * 0.01 + j * 0.02

                row = {
                    "task": "multiclass",
                    "model": model,
                    "cutoff": cutoff,
                    "feature_group": group,
                    "n_trials": 25,
                    "n_splits": 10
                }

                row["f1_mean"] = f1
                row["precision_mean"] = f1 + 0.02
                row["recall_mean"] = f1 - 0.02
                row["roc_auc_mean"] = f1 + 0.04

                for metric in fc.metrics:
                    row[metric + "_std"] = 0.01

                rows.append(row)

    return pd.DataFrame(rows)


def test_group_average(results):
    summary = fc.compare_groups(results)

    row = summary[
        (summary["cutoff"] == 20) &
        (summary["feature_group"] == "assessment_only")
    ].iloc[0]

    # average of 0.65, 0.66, 0.67, 0.68 and 0.69
    assert row["f1_mean"] == pytest.approx(0.67)
    assert row["precision_mean"] == pytest.approx(0.69)
    assert row["recall_mean"] == pytest.approx(0.65)
    assert row["roc_auc_mean"] == pytest.approx(0.71)


def test_feature_group_ranking(results):
    summary = fc.compare_groups(results)
    early = summary[summary["cutoff"] == 20]
    early = early.set_index("feature_group")

    assert early.loc["all_features", "f1_rank"] == 1
    assert early.loc["assessment_only", "f1_rank"] == 4
    assert early.loc["interaction_only", "f1_rank"] == 7


def test_best_features_by_model(results):
    summary = fc.compare_models(results)

    row = summary[
        (summary["model"] == "lr") &
        (summary["cutoff"] == 20) &
        (summary["metric"] == "f1")
    ].iloc[0]

    assert row["best_individual"] == "assessment_only"
    assert row["best_combined"] == "engagement_assessment"
    assert row["best_overall"] == "all_features"

    assert row["individual_score"] == pytest.approx(0.65)
    assert row["combined_score"] == pytest.approx(0.75)
    assert row["all_features_score"] == pytest.approx(0.80)

    assert row["combined_vs_individual"] == pytest.approx(0.10)
    assert row["all_vs_individual"] == pytest.approx(0.15)
    assert row["all_vs_combined"] == pytest.approx(0.05)


def test_smaller_feature_set_can_win(results):
    # adding more features should not automatically make a group best
    mask = (
        (results["model"] == "nb") &
        (results["cutoff"] == 20) &
        (results["feature_group"] == "all_features")
    )

    results.loc[mask, "f1_mean"] = 0.45
    summary = fc.compare_models(results)

    row = summary[
        (summary["model"] == "nb") &
        (summary["cutoff"] == 20) &
        (summary["metric"] == "f1")
    ].iloc[0]

    assert row["best_overall"] == "engagement_assessment"
    assert row["all_vs_individual"] < 0
    assert row["all_vs_combined"] < 0


def test_feature_improvement_over_time(results):
    summary = fc.compare_cutoffs(results)

    row = summary[
        (summary["model"] == "lr") &
        (summary["feature_group"] == "assessment_only") &
        (summary["metric"] == "f1")
    ].iloc[0]

    assert row["cutoff_20"] == pytest.approx(0.65)
    assert row["cutoff_40"] == pytest.approx(0.67)
    assert row["cutoff_60"] == pytest.approx(0.69)
    assert row["cutoff_80"] == pytest.approx(0.71)
    assert row["cutoff_100"] == pytest.approx(0.73)

    assert row["improvement"] == pytest.approx(0.08)
    assert bool(row["consistent_improvement"])


def test_performance_drop_between_cutoffs(results):
    mask = (
        (results["model"] == "lr") &
        (results["cutoff"] == 60) &
        (results["feature_group"] == "assessment_only")
    )

    results.loc[mask, "f1_mean"] = 0.60
    summary = fc.compare_cutoffs(results)

    row = summary[
        (summary["model"] == "lr") &
        (summary["feature_group"] == "assessment_only") &
        (summary["metric"] == "f1")
    ].iloc[0]

    # overall improvement does not mean every cutoff improved
    assert row["improvement"] == pytest.approx(0.08)
    assert not bool(row["consistent_improvement"])


def test_feature_contribution(results):
    summary = fc.compare_contribution(results)

    early = summary[
        (summary["model"] == "lr") &
        (summary["cutoff"] == 20)
    ].set_index("removed_group")

    # full score minus the score without that feature group
    assert early.loc["assessment", "f1_contribution"] == pytest.approx(0.30)
    assert early.loc["engagement", "f1_contribution"] == pytest.approx(0.10)
    assert early.loc["interaction", "f1_contribution"] == pytest.approx(0.05)


def test_negative_feature_contribution(results):
    mask = (
        (results["model"] == "lr") &
        (results["cutoff"] == 20) &
        (results["feature_group"] == "interaction_assessment")
    )

    results.loc[mask, "f1_mean"] = 0.85
    summary = fc.compare_contribution(results)

    row = summary[
        (summary["model"] == "lr") &
        (summary["cutoff"] == 20) &
        (summary["removed_group"] == "engagement")
    ].iloc[0]

    assert row["f1_contribution"] == pytest.approx(-0.05)


def test_load_valid_results(results, tmp_path, monkeypatch):
    # svm is stored as svm_linear in the original results
    results["model"] = results["model"].replace("svm", "svm_linear")
    results.to_csv(tmp_path / "multiclass_all_ablation_summary.csv", index=False)

    monkeypatch.setattr(fc, "processed", tmp_path)

    loaded = fc.load_results()

    assert len(loaded) == 175
    assert set(loaded["model"]) == set(fc.models)
    assert len(loaded[loaded["model"] == "svm"]) == 35


def test_missing_configuration(results, tmp_path, monkeypatch):
    results = results.iloc[1:]
    results.to_csv(tmp_path / "multiclass_all_ablation_summary.csv", index=False)

    monkeypatch.setattr(fc, "processed", tmp_path)

    with pytest.raises(AssertionError):
        fc.load_results()


def test_duplicate_configuration(results, tmp_path, monkeypatch):
    # keep 175 rows but replace one experiment with a duplicate
    results = pd.concat([results.iloc[1:], results.iloc[[1]]], ignore_index=True)
    results.to_csv(tmp_path / "multiclass_all_ablation_summary.csv", index=False)

    monkeypatch.setattr(fc, "processed", tmp_path)

    with pytest.raises(AssertionError):
        fc.load_results()


@pytest.mark.parametrize("column,value", [
    ("n_trials", 10),
    ("n_splits", 5),
    ("f1_mean", 1.20),
    ("recall_mean", -0.10),
    ("roc_auc_std", -0.01),
    ("precision_mean", float("nan"))
])
def test_invalid_experiment_results(results, tmp_path, monkeypatch, column, value):
    results.loc[0, column] = value
    results.to_csv(tmp_path / "multiclass_all_ablation_summary.csv", index=False)

    monkeypatch.setattr(fc, "processed", tmp_path)

    with pytest.raises(AssertionError):
        fc.load_results()


def test_analysis_output_files(results, tmp_path, monkeypatch):
    results.to_csv(tmp_path / "multiclass_all_ablation_summary.csv", index=False)

    output = tmp_path / "analysis"

    monkeypatch.setattr(fc, "processed", tmp_path)
    monkeypatch.setattr(fc, "output", output)

    fc.main()

    groups = pd.read_csv(output / "feature_group_comparison.csv")
    models = pd.read_csv(output / "feature_group_by_model.csv")
    cutoffs = pd.read_csv(output / "feature_group_cutoffs.csv")
    contribution = pd.read_csv(output / "feature_contribution.csv")

    assert len(groups) == 35
    assert len(models) == 100
    assert len(cutoffs) == 140
    assert len(contribution) == 75

    assert not groups.duplicated(["cutoff", "feature_group"]).any()
    assert not models.duplicated(["model", "cutoff", "metric"]).any()
    assert not cutoffs.duplicated(["model", "feature_group", "metric"]).any()
    assert not contribution.duplicated(["model", "cutoff", "removed_group"]).any()

    row = contribution[
        (contribution["model"] == "lr") &
        (contribution["cutoff"] == 20) &
        (contribution["removed_group"] == "assessment")
    ].iloc[0]

    assert row["f1_contribution"] == pytest.approx(0.30)
