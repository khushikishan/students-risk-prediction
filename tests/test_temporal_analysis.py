import json
import pandas as pd
import pytest

from src.analysis import temporal_analysis as ta


@pytest.fixture
def results():
    rows = []

    for task in ["binary", "multiclass"]:
        for i, model in enumerate(ta.models):
            for j, cutoff in enumerate(ta.cutoffs):
                score = 0.60 if task == "binary" else 0.50
                score += i * 0.01 + j * 0.05

                row = {
                    "task": task,
                    "model": model,
                    "cutoff": cutoff,
                    "feature_group": "all_features",
                    "n_trials": 25,
                    "n_splits": 10,
                    "config_trials": 25 if task == "binary" else float("nan"),
                    "config_splits": 10 if task == "binary" else float("nan")
                }

                row["f1_mean"] = score
                row["precision_mean"] = score + 0.02
                row["recall_mean"] = score - 0.02
                row["roc_auc_mean"] = score + 0.05

                for metric in ta.metrics:
                    row[metric + "_std"] = 0.01

                rows.append(row)

    return pd.DataFrame(rows)


def save_results(results, folder):
    binary = results[results["task"] == "binary"].copy()
    multiclass = results[results["task"] == "multiclass"].copy()

    binary = binary.drop(columns=[
        "task", "feature_group", "n_splits",
        "config_trials", "config_splits"
    ])

    multiclass = multiclass.drop(columns=[
        "config_trials", "config_splits"
    ])

    multiclass["model"] = multiclass["model"].replace("svm", "svm_linear")

    # include another feature group to check filtering
    assessment = multiclass.copy()
    assessment["feature_group"] = "assessment_only"
    assessment["f1_mean"] = 0.30

    multiclass = pd.concat([multiclass, assessment], ignore_index=True)

    (folder / "binary_experiments").mkdir()

    for model in ta.models:
        for cutoff in ta.cutoffs:
            path = (
                folder / "binary_experiments"
                / f"{model}_{cutoff}_config.json"
            )

            path.write_text(json.dumps({
                "model": model,
                "cutoff": cutoff,
                "n_trials": 25,
                "n_splits": 10
            }))

    binary.to_csv(
        folder / "binary_experiments" / "summary.csv",
        index=False
    )

    multiclass.to_csv(
        folder / "multiclass_all_ablation_summary.csv",
        index=False
    )


def test_load_results(results, tmp_path, monkeypatch):
    save_results(results, tmp_path)
    monkeypatch.setattr(ta, "processed", tmp_path)

    loaded = ta.load_results()

    assert len(loaded) == 50
    assert len(loaded[loaded["task"] == "binary"]) == 25
    assert len(loaded[loaded["task"] == "multiclass"]) == 25
    assert set(loaded["feature_group"]) == {"all_features"}
    assert "svm_linear" not in loaded["model"].values

    # check that the correct multiclass scores were loaded
    row = loaded[
        (loaded["task"] == "multiclass") &
        (loaded["model"] == "lr") &
        (loaded["cutoff"] == 20)
    ].iloc[0]

    assert row["f1_mean"] == pytest.approx(0.50)

    ta.validate_results(loaded)


def test_absolute_and_relative_improvement(results):
    comparison = ta.compare_cutoffs(results)

    row = comparison[
        (comparison["task"] == "binary") &
        (comparison["model"] == "lr") &
        (comparison["metric"] == "f1")
    ].iloc[0]

    assert row["cutoff_20"] == pytest.approx(0.60)
    assert row["cutoff_40"] == pytest.approx(0.65)
    assert row["cutoff_60"] == pytest.approx(0.70)
    assert row["cutoff_80"] == pytest.approx(0.75)
    assert row["cutoff_100"] == pytest.approx(0.80)

    assert row["improvement"] == pytest.approx(0.20)
    assert row["relative_improvement_pct"] == pytest.approx(33.333333)
    assert bool(row["consistent_improvement"])


def test_binary_and_multiclass_are_separate(results):
    comparison = ta.compare_cutoffs(results)

    subset = comparison[
        (comparison["model"] == "lr") &
        (comparison["metric"] == "f1")
    ].set_index("task")

    assert subset.loc["binary", "cutoff_20"] == pytest.approx(0.60)
    assert subset.loc["multiclass", "cutoff_20"] == pytest.approx(0.50)

    assert subset.loc["binary", "relative_improvement_pct"] == pytest.approx(33.333333)
    assert subset.loc["multiclass", "relative_improvement_pct"] == pytest.approx(40.0)


@pytest.mark.parametrize("score", [0.60, 0.65])
def test_inconsistent_improvement(results, score):
    # performance either drops or stays the same at 60%
    mask = (
        (results["task"] == "binary") &
        (results["model"] == "lr") &
        (results["cutoff"] == 60)
    )

    results.loc[mask, "f1_mean"] = score

    comparison = ta.compare_cutoffs(results)

    row = comparison[
        (comparison["task"] == "binary") &
        (comparison["model"] == "lr") &
        (comparison["metric"] == "f1")
    ].iloc[0]

    assert row["improvement"] == pytest.approx(0.20)
    assert not bool(row["consistent_improvement"])


def test_zero_initial_score(results):
    mask = (
        (results["task"] == "binary") &
        (results["model"] == "lr") &
        (results["cutoff"] == 20)
    )

    results.loc[mask, "f1_mean"] = 0

    comparison = ta.compare_cutoffs(results)

    row = comparison[
        (comparison["task"] == "binary") &
        (comparison["model"] == "lr") &
        (comparison["metric"] == "f1")
    ].iloc[0]

    # absolute improvement is valid but relative improvement is undefined
    assert row["improvement"] == pytest.approx(0.80)
    assert pd.isna(row["relative_improvement_pct"])


def test_interval_changes(results):
    mask = (
        (results["task"] == "binary") &
        (results["model"] == "lr") &
        (results["cutoff"] == 40)
    )

    # different changes for each metric
    results.loc[mask, "precision_mean"] = 0.70
    results.loc[mask, "recall_mean"] = 0.55
    results.loc[mask, "f1_mean"] = 0.65
    results.loc[mask, "roc_auc_mean"] = 0.75

    intervals = ta.compare_intervals(results)

    row = intervals[
        (intervals["task"] == "binary") &
        (intervals["model"] == "lr") &
        (intervals["start_cutoff"] == 20) &
        (intervals["end_cutoff"] == 40)
    ].iloc[0]

    assert row["precision_change"] == pytest.approx(0.08)
    assert row["recall_change"] == pytest.approx(-0.03)
    assert row["f1_change"] == pytest.approx(0.05)
    assert row["roc_auc_change"] == pytest.approx(0.10)


def test_interval_changes_match_total_improvement(results):
    comparison = ta.compare_cutoffs(results)
    intervals = ta.compare_intervals(results)

    # consecutive changes should add up to the overall change
    for _, row in comparison.iterrows():
        subset = intervals[
            (intervals["task"] == row["task"]) &
            (intervals["model"] == row["model"])
        ]

        total = subset[row["metric"] + "_change"].sum()

        assert total == pytest.approx(row["improvement"])


def test_shuffled_input(results):
    shuffled = results.sample(frac=1, random_state=42)

    expected = ta.compare_cutoffs(results)
    actual = ta.compare_cutoffs(shuffled)

    pd.testing.assert_frame_equal(actual, expected)

    expected = ta.compare_intervals(results)
    actual = ta.compare_intervals(shuffled)

    pd.testing.assert_frame_equal(actual, expected)


def test_missing_temporal_configuration(results):
    results = results.iloc[1:]

    with pytest.raises(ValueError, match="Missing or unexpected configurations"):
        ta.validate_results(results)


def test_duplicate_temporal_configuration(results):
    results = pd.concat([results, results.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate configurations"):
        ta.validate_results(results)


@pytest.mark.parametrize("column,value,message", [
    ("n_trials", 10, "Incomplete trials"),
    ("f1_mean", 1.20, "Invalid f1 values"),
    ("recall_mean", -0.10, "Invalid recall values"),
    ("precision_mean", float("nan"), "Invalid precision values"),
    ("roc_auc_std", -0.01, "Invalid roc_auc standard deviation")
])
def test_invalid_temporal_results(results, column, value, message):
    results.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        ta.validate_results(results)


def test_temporal_output_files(results, tmp_path, monkeypatch):
    save_results(results, tmp_path)

    output = tmp_path / "analysis"

    monkeypatch.setattr(ta, "processed", tmp_path)
    monkeypatch.setattr(ta, "output", output)

    ta.main()

    comparison = pd.read_csv(output / "temporal_comparison.csv")
    intervals = pd.read_csv(output / "temporal_intervals.csv")

    assert len(comparison) == 40
    assert len(intervals) == 40

    assert not comparison.duplicated(["task", "model", "metric"]).any()

    assert not intervals.duplicated(
        ["task", "model", "start_cutoff", "end_cutoff"]
    ).any()

    assert not comparison.isna().any().any()
    assert not intervals.isna().any().any()

    row = comparison[
        (comparison["task"] == "multiclass") &
        (comparison["model"] == "lr") &
        (comparison["metric"] == "f1")
    ].iloc[0]

    assert row["improvement"] == pytest.approx(0.20)
    assert row["relative_improvement_pct"] == pytest.approx(40.0)

    row = intervals[
        (intervals["task"] == "binary") &
        (intervals["model"] == "lr") &
        (intervals["start_cutoff"] == 80) &
        (intervals["end_cutoff"] == 100)
    ].iloc[0]

    assert row["f1_change"] == pytest.approx(0.05)


@pytest.mark.parametrize("folds", [5, 0, None])
def test_binary_rejects_wrong_fold_count(results, tmp_path, monkeypatch, folds):
    save_results(results, tmp_path)

    path = (
        tmp_path / "binary_experiments"
        / "rf_20_config.json"
    )

    config = json.loads(path.read_text())

    if folds is None:
        config.pop("n_splits")
    else:
        config["n_splits"] = folds

    path.write_text(json.dumps(config))

    monkeypatch.setattr(ta, "processed", tmp_path)

    with pytest.raises(ValueError, match="Incorrect fold count in binary config files"):
        ta.validate_results(ta.load_results())


def test_missing_binary_config(results, tmp_path, monkeypatch):
    save_results(results, tmp_path)

    path = (
        tmp_path / "binary_experiments"
        / "rf_20_config.json"
    )

    path.unlink()

    monkeypatch.setattr(ta, "processed", tmp_path)

    with pytest.raises(ValueError, match="Missing or invalid binary config"):
        ta.load_results()


@pytest.mark.parametrize("folds", [5, 0, None])
def test_multiclass_rejects_wrong_fold_count(results, tmp_path, monkeypatch, folds):
    save_results(results, tmp_path)

    path = tmp_path / "multiclass_all_ablation_summary.csv"
    multiclass = pd.read_csv(path)

    if folds is None:
        multiclass = multiclass.drop(columns=["n_splits"])
    else:
        mask = (
            (multiclass["model"] == "rf") &
            (multiclass["cutoff"] == 20) &
            (multiclass["feature_group"] == "all_features")
        )

        multiclass.loc[mask, "n_splits"] = folds

    multiclass.to_csv(path, index=False)

    monkeypatch.setattr(ta, "processed", tmp_path)

    with pytest.raises(ValueError, match="Incorrect fold count for multiclass"):
        ta.validate_results(ta.load_results())


def test_binary_rejects_wrong_config_trials(results, tmp_path, monkeypatch):
    save_results(results, tmp_path)

    path = (
        tmp_path / "binary_experiments"
        / "rf_20_config.json"
    )

    config = json.loads(path.read_text())
    config["n_trials"] = 5
    path.write_text(json.dumps(config))

    monkeypatch.setattr(ta, "processed", tmp_path)

    with pytest.raises(ValueError, match="Incomplete trials in binary config files"):
        ta.validate_results(ta.load_results())
