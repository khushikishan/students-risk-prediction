import json
import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[2]
processed = root / "data" / "processed"
output = processed / "analysis"

cutoffs = [20, 40, 60, 80, 100]
models = ["lr", "svm", "nb", "rf", "xgb"]
metrics = ["precision", "recall", "f1", "roc_auc"]


# loading experiment results
def load_results():

    binary = pd.read_csv(processed / "binary_experiments" / "summary.csv")
    multiclass = pd.read_csv(processed / "multiclass_all_ablation_summary.csv")

    binary["task"] = "binary"
    binary["feature_group"] = "all_features"

    multiclass["model"] = multiclass["model"].replace("svm_linear", "svm")

    # using all features for temporal comparison
    multiclass = multiclass[multiclass["feature_group"] == "all_features"].copy()

    # loading binary experiment configurations
    config_rows = []

    for model in models:
        for cutoff in cutoffs:

            path = (
                processed / "binary_experiments"
                / f"{model}_{cutoff}_config.json"
            )

            try:
                with open(path) as file:
                    config = json.load(file)
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"Missing or invalid binary config: {path}"
                ) from error

            if not isinstance(config, dict):
                raise ValueError(f"Invalid binary config: {path}")

            if config.get("model") != model or config.get("cutoff") != cutoff:
                raise ValueError(
                    f"Binary config does not match model/cutoff: {path}"
                )

            config_rows.append({
                "model": model,
                "cutoff": cutoff,
                "config_trials": config.get("n_trials"),
                "config_splits": config.get("n_splits")
            })

    configs = pd.DataFrame(config_rows)

    binary = binary.merge(
        configs,
        on=["model", "cutoff"],
        how="left",
        validate="one_to_one"
    )

    results = pd.concat([binary, multiclass], ignore_index=True)

    return results


# checking experiment completeness
def validate_results(results):

    expected = {(model, cutoff) for model in models for cutoff in cutoffs}

    for task in ["binary", "multiclass"]:

        data = results[results["task"] == task]

        actual = set(zip(data["model"], data["cutoff"]))

        if actual != expected:
            raise ValueError(f"Missing or unexpected configurations for {task}")

        if data.duplicated(subset=["model", "cutoff"]).any():
            raise ValueError(f"Duplicate configurations for {task}")

        if not data["n_trials"].eq(25).all():
            raise ValueError(f"Incomplete trials for {task}")

        # checking trial and fold counts
        if task == "binary":

            if "config_trials" not in data or not data["config_trials"].eq(25).all():
                raise ValueError("Incomplete trials in binary config files")

            if "config_splits" not in data or not data["config_splits"].eq(10).all():
                raise ValueError("Incorrect fold count in binary config files")

        else:

            if "n_splits" not in data or not data["n_splits"].eq(10).all():
                raise ValueError("Incorrect fold count for multiclass")

        for metric in metrics:

            values = data[f"{metric}_mean"]
            std = data[f"{metric}_std"]

            if not values.between(0, 1).all():
                raise ValueError(f"Invalid {metric} values for {task}")

            if not std.between(0, 1).all():
                raise ValueError(f"Invalid {metric} standard deviation for {task}")

        print(f"{task}: {len(data)} configurations validated")


# comparing performance across course cutoffs
def compare_cutoffs(results):

    rows = []

    for task in ["binary", "multiclass"]:

        for model in models:

            data = results[
                (results["task"] == task) &
                (results["model"] == model)
            ].sort_values("cutoff")

            for metric in metrics:

                values = data.set_index("cutoff")[f"{metric}_mean"]

                row = {
                    "task": task,
                    "model": model,
                    "metric": metric
                }

                # performance at each cutoff
                for cutoff in cutoffs:
                    row[f"cutoff_{cutoff}"] = values.loc[cutoff]

                # overall improvement
                row["improvement"] = values.loc[100] - values.loc[20]

                # relative improvement
                if values.loc[20] != 0:
                    row["relative_improvement_pct"] = (
                        row["improvement"] / values.loc[20]
                    ) * 100
                else:
                    row["relative_improvement_pct"] = float("nan")

                # checking if performance improves at every cutoff
                row["consistent_improvement"] = (
                    values.diff().dropna() > 0
                ).all()

                rows.append(row)

    return pd.DataFrame(rows)


# comparing improvement between consecutive cutoffs
def compare_intervals(results):

    rows = []

    for task in ["binary", "multiclass"]:

        for model in models:

            data = results[
                (results["task"] == task) &
                (results["model"] == model)
            ].set_index("cutoff")

            for start, end in zip(cutoffs[:-1], cutoffs[1:]):

                row = {
                    "task": task,
                    "model": model,
                    "start_cutoff": start,
                    "end_cutoff": end
                }

                for metric in metrics:

                    column = f"{metric}_mean"

                    row[f"{metric}_change"] = (
                        data.loc[end, column] - data.loc[start, column]
                    )

                rows.append(row)

    return pd.DataFrame(rows)


# displaying temporal prediction results
def print_results(comparison):

    for task in ["binary", "multiclass"]:

        print(f"\n{task.upper()} TEMPORAL ANALYSIS")

        data = comparison[comparison["task"] == task]

        for metric in metrics:

            print(f"\n{metric.upper()}")

            table = data[data["metric"] == metric]

            columns = [
                "model",
                "cutoff_20",
                "cutoff_40",
                "cutoff_60",
                "cutoff_80",
                "cutoff_100",
                "improvement"
            ]

            print(table[columns].round(4).to_string(index=False))


def main():

    output.mkdir(parents=True, exist_ok=True)

    results = load_results()
    validate_results(results)

    comparison = compare_cutoffs(results)
    intervals = compare_intervals(results)

    # saving temporal analysis results
    comparison.to_csv(output / "temporal_comparison.csv", index=False)
    intervals.to_csv(output / "temporal_intervals.csv", index=False)

    print_results(comparison)

    print("\nSaved temporal_comparison.csv")
    print("Saved temporal_intervals.csv")


if __name__ == "__main__":
    main()
