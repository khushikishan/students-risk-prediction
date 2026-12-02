import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from src.models.rf_xgboost_train import (
    prepare_cutoff_xy,
    get_feature_groups,
    build_ablation_subsets,
    build_model,
    make_smote_for_fold,
    evaluate_fold_metrics,
)

from src.models.fast_ablation_pipeline import build_svm_for_fold


root = Path(__file__).resolve().parent
dataset = root / "data/processed/combined_features.csv"
original = root / "data/processed/binary_experiments"
output = root / "data/processed/binary_importance"
checkpoints = Path.home() / "Desktop/binary_permutation_recovery"

models = ["rf", "xgb", "lr", "nb", "svm"]
cutoffs = [20, 40, 60, 80, 100]

n_trials = 25
n_splits = 10
n_estimators = 200
n_repeats = 3
base_seed = 42

expected_hash = (
    "59d3fff372152515eb07c3078410cc7e92"
    "d522c5dc4553c8d62ea0b211038e77"
)


def check_configs(selected_models):
    data_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()

    if data_hash != expected_hash:
        raise ValueError("Dataset fingerprint mismatch")

    for model in selected_models:
        for cutoff in cutoffs:
            path = original / f"{model}_{cutoff}_config.json"
            config = json.loads(path.read_text())

            expected = {
                "model": model,
                "cutoff": cutoff,
                "n_trials": n_trials,
                "n_splits": n_splits,
                "n_estimators": n_estimators,
                "data_hash": data_hash
            }

            if model == "svm":
                expected["svm_kernel"] = "linear"
                expected["svm_calib_folds"] = 2

            for key, value in expected.items():
                if config.get(key) != value:
                    raise ValueError(
                        f"Config mismatch: {model}, {cutoff}, {key}"
                    )


def run_fold(X, y, features, model, cutoff,
             trial, fold, train_idx, val_idx):

    path = (
        checkpoints / model / f"c{cutoff}"
        / f"t{trial:02d}_f{fold:02d}.json"
    )

    # resume completed folds
    if path.exists():
        record = json.loads(path.read_text())

        if (
            record.get("complete")
            and record.get("dataset_sha256") == expected_hash
            and record.get("n_repeats") == n_repeats
            and set(record.get("permutation", {})) == set(features)
        ):
            return record

    seed = (base_seed + trial) * 100 + fold

    X_train = X[train_idx]
    X_val = X[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    # preprocessing fitted on training data only
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)

    if X_train.shape[1] != len(features):
        raise ValueError("Feature count changed during imputation")

    if model in ["lr", "svm"]:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

    smote = make_smote_for_fold(
        y_train,
        random_state=seed
    )

    if smote is not None:
        X_fit, y_fit = smote.fit_resample(X_train, y_train)
    else:
        X_fit, y_fit = X_train, y_train

    uncalibrated = False

    if model == "svm":
        clf, uncalibrated = build_svm_for_fold(
            y_tr=y_train,
            seed=seed,
            svm_kernel="linear",
            max_calib_folds=2
        )
    else:
        clf = build_model(
            model_name=model,
            is_multiclass=False,
            n_classes=2,
            seed=seed,
            n_estimators=n_estimators,
            n_jobs=1
        )

    clf.fit(X_fit, y_fit)

    predictions = clf.predict(X_val)

    if uncalibrated:
        probabilities = clf.decision_function(X_val)
    else:
        probabilities = clf.predict_proba(X_val)

    metrics = evaluate_fold_metrics(
        y_true=y_val,
        y_pred=predictions,
        y_prob=probabilities,
        is_multiclass=False,
        classes=np.array([0, 1]),
        scores_are_margins=uncalibrated
    )

    # permutation importance on the held-out fold
    importance = permutation_importance(
        clf,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1
    )

    permutation = {}

    for i, feature in enumerate(features):
        permutation[feature] = {
            "importance_mean": float(
                importance.importances_mean[i]
            ),
            "importance_std": float(
                importance.importances_std[i]
            ),
            "roc_auc_drops": (
                importance.importances[i].tolist()
            )
        }

    native = {}

    if hasattr(clf, "feature_importances_"):
        native = {
            feature: float(value)
            for feature, value in zip(
                features, clf.feature_importances_
            )
        }

    record = {
        "complete": True,
        "task": "binary",
        "model": model,
        "cutoff": cutoff,
        "feature_group": "all_features",
        "trial": trial,
        "fold": fold,
        "seed": seed,
        "n_trials": n_trials,
        "n_splits": n_splits,
        "n_estimators": n_estimators,
        "n_repeats": n_repeats,
        "dataset_sha256": expected_hash,
        **metrics,
        "permutation": permutation,
        "native_importances": native
    }

    # save checkpoint after each completed fold
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, allow_nan=False))
    temp.replace(path)

    return record


def export_results():
    fold_rows = []
    importance_rows = []
    native_rows = []

    for path in sorted(checkpoints.rglob("t*_f*.json")):
        record = json.loads(path.read_text())

        if not record.get("complete"):
            continue

        if record.get("dataset_sha256") != expected_hash:
            raise ValueError("Checkpoint dataset mismatch")

        if record.get("n_repeats") != n_repeats:
            raise ValueError("Checkpoint repeat count mismatch")

        identity = {
            "model": record["model"],
            "cutoff": record["cutoff"],
            "feature_group": record["feature_group"],
            "trial": record["trial"],
            "fold": record["fold"]
        }

        fold_rows.append({
            **identity,
            **{
                metric: record[metric]
                for metric in [
                    "precision", "recall", "f1", "roc_auc"
                ]
            }
        })

        for feature, values in record["permutation"].items():
            baseline = record["roc_auc"]
            drop = values["importance_mean"]

            importance_rows.append({
                **identity,
                "feature": feature,
                "baseline_roc_auc": baseline,
                "permuted_roc_auc_mean": baseline - drop,
                "importance_mean": drop,
                "importance_std": values["importance_std"],
                "n_repeats": record["n_repeats"]
            })

        for feature, value in record["native_importances"].items():
            native_rows.append({
                **identity,
                "feature": feature,
                "importance": value
            })

    output.mkdir(parents=True, exist_ok=True)

    folds = pd.DataFrame(fold_rows)
    importance = pd.DataFrame(importance_rows)
    native = pd.DataFrame(native_rows)

    if folds.empty:
        return

    folds.to_csv(
        output / "fold_metrics.csv",
        index=False
    )

    importance.to_csv(
        output / "permutation_importances.csv",
        index=False
    )

    keys = ["model", "cutoff", "feature_group", "feature"]

    summary = (
        importance.groupby(keys)["importance_mean"]
        .agg(
            importance_mean="mean",
            importance_std="std",
            n_folds="count"
        )
        .reset_index()
    )

    summary["complete"] = (
        summary["n_folds"] == n_trials * n_splits
    )

    summary.to_csv(
        output / "permutation_importances_summary.csv",
        index=False
    )

    if not native.empty:
        native.to_csv(
            output / "native_importances.csv",
            index=False
        )

        native_summary = (
            native.groupby(keys)["importance"]
            .agg(
                importance_mean="mean",
                importance_std="std",
                n_folds="count"
            )
            .reset_index()
        )

        native_summary["complete"] = (
            native_summary["n_folds"] == n_trials * n_splits
        )

        native_summary.to_csv(
            output / "native_importances_summary.csv",
            index=False
        )

    print(
        f"Exported {len(folds)} folds and "
        f"{len(importance)} permutation importance records",
        flush=True
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=models,
        default=models
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8
    )

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    parser.add_argument(
        "--export-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.export_only:
        export_results()
        return

    check_configs(args.models)

    df = pd.read_csv(dataset)

    features = build_ablation_subsets(
        get_feature_groups(df)
    )["all_features"]

    print("Features:", len(features), flush=True)
    print("Permutation repeats:", n_repeats, flush=True)

    selected_cutoffs = [20] if args.pilot else cutoffs
    selected_trials = range(1) if args.pilot else range(n_trials)

    start = time.perf_counter()

    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:

            for model in args.models:
                for cutoff in selected_cutoffs:

                    X_frame, y_raw = prepare_cutoff_xy(
                        df,
                        cutoff=cutoff,
                        feature_cols=features,
                        task="binary"
                    )

                    X = X_frame.to_numpy(dtype=float)
                    y = LabelEncoder().fit_transform(
                        y_raw.to_numpy()
                    )

                    futures = []

                    for trial in selected_trials:
                        splitter = StratifiedKFold(
                            n_splits=n_splits,
                            shuffle=True,
                            random_state=base_seed + trial
                        )

                        for fold, (train, val) in enumerate(
                            splitter.split(X, y)
                        ):
                            if args.pilot and fold > 0:
                                break

                            futures.append(
                                executor.submit(
                                    run_fold,
                                    X, y, features,
                                    model, cutoff,
                                    trial, fold,
                                    train, val
                                )
                            )

                    total = len(futures)

                    for i, future in enumerate(
                        as_completed(futures), start=1
                    ):
                        record = future.result()
                        elapsed = time.perf_counter() - start

                        print(
                            f"[{i}/{total}] "
                            f"{model.upper()} | {cutoff}% | "
                            f"trial={record['trial']} | "
                            f"fold={record['fold']} | "
                            f"AUC={record['roc_auc']:.4f} | "
                            f"elapsed={elapsed:.1f}s",
                            flush=True
                        )

                    export_results()

    print("Recovery complete", flush=True)


if __name__ == "__main__":
    main()