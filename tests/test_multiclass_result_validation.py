import pandas as pd
import pytest

from src.analysis.analyze_multiclass_results import (
    KEYS,
    METRICS,
    audit_archive,
    validate_fold_metrics,
)


def _progress(n_trials=2, n_splits=2):
    return pd.DataFrame([{
        "task": "multiclass",
        "cutoff": 20,
        "feature_group": "all_features",
        "model": "lr",
        "n_trials": n_trials,
        "n_splits": n_splits,
        "folds_expected": n_trials * n_splits,
        "complete": True,
    }])


def _folds(pairs):
    return pd.DataFrame([
        {
            "task": "multiclass",
            "cutoff": 20,
            "feature_group": "all_features",
            "model": "lr",
            "trial": trial,
            "fold": fold,
            **{metric: 0.5 for metric in METRICS},
        }
        for trial, fold in pairs
    ])


def _summary(configurations=(("multiclass", 20, "all_features", "lr"),)):
    rows = []
    for config in configurations:
        row = dict(zip(KEYS, config))
        for metric in METRICS:
            row[f"{metric}_mean"] = 0.5
            row[f"{metric}_std"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def test_archive_audit_accepts_complete_trial_fold_grid():
    audit, missing = audit_archive(_progress(), _folds([(1, 1), (1, 2), (2, 1), (2, 2)]))

    assert audit.loc[0, "archive_complete"]
    assert missing.empty


def test_archive_audit_detects_duplicate_and_missing_pair_even_when_total_matches():
    audit, missing = audit_archive(_progress(), _folds([(1, 1), (1, 1), (2, 1), (2, 2)]))

    assert not audit.loc[0, "archive_complete"]
    assert audit.loc[0, "duplicate_trial_folds"] == 1
    assert audit.loc[0, "missing_trial_folds"] == 1
    assert len(missing) == 1


def test_archive_audit_detects_missing_trial_fold_pair():
    audit, missing = audit_archive(_progress(), _folds([(1, 1), (1, 2), (2, 1)]))

    assert not audit.loc[0, "archive_complete"]
    assert audit.loc[0, "missing_trial_folds"] == 1
    assert len(missing) == 1


def test_fold_metric_validation_accepts_matching_configurations():
    summary = _summary()
    merged, _ = validate_fold_metrics(summary, _folds([(1, 1), (1, 2), (2, 1), (2, 2)]))

    assert len(merged) == len(summary)


def test_fold_metric_validation_rejects_missing_summary_configuration():
    summary = _summary((
        ("multiclass", 20, "all_features", "lr"),
        ("multiclass", 40, "all_features", "lr"),
    ))

    with pytest.raises(ValueError, match="missing from folds"):
        validate_fold_metrics(summary, _folds([(1, 1), (1, 2), (2, 1), (2, 2)]))
