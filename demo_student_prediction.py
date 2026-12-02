
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.models.rf_xgboost_train import (
    prepare_cutoff_xy,
    get_feature_groups,
    build_ablation_subsets,
    build_model,
    make_smote_for_fold,
)


# --------------------------------------------------
# DEMO SETTINGS
# --------------------------------------------------

SEED = 42

CUTOFFS = [20, 40, 60, 80, 100]
MODELS = ["rf", "xgb", "lr", "nb"]

MODEL_NAMES = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lr": "Logistic Regression",
    "nb": "Naive Bayes",
}

LABELS = {
    0: "NOT AT RISK (Pass / Distinction)",
    1: "AT RISK (Fail / Withdrawn)",
}

DATA_PATH = Path("data/processed/combined_features.csv")


def main():
    rng = np.random.default_rng(SEED)

    # Randomly choose a cutoff and machine learning model.
    cutoff = int(rng.choice(CUTOFFS))
    model_name = str(rng.choice(MODELS))

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run this script from the repository root."
        )

    # Load the actual student dataset.
    df = pd.read_csv(DATA_PATH)

    # Use the same feature selection as the experiments.
    features = build_ablation_subsets(
        get_feature_groups(df)
    )["all_features"]

    # Keep only records from the selected course cutoff.
    X, y = prepare_cutoff_xy(
        df,
        cutoff=cutoff,
        feature_cols=features,
        task="binary",
    )

    # Retain student information for the demo.
    student_rows = df.loc[X.index]

    X_values = X.to_numpy(dtype=float)
    y_values = y.to_numpy(dtype=int)

    # Split data using stratified 10-fold cross-validation.
    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=SEED,
    )

    # Use one fold for this live demonstration.
    train_idx, test_idx = next(cv.split(X_values, y_values))

    X_train = X_values[train_idx]
    X_test = X_values[test_idx]

    y_train = y_values[train_idx]
    y_test = y_values[test_idx]

    # Randomly select one student from the held-out fold.
    student_position = int(rng.integers(len(test_idx)))

    student_row = student_rows.iloc[
        test_idx[student_position]
    ]

    original_features = X.iloc[
        test_idx[student_position]
    ]

    # Fill missing values using training data only.
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # Scale features for Logistic Regression.
    if model_name == "lr":
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    # Apply SMOTE only to the training fold.
    smote = make_smote_for_fold(
        y_train,
        random_state=SEED,
    )

    if smote is not None:
        X_train, y_train = smote.fit_resample(
            X_train,
            y_train,
        )

    # Build and train the chosen model.
    model = build_model(
        model_name=model_name,
        is_multiclass=False,
        n_classes=2,
        seed=SEED,
        n_estimators=200,
        n_jobs=4,
    )

    print("\nTraining model...")
    model.fit(X_train, y_train)

    # Make a prediction for the held-out student.
    student_input = X_test[
        student_position
    ].reshape(1, -1)

    prediction = int(
        model.predict(student_input)[0]
    )

    actual = int(
        y_test[student_position]
    )

    probabilities = model.predict_proba(
        student_input
    )[0]

    risk_index = list(
        model.classes_
    ).index(1)

    risk_probability = float(
        probabilities[risk_index]
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("             STUDENT RISK PREDICTION")
    print("=" * 50)

    print("\nSTUDENT INFORMATION")
    print("-" * 50)

    print(f"Student ID: {student_row['id_student']}")
    print(f"Course: {student_row['code_module']}")
    print(
        f"Presentation: "
        f"{student_row['code_presentation']}"
    )
    print(f"Course completion: {cutoff}%")
    print(f"Model: {MODEL_NAMES[model_name]}")

    print("\nSTUDENT FEATURES")
    print("-" * 50)

    display_features = [
        "assessment_count",
        "mean_score",
        "latest_score",
        "score_change",
        "total_vle_clicks",
        "active_vle_days",
        "interaction_clicks",
    ]

    for feature in display_features:
        if feature in original_features.index:
            value = original_features[feature]

            if pd.notna(value):
                value_text = f"{value:.2f}"
            else:
                value_text = "Not available yet"

            print(f"{feature}: {value_text}")

    print("\nPREDICTION RESULTS")
    print("-" * 50)

    print(f"Predicted outcome: {LABELS[prediction]}")
    print(
        f"Estimated risk probability: "
        f"{risk_probability:.2%}"
    )
    print(f"Actual outcome: {LABELS[actual]}")

    if prediction == actual:
        print("Prediction correct: YES")
    else:
        print("Prediction correct: NO")

    print("=" * 50)


if __name__ == "__main__":
    main()
