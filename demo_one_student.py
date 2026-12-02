from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer

from src.models.rf_xgboost_train import (
    prepare_cutoff_xy,
    get_feature_groups,
    build_ablation_subsets,
    build_model,
    make_smote_for_fold
)


data_path = Path("data/processed/combined_features.csv")

df = pd.read_csv(data_path)

# use the same features as the original experiments
features = build_ablation_subsets(
    get_feature_groups(df)
)["all_features"]

# student information available at 20% of the course
X, y = prepare_cutoff_xy(
    df,
    cutoff=20,
    feature_cols=features,
    task="binary"
)

X = X.to_numpy(dtype=float)
y = y.to_numpy(dtype=int)

# split the students into training and testing folds
cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(cv.split(X, y))

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

# fill missing values using training data only
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# apply SMOTE only to the training data
smote = make_smote_for_fold(
    y_train,
    random_state=4200
)

if smote is not None:
    X_train, y_train = smote.fit_resample(
        X_train,
        y_train
    )

# train one random forest model
model = build_model(
    model_name="rf",
    is_multiclass=False,
    n_classes=2,
    seed=4200,
    n_estimators=200,
    n_jobs=4
)

model.fit(X_train, y_train)

# predict the result of one held-out student
student = X_test[0].reshape(1, -1)

prediction = int(model.predict(student)[0])
actual = int(y_test[0])

probabilities = model.predict_proba(student)[0]
risk_probability = probabilities[
    list(model.classes_).index(1)
]

labels = {
    0: "Not at risk (Pass / Distinction)",
    1: "At risk (Fail / Withdrawn)"
}

print("\nSTUDENT PREDICTION")
print("----------------------------")
print("Course completion: 20%")
print("Model: Random Forest")
print(f"Predicted result: {labels[prediction]}")
print(f"Estimated risk probability: {risk_probability:.2%}")
print(f"Actual final result: {labels[actual]}")
print(f"Prediction correct: {prediction == actual}")