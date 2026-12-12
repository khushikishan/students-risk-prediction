"""Browser based student risk case workbench for the OULAD models."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "combined_features.csv"
MODEL_INFO = {
    "Random Forest": ("rf", "Finds nonlinear patterns and offers feature importance.", "Can be harder to interpret; probabilities may need calibration."),
    "XGBoost": ("xgb", "Often captures complex feature interactions with strong predictive performance.", "More complex and less transparent; can be slower to fit."),
    "Logistic Regression": ("lr", "Fast, relatively interpretable baseline; coefficients are useful for directional review.", "Assumes a mostly linear relationship in the feature space."),
    "Support Vector Machine": ("svm", "Can separate complex patterns; useful as a comparison to tree models.", "Slower to train and less directly interpretable."),
    "Naive Bayes": ("nb", "Very fast baseline that works well as a simple comparison.", "Its feature-independence assumption can be unrealistic."),
}
IDENTIFIERS = {"code_module", "code_presentation", "id_student", "at_risk", "multiclass_target", "has_history", "cutoff"}
INPUTS = {
    "mean_score": ("Mean assessment score", 0.0, 100.0, 1.0),
    "latest_score": ("Latest assessment score", 0.0, 100.0, 1.0),
    "score_change": ("Change from first to latest score", -100.0, 100.0, 1.0),
    "assessment_count": ("Assessments completed", 0.0, 30.0, 1.0),
    "late_submissions": ("Late submissions", 0.0, 30.0, 1.0),
    "total_vle_clicks": ("Total VLE clicks", 0.0, 100000.0, 10.0),
    "active_vle_days": ("Active VLE days", 0.0, 300.0, 1.0),
    "interaction_click_share": ("Interaction click share", 0.0, 1.0, 0.01),
}


def make_app_model(model_key: str):
    """Build only the selected model so the UI does not import the full pipeline."""
    if model_key == "rf":
        return RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=1)
    if model_key == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=6,
            objective="binary:logistic", eval_metric="logloss",
            random_state=42, n_jobs=1,
        )
    if model_key == "lr":
        return LogisticRegression(max_iter=1000, random_state=42)
    if model_key == "svm":
        return CalibratedClassifierCV(
            estimator=SVC(kernel="rbf", random_state=42), cv=3, ensemble=False
        )
    if model_key == "nb":
        return GaussianNB()
    raise ValueError(f"Unknown model: {model_key}")


@st.cache_data
def load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA)
    frame = frame.loc[frame["has_history"].astype(str).str.lower().isin(["true", "1"])]
    return frame


@lru_cache(maxsize=12)
def fit_model(cutoff: int, model_name: str):
    frame = load_data()
    frame = frame.loc[frame["cutoff"].eq(cutoff)].copy()
    features = [c for c in frame.select_dtypes(include=np.number).columns if c not in IDENTIFIERS]
    X = frame[features].replace([np.inf, -np.inf], np.nan)
    y = frame["at_risk"].astype(int)
    # Bound fitting time and memory while retaining a reproducible, stratified sample.
    if len(frame) > 18000:
        frame = frame.groupby("at_risk", group_keys=False).sample(
            frac=18000 / len(frame), random_state=42
        )
        X, y = frame[features].replace([np.inf, -np.inf], np.nan), frame["at_risk"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    imputer = SimpleImputer(strategy="median")
    train = imputer.fit_transform(X_train)
    test = imputer.transform(X_test)
    model_key = MODEL_INFO[model_name][0]
    scaler = None
    if model_key in {"lr", "svm"}:
        scaler = StandardScaler()
        train, test = scaler.fit_transform(train), scaler.transform(test)
    model = make_app_model(model_key)
    model.fit(train, y_train)
    if model_key == "svm" and not hasattr(model, "predict_proba"):
        test_scores = model.decision_function(test)
        probabilities = 1 / (1 + np.exp(-test_scores))
    else:
        probabilities = model.predict_proba(test)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }
    return features, imputer, scaler, model, metrics, len(X_train)


def explain_case(row: pd.Series, cutoff: int) -> list[tuple[str, str]]:
    cues = []
    if pd.notna(row.get("mean_score")):
        cues.append(("Assessment", f"{row['mean_score']:.1f}%"))
    if pd.notna(row.get("score_change")):
        change = float(row["score_change"])
        trend = "Down" if change < -0.5 else "Up" if change > 0.5 else "Stable"
        cues.append(("Trend", trend))
    if pd.notna(row.get("late_submissions")):
        cues.append(("Late work", f"{int(row['late_submissions'])}"))
    if pd.notna(row.get("active_vle_days")):
        cues.append(("Activity", f"{int(row['active_vle_days'])} days"))
    if not cues:
        cues.append(("Case profile", "Historical comparison"))
    return cues


def validate_case_upload(uploaded: pd.DataFrame, model_features: list[str]) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate uploaded cases and return only columns the model can use."""
    errors = []
    if uploaded.empty:
        return None, ["The CSV has no student cases."]
    if "id_student" not in uploaded.columns:
        errors.append("Required column 'id_student' is missing.")
    feature_columns = [column for column in uploaded.columns if column in model_features]
    if not feature_columns:
        errors.append("Add at least one recognized numeric model feature, such as 'mean_score'.")
    unexpected = [column for column in uploaded.columns if column != "id_student" and column not in model_features]
    if unexpected:
        errors.append("Unrecognized columns: " + ", ".join(unexpected) + ".")

    cleaned = uploaded.copy()
    if "id_student" in cleaned:
        cleaned["id_student"] = cleaned["id_student"].fillna("").astype(str).str.strip()
        if cleaned["id_student"].eq("").any():
            errors.append("Every case needs a non-empty 'id_student' value.")
        if cleaned["id_student"].duplicated().any():
            errors.append("Each 'id_student' value must be unique in the file.")

    for column in feature_columns:
        raw = cleaned[column]
        values = pd.to_numeric(raw, errors="coerce")
        bad_text = raw.notna() & values.isna()
        if bad_text.any():
            errors.append(f"'{column}' must contain numbers (invalid value in row {int(np.flatnonzero(bad_text)[0]) + 2}).")
        non_finite = values.notna() & ~np.isfinite(values)
        if non_finite.any():
            errors.append(f"'{column}' must contain finite numeric values.")
        if column in INPUTS:
            _, low, high, _ = INPUTS[column]
            out_of_range = values.notna() & ((values < low) | (values > high))
            if out_of_range.any():
                errors.append(f"'{column}' must be between {low:g} and {high:g}.")
        cleaned[column] = values

    if feature_columns and cleaned[feature_columns].notna().sum(axis=1).eq(0).any():
        errors.append("Each case needs at least one numeric feature value.")
    if errors:
        return None, errors
    return cleaned[["id_student", *feature_columns]], []


st.set_page_config(page_title="Student Risk Review", page_icon="S", layout="wide")
st.markdown("""
<style>
.stApp {background:#f6f7f2;color:#183b2e;font-family:Inter,"Segoe UI",Arial,sans-serif}
[data-testid="stHeader"] {background:transparent}
.block-container {max-width:1260px;padding:1.5rem 2.5rem 3rem}
.stApp {--primary-color:#527a5b}
h1,h2,h3 {color:#183b2e;letter-spacing:-.025em}
.topbar {display:flex;justify-content:space-between;align-items:center;background:linear-gradient(105deg,#edf3e9 0%,#f5f6f0 72%,#eef2e8 100%);border:1px solid #e3e9df;border-radius:14px;padding:16px 22px;margin-bottom:14px;box-shadow:0 3px 12px rgba(42,70,45,.045)}
.brand {font-size:1.35rem;font-weight:700;letter-spacing:-.04em;color:#183b2e}
.brand-mark {display:inline-flex;align-items:center;justify-content:center;width:31px;height:31px;background:#dce9d7;color:#527a5b;border-radius:10px;font-size:.73rem;margin-right:10px;box-shadow:inset 0 0 0 1px #cfddc8}
.top-meta {font-size:.84rem;color:#718174}
.subtitle {font-size:.96rem;color:#657568;margin:0 0 14px;padding-left:2px}
.section-gap {height:26px}
.section-gap-small {height:16px}
.verdict {display:flex;justify-content:space-between;align-items:center;gap:20px;padding:22px 27px;border:1px solid #d5e1cf;border-radius:14px;background:linear-gradient(110deg,#eaf2e5 0%,#f3f5e9 100%);margin:12px 0 0;box-shadow:0 6px 18px rgba(40,70,44,.08)}
.verdict-label {display:inline-block;font-size:.68rem;font-weight:750;letter-spacing:.11em;color:#765822;text-transform:uppercase;margin:0 0 9px;padding:5px 9px;border-radius:6px;background:#f6e9c5}
.verdict h2 {font-size:2rem;margin:0 0 4px;color:#183b2e}
.verdict-copy {font-size:.97rem;color:#526b56;margin:0}
.verdict-score {font-size:3rem;line-height:1;font-weight:750;letter-spacing:-.06em;color:#183b2e;text-align:center;min-width:165px;border-left:1px solid #c9d8c3;padding-left:26px}
.verdict-score small {display:block;font-size:.8rem;letter-spacing:0;font-weight:500;color:#68796a;margin-top:9px}
.verdict-result {display:inline-flex;align-items:center;gap:8px;margin-top:14px;padding:7px 11px;border:1px solid rgba(110,125,68,.18);border-radius:999px;background:rgba(255,255,255,.62);font-size:.84rem;color:#566746}
.risk-high {border-color:#ddc4b2;background:linear-gradient(110deg,#f5e9de,#f8f1e9)}
.risk-medium {border-color:#e3d4a7;background:linear-gradient(110deg,#f6f0dc,#faf6e9)}
.risk-mixed {border-color:#e0cb91;background:linear-gradient(110deg,#f4edd7,#f8f4e7)}
.risk-low {border-color:#d5e1cf;background:linear-gradient(110deg,#eaf2e5,#f3f5e9)}
.evidence-card {min-height:84px;padding:14px 16px;background:linear-gradient(150deg,#fff 0%,#f1f5ed 100%);border:1px solid #dfe7db;border-radius:11px;box-shadow:0 3px 10px rgba(42,70,45,.055);border-top:2px solid #d3e1ce}
.evidence-card small {display:block;font-size:.74rem;color:#718174;margin-bottom:8px}
.evidence-card strong {font-size:1.16rem;color:#254c36;font-weight:680}
[data-testid="stMetric"] {background:#f2f6ef;border:1px solid #e1e9dd;border-radius:12px;padding:12px 16px}
div.stButton>button[kind="primary"] {background:#dce8d5;border:1px solid #b8cbb0;color:#183b2e!important;font-weight:700;box-shadow:0 2px 5px rgba(42,70,45,.08)}
div.stButton>button[kind="primary"]:hover {background:#cddfc5;border-color:#a6bf9c;color:#183b2e!important}
[data-testid="stBaseButton-primary"] {background:#dce8d5!important;border:1px solid #b8cbb0!important;color:#183b2e!important;font-weight:700!important;box-shadow:0 2px 5px rgba(42,70,45,.08)}
[data-testid="stBaseButton-primary"]:hover {background:#cddfc5!important;border-color:#a6bf9c!important;color:#183b2e!important}
[data-testid="stExpander"] {border:1px solid #dce5d9;border-radius:11px;background:#fbfcf9;box-shadow:0 2px 7px rgba(42,70,45,.035)}
div[data-testid="stPopover"] button {font-weight:700!important}
div[data-testid="stPopover"] button[aria-expanded] {color:#254c36;border:1px solid #d3dfce;background:linear-gradient(105deg,#edf3e9,#f8f9f5);border-radius:10px;min-height:44px}
[data-testid="stPopoverBody"] {width:min(560px,calc(100vw - 32px))!important;max-width:calc(100vw - 32px)!important;min-width:0!important;box-sizing:border-box}
[data-testid="stPopoverBody"] [data-testid="stTextInput"], [data-testid="stPopoverBody"] [data-testid="stNumberInput"] {width:100%;max-width:260px}
[data-testid="stPopoverBody"] [data-testid="stFileUploader"] {width:100%!important;max-width:132px!important;margin-left:auto}
[data-testid="stPopoverBody"] [data-testid="stFileUploaderDropzone"] {min-height:34px!important;padding:0!important;background:transparent!important;border:0!important;display:flex;justify-content:flex-end;align-items:center}
[data-testid="stPopoverBody"] [data-testid="stFileUploaderDropzoneInstructions"] {display:none!important}
[data-testid="stPopoverBody"] [data-testid="stFileUploaderDropzone"] button {min-height:30px!important;padding:2px 8px!important;font-size:.78rem;margin:0!important;background:#f3f6f0;border:1px solid #d7e1d2;color:#254c36}
.csv-label {font-size:.75rem;font-weight:650;color:#526b56;text-align:right;white-space:nowrap;padding-top:9px}
div[data-testid="stTabs"] button[aria-selected="true"] {background:#e5edde;color:#214a34;border-radius:9px 9px 0 0}
div[data-testid="stDataFrame"] {border:1px solid #dce5d9;border-radius:11px;overflow:hidden;box-shadow:0 3px 12px rgba(42,70,45,.055)}
@media (max-width:900px) {.block-container {padding:1rem .9rem 2rem}.section-gap {height:22px}.verdict {padding:18px}.verdict-score {min-width:100px;font-size:2.2rem;padding-left:16px}}
</style>
<div class="topbar"><div class="brand"><span class="brand-mark">SR</span>Student risk review</div><div class="top-meta">OULAD &middot; Case review</div></div>
<p class="subtitle">Review student risk signals across models.</p>
""", unsafe_allow_html=True)

try:
    data = load_data()
except Exception as exc:
    st.error(f"Could not load the project dataset at {DATA}. Details: {exc}")
    st.stop()

cutoff = 40
selected_models = ["Random Forest", "Logistic Regression"]
setup_col, case_col = st.columns(2, gap="medium")
with setup_col:
    with st.popover("**Analysis setup**", use_container_width=True):
        st.markdown("### Analysis setup")
        cutoff = st.select_slider("Course point", options=[20, 40, 60, 80, 100], value=cutoff,
                                  format_func=lambda value: f"{value}%")
        selected_models = st.multiselect("Models to compare", list(MODEL_INFO), default=selected_models)

with case_col:
    with st.popover("**Enter a case**", use_container_width=True):
        form_title, upload_label_col, upload_col = st.columns([2.7, 1.3, 1.3], gap="small")
        with form_title:
            st.markdown("### Enter a case")
        with upload_label_col:
            st.markdown("<div class='csv-label'>Case CSV upload</div>", unsafe_allow_html=True)
        with upload_col:
            upload = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
        if upload is None:
            st.session_state.pop("case_upload_digest", None)
            st.session_state.case_upload_errors = []
        else:
            upload_digest = hashlib.sha256(upload.getvalue()).hexdigest()
            if upload_digest != st.session_state.get("case_upload_digest"):
                st.session_state.case_upload_digest = upload_digest
                st.session_state.case_upload_errors = []
                try:
                    uploaded = pd.read_csv(upload)
                    model_features = [column for column in data.select_dtypes(include=np.number).columns if column not in IDENTIFIERS]
                    validated, errors = validate_case_upload(uploaded, model_features)
                    if errors:
                        st.session_state.case_upload_errors = errors
                    else:
                        st.session_state.cases = validated.to_dict("records")
                        st.success(f"Validated and loaded {len(validated)} cases.")
                except Exception as exc:
                    st.session_state.case_upload_errors = [f"Could not read CSV. Check that it is valid UTF-8 CSV. Details: {exc}"]
            for error in st.session_state.get("case_upload_errors", []):
                st.error(error)
        with st.form("case_form", clear_on_submit=True):
            case_id = st.text_input("Case label", placeholder="e.g. Case 001")
            entered = {}
            cols = st.columns(2)
            for index, (feature, (label, lo, hi, step)) in enumerate(INPUTS.items()):
                with cols[index % 2]:
                    default = float(data.loc[data["cutoff"].eq(cutoff), feature].median()) if feature in data else 0.0
                    entered[feature] = st.number_input(label, min_value=lo, max_value=hi,
                        value=float(np.clip(default, lo, hi)), step=step, key=f"entry_{feature}")
            add_case = st.form_submit_button("Add case", type="primary", use_container_width=True)
        if add_case:
            st.session_state.setdefault("cases", [])
            st.session_state.cases.append({"id_student": case_id.strip() or f"Case {len(st.session_state.cases)+1:03d}", **entered})
        cases = st.session_state.get("cases", [])
        if cases:
            st.caption(f"{len(cases)} case{'s' if len(cases) != 1 else ''} loaded")
            case_frame = pd.DataFrame(cases)
            visible_columns = ["id_student"] + [feature for feature in INPUTS if feature in case_frame]
            st.dataframe(case_frame[visible_columns], hide_index=True, use_container_width=True)
            if st.button("Clear cases"):
                st.session_state.cases = []
                st.rerun()

sample_col, invalid_col, _ = st.columns([1.25, 1.25, 3.5])
with sample_col:
    st.download_button("Download 3 sample cases", data=(ROOT / "sample_student_cases.csv").read_bytes(),
                       file_name="sample_student_cases.csv", mime="text/csv", use_container_width=True)
with invalid_col:
    st.download_button("Download invalid example", data=(ROOT / "sample_invalid_cases.csv").read_bytes(),
                       file_name="sample_invalid_cases.csv", mime="text/csv", use_container_width=True)

st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
title_col, run_col = st.columns([4, 1])
with title_col:
    st.markdown("## Comparative analysis")
cases = st.session_state.get("cases", [])
analysis_signature = (
    cutoff,
    tuple(selected_models),
    tuple(tuple(sorted((str(key), repr(value)) for key, value in case.items())) for case in cases),
)
with run_col:
    run_analysis = st.button("Run analysis", type="primary", disabled=not cases or not selected_models,
                             use_container_width=True)

if run_analysis:
    all_results = []
    for case in cases:
        model_rows = []
        model_errors = []
        for model_name in selected_models:
            with st.spinner(f"Fitting {model_name} on the project data..."):
                try:
                    features, imputer, scaler, model, metrics, train_size = fit_model(cutoff, model_name)
                    case_features = pd.DataFrame([{f: case.get(f, np.nan) for f in features}]).replace([np.inf, -np.inf], np.nan)
                    vector = imputer.transform(case_features)
                    if scaler is not None:
                        vector = scaler.transform(vector)
                    class_index = list(model.classes_).index(1)
                    probability = float(model.predict_proba(vector)[0, class_index])
                    model_rows.append({"Model": model_name, "Risk estimate": probability,
                                       **{key: value for key, value in metrics.items()}})
                except Exception as exc:
                    model_errors.append(f"{model_name}: {exc}")
        all_results.append({"models": model_rows, "errors": model_errors})
    st.session_state.analysis_signature = analysis_signature
    st.session_state.analysis_results = all_results
    st.rerun()

if not selected_models:
    st.info("Choose at least one model in Analysis setup.")
elif not cases:
    st.info("Enter or upload student cases to begin.")
elif st.session_state.get("analysis_signature") != analysis_signature:
    st.info("Cases or settings have changed. Click **Run analysis** to update the results.")
else:
    all_results = st.session_state.analysis_results
    tabs = st.tabs([str(case.get("id_student", f"Case {index+1}")) for index, case in enumerate(cases)])
    for case, result, tab in zip(cases, all_results, tabs):
        with tab:
            for error in result["errors"]:
                st.error(error)
            model_rows = result["models"]
            if not model_rows:
                continue

            estimates = [row["Risk estimate"] for row in model_rows]
            mean_estimate = float(np.mean(estimates))
            low, high = min(estimates), max(estimates)
            if len(estimates) == 1:
                verdict, risk_class = "Single model selected", "risk-low"
                detail = f"{model_rows[0]['Model']} estimate."
            elif high - low >= .25:
                verdict, risk_class = "Mixed model signals", "risk-mixed"
                detail = f"Model estimates range from {low:.0%} to {high:.0%}."
            else:
                verdict, risk_class = "Models are relatively consistent", "risk-low"
                detail = f"Model estimates range from {low:.0%} to {high:.0%}."

            st.markdown(f"""
            <div class="verdict {risk_class}">
              <div><p class="verdict-label">Average model estimate</p><h2>{mean_estimate:.0%}</h2>
                <div class="verdict-result"><strong>Model verdict</strong><span>{verdict}</span></div>
                <p class="verdict-copy" style="margin-top:8px">{detail}</p></div>
              <div class="verdict-score">{len(model_rows)}<small>models compared</small></div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<div class='section-gap-small'></div>", unsafe_allow_html=True)
            evidence_cols = st.columns(4)
            for column, (label, value) in zip(evidence_cols, explain_case(pd.Series(case), cutoff)):
                column.markdown(f"<div class='evidence-card'><small>{label}</small><strong>{value}</strong></div>", unsafe_allow_html=True)

            st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
            comparison = pd.DataFrame([
                {"Model": row["Model"], "Risk estimate": row["Risk estimate"]}
                for row in model_rows
            ]).set_index("Model")
            comparison_style = (
                comparison.style
                .format({"Risk estimate": "{:.0%}"})
                .set_table_styles([
                    {"selector": "thead th", "props": [("background-color", "#e4edde"), ("color", "#254c36"), ("font-weight", "700")]},
                    {"selector": "tbody td", "props": [("padding", "12px 16px")]},
                    {"selector": "tbody tr:nth-child(even)", "props": [("background-color", "#f7f9f5")]},
                ])
            )
            st.dataframe(comparison_style, use_container_width=True)

            with st.expander("Model quality and interpretation"):
                validation = pd.DataFrame([
                    {"Model": row["Model"], **{metric: row[metric] for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}}
                    for row in model_rows
                ]).set_index("Model")
                st.dataframe(validation.style.format("{:.3f}"), use_container_width=True)
                for row in model_rows:
                    strength, limit = MODEL_INFO[row["Model"]][1:]
                    st.markdown(f"**{row['Model']}** - {strength} Limitation: {limit}")

            st.markdown("<div class='section-gap-small'></div>", unsafe_allow_html=True)
            st.caption("Exploratory estimate from OULAD data. Review with a person before acting.")
