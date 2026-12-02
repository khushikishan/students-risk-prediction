"""Build and open a staged, held-out student risk prediction demonstration."""
from __future__ import annotations

import argparse
import html
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "combined_features.csv"
DEFAULT_OUTPUT = ROOT / "reports" / "presentation_demo" / "student_risk.html"
SEED = 42
CUTOFF = 20
MAX_TRAIN_ROWS = 5000
TARGET = "at_risk"
EXCLUDED = {
    "code_module", "code_presentation", "id_student", "cutoff", "at_risk",
    "multiclass_target", "has_history", "module_presentation_length",
    "date_registration", "date_unregistration",
}


def sample_held_out_student() -> dict:
    """Fit a small model without the sample student's records, then score one case."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed student features are missing: {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH)
    frame = frame.loc[frame["cutoff"].eq(CUTOFF)].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No processed student rows exist for the {CUTOFF}% cutoff")

    feature_columns = [
        column for column in frame.columns
        if column not in EXCLUDED and pd.api.types.is_numeric_dtype(frame[column])
    ]
    X = frame[feature_columns].astype(float)
    y = frame[TARGET].astype(int)
    groups = frame["id_student"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_indices, held_out_indices = next(splitter.split(X, y, groups=groups))
    rng = np.random.default_rng(SEED)
    held_out_students = frame.iloc[held_out_indices]["id_student"].unique()
    sampled_student = rng.choice(held_out_students)
    enrollment_indices = frame.index[
        frame["id_student"].eq(sampled_student)
        & frame.index.isin(held_out_indices)
    ].to_numpy()
    chosen_index = int(rng.choice(enrollment_indices))

    train_indices, _ = train_test_split(
        train_indices,
        train_size=min(MAX_TRAIN_ROWS, len(train_indices)),
        stratify=y.iloc[train_indices],
        random_state=SEED,
    )
    X_train_raw = X.iloc[train_indices]
    y_train = y.iloc[train_indices].to_numpy()
    X_sample_raw = X.iloc[[chosen_index]]

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_sample = imputer.transform(X_sample_raw)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_sample = scaler.transform(X_sample)

    _, counts = np.unique(y_train, return_counts=True)
    if len(counts) < 2:
        raise ValueError("The training partition does not contain both risk classes")
    min_count = int(counts.min())
    if min_count > 1:
        sampler = SMOTE(k_neighbors=min(5, min_count - 1), random_state=SEED)
        X_train, y_train = sampler.fit_resample(X_train, y_train)

    print(f"Training the demonstration model on {len(train_indices):,} training rows…")
    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(X_train, y_train)
    risk_score = float(model.predict_proba(X_sample)[0, list(model.classes_).index(1)])
    predicted_at_risk = risk_score >= 0.5
    actual_at_risk = bool(y.iloc[chosen_index])
    record = frame.iloc[chosen_index]

    return {
        "risk_score": risk_score,
        "predicted_at_risk": predicted_at_risk,
        "actual_at_risk": actual_at_risk,
        "assessment_count": _format_count(record.get("assessment_count")),
        "active_vle_days": _format_count(record.get("active_vle_days")),
        "latest_score": _format_score(record.get("latest_score")),
        "feature_count": len(feature_columns),
    }


def _format_count(value) -> str:
    if pd.isna(value):
        return "Not available"
    return f"{int(value):,}"


def _format_score(value) -> str:
    if pd.isna(value):
        return "No early score"
    return f"{float(value):.0f} / 100"


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Student Risk Prediction | One Student Demo</title>
<style>
:root{--navy:#101c2c;--ink:#122136;--muted:#65758a;--paper:#f6f8fb;--teal:#32b7a4;--red:#d65c69;--line:#e1e8f0}*{box-sizing:border-box}
body{margin:0;min-height:100vh;padding:25px;display:grid;place-items:center;background:radial-gradient(ellipse at 10% 0%,#2a4b70 0,transparent 40%),linear-gradient(135deg,#101c2c,#182c43);font-family:Inter,Segoe UI,Arial,sans-serif;color:white}.wrap{width:min(1080px,100%)}
.top{display:flex;justify-content:space-between;align-items:center;margin:0 4px 15px;color:#dbe5f1;font-size:12px;text-transform:uppercase;letter-spacing:.1em}.brand{font-weight:800;display:flex;align-items:center;gap:9px}.dot{width:10px;height:10px;border-radius:50%;background:var(--teal);box-shadow:0 0 18px #32b7a488}.card{background:var(--paper);color:var(--ink);border-radius:22px;box-shadow:0 25px 80px #020a1677;overflow:hidden;padding:38px 48px 32px;animation:enter .55s ease both}@keyframes enter{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.eyebrow{color:#50749a;font-size:12px;font-weight:800;letter-spacing:.14em;text-transform:uppercase}.heading{font-size:clamp(30px,5vw,48px);line-height:1.04;letter-spacing:-.04em;margin:10px 0}.sub{color:var(--muted);font-size:16px;margin:0}.pill{display:inline-flex;margin-top:18px;padding:8px 12px;border-radius:99px;background:#e7eef6;color:#425a74;font-size:12px;font-weight:700}.timeline{height:8px;margin:30px 0 27px;border-radius:8px;background:#e1e8f0;position:relative}.timeline-fill{height:100%;width:20%;border-radius:8px;background:linear-gradient(90deg,#33bca8,#5ca7d3)}.timeline-mark{position:absolute;left:20%;top:50%;width:17px;height:17px;border-radius:50%;background:#2eb49f;border:4px solid white;box-shadow:0 0 0 2px #2eb49f;transform:translate(-50%,-50%)}.timeline-label{position:absolute;top:18px;left:20%;transform:translateX(-50%);font-size:11px;color:#52718d;font-weight:800}
.content{display:grid;grid-template-columns:1fr 1.12fr;gap:22px;align-items:stretch}.panel{border:1px solid var(--line);background:white;border-radius:17px;padding:21px}.panel-title{font-size:12px;text-transform:uppercase;letter-spacing:.1em;color:#718096;font-weight:800;margin:0 0 15px}.feature{display:flex;justify-content:space-between;gap:12px;padding:13px 0;border-top:1px solid #edf1f5;opacity:0;transform:translateX(-8px);transition:.55s}.feature.visible{opacity:1;transform:translateX(0)}.feature span{font-size:13px;color:#5e6e82}.feature strong{font-size:14px;color:#1c334d;text-align:right}.model-chip{display:inline-flex;align-items:center;gap:8px;color:#567087;font-size:12px;font-weight:700;margin-bottom:18px}.model-chip:before{content:'';width:8px;height:8px;background:#5277d7;border-radius:50%}.risk-score{display:flex;align-items:center;gap:18px;opacity:0;transform:translateY(10px);transition:.65s}.risk-score.visible{opacity:1;transform:translateY(0)}.gauge{width:106px;height:106px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(var(--score-color) var(--score),#e7edf3 0);position:relative;flex:none}.gauge:before{content:'';position:absolute;inset:9px;background:white;border-radius:50%}.gauge strong{position:relative;font-size:23px;color:#18324b}.score-copy strong{font-size:19px;display:block;color:#1c334d}.score-copy span{font-size:12px;color:var(--muted);display:block;margin-top:5px}.prediction{margin-top:17px;padding:12px 14px;border-radius:11px;font-size:14px;font-weight:800;display:inline-flex;gap:8px;align-items:center;opacity:0;transform:scale(.97);transition:.5s}.prediction.visible{opacity:1;transform:scale(1)}.prediction.risk{background:#fff0f1;color:#ae3d4a}.prediction.safe{background:#e8f7f4;color:#207e72}.actual{margin-top:15px;padding:13px 14px;border:1px dashed #9eacbb;border-radius:11px;color:#40556d;font-size:13px;opacity:0;transform:translateY(8px);transition:.55s}.actual.visible{opacity:1;transform:translateY(0)}
.takeaway{margin-top:18px;background:#e8f6f4;border-left:4px solid var(--teal);border-radius:0 11px 11px 0;padding:13px 16px;color:#34515c;font-size:13px;line-height:1.45;opacity:0;transform:translateY(8px);transition:.55s}.takeaway.visible{opacity:1;transform:translateY(0)}.caption{min-height:23px;margin:16px 2px 0;color:#56677c;font-size:13px;font-weight:650}.controls{display:flex;align-items:center;gap:9px;margin:15px 3px 0}.controls button{border:1px solid #50657c;background:#1b3047;color:white;border-radius:9px;padding:9px 14px;font-weight:700;font-size:12px;cursor:pointer}.controls button:hover{background:#2b4662}.controls .play{background:var(--teal);color:#062d35;border-color:var(--teal)}.bar{height:4px;flex:1;background:#41566c;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;width:0;background:var(--teal);transition:width .5s}.help{margin:8px 3px;color:#abb9c9;font-size:11px}.key{border:1px solid #62768d;border-radius:4px;padding:2px 5px}
@media(max-width:760px){body{padding:12px}.card{padding:24px 20px}.content{grid-template-columns:1fr}.heading{font-size:33px}.top{font-size:10px}.panel{padding:16px}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;transition-duration:.01ms!important}}
</style></head><body><main class="wrap">
<header class="top"><div class="brand"><span class="dot"></span> Student Risk Prediction</div><span>Single-case walkthrough</span></header>
<article class="card">
  <div class="eyebrow">One anonymized held-out enrollment · 20% checkpoint</div>
  <h1 class="heading">Can we spot risk early?</h1>
  <p class="sub">A simple model uses only the information available at this point in the course.</p>
  <span class="pill">Logistic Regression · __FEATURE_COUNT__ predictors · held-out student IDs</span>
  <div class="timeline"><div class="timeline-fill"></div><span class="timeline-mark"></span><span class="timeline-label">Prediction point</span></div>
  <section class="content">
    <div class="panel"><h2 class="panel-title">Available snapshot</h2>
      <div class="feature" data-step="0"><span>Assessments completed</span><strong>__ASSESSMENTS__</strong></div>
      <div class="feature" data-step="1"><span>Active learning days</span><strong>__ACTIVE_DAYS__</strong></div>
      <div class="feature" data-step="2"><span>Latest assessment score</span><strong>__LATEST_SCORE__</strong></div>
    </div>
    <div class="panel"><h2 class="panel-title">Model assessment</h2><div class="model-chip">Binary risk model</div>
      <div class="risk-score" id="risk-score"><div class="gauge" style="--score:__SCORE_DEGREES__deg;--score-color:__SCORE_COLOR__"><strong>__RISK_PERCENT__%</strong></div><div class="score-copy"><strong>Estimated risk score</strong><span>At-risk class score · flag threshold: 50%</span></div></div>
      <div class="prediction __PREDICTION_STYLE__" id="prediction"><span>●</span> Model flag: __PREDICTED_LABEL__</div>
      <div class="actual" id="actual">Held-out final outcome: <strong>__ACTUAL_LABEL__</strong></div>
    </div>
  </section>
  <div class="takeaway" id="takeaway">__TAKEAWAY__</div>
  <p class="caption" id="caption">The anonymized feature snapshot will appear first.</p>
</article>
<nav class="controls"><button class="play" id="toggle" type="button">Pause</button><button id="next" type="button">Next reveal</button><button id="restart" type="button">Restart</button><div class="bar"><i id="progress"></i></div><span id="state" class="help">Auto-starting…</span></nav>
<p class="help">Auto-play begins after a short countdown. <span class="key">Space</span> pause/resume · <span class="key">→</span> next reveal · <span class="key">R</span> restart</p>
</main><script>
const features=[...document.querySelectorAll('.feature')];
const caption=document.getElementById('caption'), progress=document.getElementById('progress');
const toggle=document.getElementById('toggle'), state=document.getElementById('state');
const steps=[
  'These are a few features available by the 20% course checkpoint.',
  'The model turns the available snapshot into an estimated risk score.',
  'It assigns a simple flag using the 0.50 classification threshold.',
  'Now we reveal the held-out enrollment’s final outcome for comparison.',
  'This is one anonymized example, not a guarantee about any student.'
];
let step=0, playing=true, timer=null;
function clearTimer(){if(timer){clearTimeout(timer);timer=null}}
function schedule(delay=4700){clearTimer();if(playing)timer=setTimeout(advance,delay)}
function setPlaying(value){playing=value;toggle.textContent=playing?'Pause':'Resume';state.textContent=playing?'Auto-playing':'Paused';if(playing)schedule(250);else clearTimer()}
function updateProgress(){progress.style.width=`${Math.min(100,step/steps.length*100)}%`}
function advance(){clearTimer();if(step<3){features[step].classList.add('visible');caption.textContent=steps[0];if(step===2)document.getElementById('risk-score').classList.add('visible')}
  else if(step===3){document.getElementById('prediction').classList.add('visible');caption.textContent=steps[2]}
  else if(step===4){document.getElementById('actual').classList.add('visible');caption.textContent=steps[3]}
  else if(step===5){document.getElementById('takeaway').classList.add('visible');caption.textContent=steps[4];state.textContent='Demo complete';playing=false;toggle.textContent='Replay'}
  step++;updateProgress();schedule();}
toggle.addEventListener('click',()=>{if(!playing&&step>5){step=0;features.forEach(el=>el.classList.remove('visible'));document.getElementById('risk-score').classList.remove('visible');document.getElementById('prediction').classList.remove('visible');document.getElementById('actual').classList.remove('visible');document.getElementById('takeaway').classList.remove('visible');updateProgress();setPlaying(true);return}setPlaying(!playing)});
document.getElementById('next').addEventListener('click',advance);
document.getElementById('restart').addEventListener('click',()=>location.reload());
document.addEventListener('keydown',event=>{if(event.code==='Space'){event.preventDefault();setPlaying(!playing)}if(event.key==='ArrowRight'){event.preventDefault();advance()}if(event.key.toLowerCase()==='r')location.reload()});
setTimeout(()=>{state.textContent='Auto-playing';schedule(650)},2700);
</script></body></html>"""


def build_html() -> str:
    print("Loading the 20% course-cutoff features and preparing a held-out example…")
    case = sample_held_out_student()
    risk_score = case["risk_score"]
    risk_percent = round(risk_score * 100)
    predicted_label = "At risk" if case["predicted_at_risk"] else "Not flagged"
    actual_label = "At risk" if case["actual_at_risk"] else "Not at risk"
    score_color = "#d65c69" if case["predicted_at_risk"] else "#32b7a4"
    takeaway = (
        "The sample enrollment was held out by student ID, and imputation, scaling, and SMOTE were fitted on training rows only. "
        "The score is a model estimate, not a certainty or a recommendation about a real student."
    )
    replacements = {
        "__ASSESSMENTS__": html.escape(case["assessment_count"]),
        "__ACTIVE_DAYS__": html.escape(case["active_vle_days"]),
        "__LATEST_SCORE__": html.escape(case["latest_score"]),
        "__SCORE_DEGREES__": f"{risk_score * 360:.1f}",
        "__SCORE_COLOR__": score_color,
        "__RISK_PERCENT__": str(risk_percent),
        "__PREDICTION_STYLE__": "risk" if case["predicted_at_risk"] else "safe",
        "__PREDICTED_LABEL__": predicted_label,
        "__ACTUAL_LABEL__": actual_label,
        "__FEATURE_COUNT__": str(case["feature_count"]),
        "__TAKEAWAY__": takeaway,
    }
    page = HTML_TEMPLATE
    for placeholder, value in replacements.items():
        page = page.replace(placeholder, value)
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="HTML file to generate")
    parser.add_argument("--no-open", action="store_true", help="Generate the HTML without opening a browser")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_html(), encoding="utf-8")
    print(f"Presentation saved to {output}")
    if not args.no_open:
        webbrowser.open(output.resolve().as_uri())
        print("Opened the presentation in your default browser.")


if __name__ == "__main__":
    main()
