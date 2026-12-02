"""Build and automatically open a staged browser presentation of saved results."""
from __future__ import annotations

import argparse
import csv
import html
import json
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "reports" / "presentation_demo" / "index.html"
BINARY_RESULTS = ROOT / "data" / "processed" / "binary_experiments" / "summary.csv"
FEATURE_GROUP_RESULTS = ROOT / "data" / "processed" / "analysis" / "feature_group_comparison.csv"

CUTOFFS = [20, 40, 60, 80, 100]
MODELS = {
    "lr": ("Logistic Regression", "#5277d7"),
    "svm": ("Linear SVM", "#9a6ed3"),
    "nb": ("Naive Bayes", "#dd944a"),
    "rf": ("Random Forest", "#229887"),
    "xgb": ("XGBoost", "#db5f68"),
}
FEATURE_GROUPS = {
    "all_features": ("All features", "#5277d7"),
    "assessment_only": ("Assessment only", "#d45f74"),
    "engagement_assessment": ("Engagement + assessment", "#249985"),
    "engagement_interaction": ("Engagement + interaction", "#db9850"),
    "engagement_only": ("Engagement only", "#8365b8"),
    "interaction_assessment": ("Interaction + assessment", "#497fa0"),
    "interaction_only": ("Interaction only", "#656f7e"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required results CSV was not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def series_from_csv(
    rows: list[dict[str, str]],
    *,
    x_key: str,
    group_key: str,
    value_key: str,
    labels: dict[str, tuple[str, str]],
) -> list[dict]:
    values: dict[tuple[str, int], float] = {}
    for row in rows:
        group = row[group_key]
        if group not in labels:
            continue
        key = (group, int(row[x_key]))
        if key in values:
            raise ValueError(f"Duplicate chart result for {group} at cutoff {key[1]}")
        values[key] = float(row[value_key])

    chart_series = []
    for group, (label, color) in labels.items():
        points = [values.get((group, cutoff)) for cutoff in CUTOFFS]
        if any(value is None for value in points):
            raise ValueError(f"Incomplete chart data for {label}; expected cutoffs {CUTOFFS}")
        chart_series.append({"key": group, "label": label, "color": color, "values": points})
    return chart_series


def _text(x: float, y: float, value: str, *, cls: str = "", anchor: str = "middle") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">'
        f"{html.escape(value)}</text>"
    )


def make_chart(series: list[dict], title: str, description: str, y_label: str) -> str:
    width, height = 1040, 450
    left, right, top, bottom = 88, 982, 35, 305
    x_at = lambda i: left + i * (right - left) / (len(CUTOFFS) - 1)
    y_at = lambda value: bottom - value * (bottom - top)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(description)}">',
        f'<title>{html.escape(title)}</title>',
    ]
    for tick in range(0, 6):
        score = tick / 5
        y = y_at(score)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid-line"/>')
        parts.append(_text(left - 18, y + 5, f"{score:.1f}", cls="axis-label", anchor="end"))
    parts.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" class="axis-line"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" class="axis-line"/>',
    ])
    for i, cutoff in enumerate(CUTOFFS):
        x = x_at(i)
        parts.append(f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" y2="{bottom + 5}" class="axis-line"/>')
        parts.append(_text(x, bottom + 30, f"{cutoff}%", cls="axis-label"))
    parts.append(_text((left + right) / 2, 370, "Course completion at prediction time", cls="axis-title"))
    parts.append(f'<text x="25" y="{(top + bottom) / 2}" class="axis-title" text-anchor="middle" transform="rotate(-90 25 {(top + bottom) / 2})">{html.escape(y_label)}</text>')

    for index, item in enumerate(series):
        coords = [(x_at(i), y_at(value)) for i, value in enumerate(item["values"])]
        path = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y) in enumerate(coords))
        parts.append(f'<g class="series" data-index="{index}">')
        parts.append(f'<path d="{path}" pathLength="1" class="series-line" stroke="{item["color"]}"/>')
        for x, y in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" class="series-dot" fill="{item["color"]}"/>')
        parts.append("</g>")

    legend_y = 405
    per_row = 4 if len(series) > 5 else 3
    slot = (right - left) / per_row
    for i, item in enumerate(series):
        row, col = divmod(i, per_row)
        x = left + col * slot
        y = legend_y + row * 23
        parts.append(f'<g class="legend-item" data-index="{i}">')
        parts.append(f'<line x1="{x:.1f}" y1="{y - 4}" x2="{x + 22:.1f}" y2="{y - 4}" stroke="{item["color"]}" stroke-width="3"/>')
        parts.append(_text(x + 30, y, item["label"], cls="legend-label", anchor="start"))
        parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Risk Prediction | Results Demo</title>
<style>
:root{color-scheme:dark;--navy:#101c2c;--ink:#122136;--muted:#637187;--paper:#f6f8fb;--teal:#3ec7b2;--line:#e1e7ef;--white:#fff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 12% 0%,#294368 0,transparent 42%),linear-gradient(135deg,#101c2c,#162b42);font-family:Inter,Segoe UI,Arial,sans-serif;color:#fff;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:26px}
.shell{width:min(1220px,100%)}.topbar{display:flex;justify-content:space-between;align-items:center;margin:0 4px 16px;color:#dbe5f1;font-size:13px;letter-spacing:.08em;text-transform:uppercase}.brand{display:flex;align-items:center;gap:10px;font-weight:700}.mark{width:11px;height:11px;border-radius:50%;background:var(--teal);box-shadow:0 0 20px #3ec7b2aa}.slide{display:none;background:var(--paper);color:var(--ink);border-radius:22px;box-shadow:0 24px 80px #030b1670;overflow:hidden;min-height:710px;animation:slidein .6s ease both}.slide.active{display:block}@keyframes slidein{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
.slide-head{padding:35px 48px 16px;display:flex;justify-content:space-between;gap:20px;align-items:flex-start}.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:800;color:#49729a}.headline{font-size:clamp(27px,4vw,42px);line-height:1.08;margin:9px 0 8px;letter-spacing:-.035em}.subtitle{margin:0;color:var(--muted);font-size:16px}.chip{white-space:nowrap;padding:10px 14px;border:1px solid #dfe6ef;border-radius:99px;background:#fff;color:#526379;font-size:12px;font-weight:700}
.stat-row{padding:12px 48px 6px;display:flex;gap:12px;flex-wrap:wrap}.stat{border:1px solid #e1e8f0;background:#fff;border-radius:13px;padding:11px 16px;min-width:150px;opacity:0;transform:translateY(8px);transition:.5s}.stat.visible{opacity:1;transform:translateY(0)}.stat strong{display:block;font-size:20px;color:#18314b}.stat span{display:block;color:var(--muted);font-size:11px;margin-top:3px}
.chart-wrap{margin:12px 30px 0;background:#fff;border:1px solid #e5ebf2;border-radius:17px;padding:12px 18px 0}.chart-wrap svg{display:block;width:100%;height:auto}.grid-line{stroke:#e8edf3;stroke-width:1}.axis-line{stroke:#9caabd;stroke-width:1.2}.axis-label,.legend-label{font:12px Inter,Segoe UI,Arial,sans-serif;fill:#65758a}.axis-title{font:600 13px Inter,Segoe UI,Arial,sans-serif;fill:#44556b}.series{opacity:0;transition:opacity .6s}.series.revealed{opacity:1}.series-line{fill:none;stroke-width:3.7;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:1;stroke-dashoffset:1}.series.revealed .series-line{animation:draw 1.1s ease-out forwards}@keyframes draw{to{stroke-dashoffset:0}}.series-dot{stroke:#fff;stroke-width:2;transform-box:fill-box;transform-origin:center;transform:scale(.4);opacity:0}.series.revealed .series-dot{animation:dotpop .4s ease-out forwards;animation-delay:.55s}@keyframes dotpop{to{opacity:1;transform:scale(1)}}.legend-item{opacity:.3;transition:opacity .35s}.legend-item.revealed{opacity:1}.legend-item text{fill:#31435a;font-weight:600}
.takeaway{margin:14px 48px 0;padding:14px 18px;border-left:4px solid var(--teal);border-radius:0 12px 12px 0;background:#e9f7f5;color:#264653;font-size:15px;line-height:1.45;opacity:0;transform:translateY(8px);transition:.6s}.takeaway.visible{opacity:1;transform:translateY(0)}.stage-copy{min-height:23px;margin:12px 48px 2px;color:#526379;font-size:13px;font-weight:650}.controlbar{display:flex;align-items:center;gap:10px;margin:15px 4px 0}.progress-track{height:4px;flex:1;background:#405268;border-radius:9px;overflow:hidden}.progress-fill{height:100%;width:0;background:var(--teal);transition:width .55s}.controlbar button{border:1px solid #51657d;background:#192d43;color:#fff;padding:9px 14px;border-radius:9px;cursor:pointer;font-size:12px;font-weight:700}.controlbar button:hover{background:#29435f}.controlbar .primary{background:#2cbaa6;border-color:#2cbaa6;color:#092b35}.hint{color:#b8c5d3;font-size:11px;margin:9px 4px 0}.caption{color:#9eb1c6;font-size:12px}.foot{display:flex;gap:12px;align-items:center}.kbd{border:1px solid #60748a;border-radius:5px;padding:2px 5px;color:#d9e3ed}.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
@media(max-width:760px){body{padding:12px}.slide{min-height:0;border-radius:16px}.slide-head{padding:24px 22px 10px}.stat-row{padding:8px 22px}.chart-wrap{margin:8px 12px 0;padding:7px}.takeaway{margin:12px 22px 0}.stage-copy{margin:10px 22px 0}.chip{display:none}.topbar{font-size:11px}.controlbar button{padding:8px}.hint{line-height:1.6}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;transition-duration:.01ms!important}}
</style>
</head>
<body>
<main class="shell" aria-live="polite">
  <header class="topbar"><div class="brand"><span class="mark"></span> Student Risk Prediction</div><div class="foot"><span class="caption">Analysis showcase</span><span id="slide-counter">01 / 02</span></div></header>
  <section class="slide active" id="slide-0" data-speed="4400" aria-label="Binary performance demo">
    <div class="slide-head"><div><div class="eyebrow">01 · Binary classification</div><h1 class="headline">Earlier signals. More time to act.</h1><p class="subtitle">At-risk F1 as course information becomes available</p></div><div class="chip">25 trials · 5 course cutoffs</div></div>
    <div class="stat-row"><div class="stat" id="binary-start"><strong>—</strong><span>XGBoost · at 20% completion</span></div><div class="stat" id="binary-end"><strong>—</strong><span>XGBoost · at 100% completion</span></div><div class="stat"><strong>F1</strong><span>At-risk class</span></div></div>
    <div class="chart-wrap">__BINARY_CHART__</div>
    <p class="stage-copy" id="copy-0">The plotted model lines will appear one at a time.</p>
    <div class="takeaway" id="takeaway-0">__BINARY_TAKEAWAY__</div>
  </section>
  <section class="slide" id="slide-1" data-speed="3700" aria-label="Multiclass feature group demo">
    <div class="slide-head"><div><div class="eyebrow">02 · Multiclass classification</div><h1 class="headline">Which signals help distinguish outcomes?</h1><p class="subtitle">Macro F1 by feature group, averaged across five models</p></div><div class="chip">7 feature groups · 5 cutoffs</div></div>
    <div class="stat-row"><div class="stat" id="assessment-stat"><strong>—</strong><span>Assessment-only · 20% completion</span></div><div class="stat" id="interaction-stat"><strong>—</strong><span>Interaction-only · 20% completion</span></div><div class="stat"><strong>Macro F1</strong><span>Multiclass average</span></div></div>
    <div class="chart-wrap">__MULTICLASS_CHART__</div>
    <p class="stage-copy" id="copy-1">Feature-group trends will appear one at a time.</p>
    <div class="takeaway" id="takeaway-1">__MULTICLASS_TAKEAWAY__</div>
  </section>
  <nav class="controlbar" aria-label="Presentation controls">
    <button id="toggle" class="primary" type="button">Pause</button><button id="step" type="button">Next reveal</button><button id="restart" type="button">Restart</button>
    <div class="progress-track" aria-label="Slide reveal progress"><div class="progress-fill" id="progress"></div></div>
    <span class="caption" id="play-state">Auto-starting…</span>
  </nav>
  <p class="hint">Auto-play starts after a short countdown. <span class="kbd">Space</span> pause/resume · <span class="kbd">→</span> next reveal · <span class="kbd">←</span> previous demo</p>
</main>
<script>
const captions = __CAPTIONS__;
const slides = [...document.querySelectorAll('.slide')];
const progress = document.getElementById('progress');
const copy = [document.getElementById('copy-0'), document.getElementById('copy-1')];
const toggle = document.getElementById('toggle');
const playState = document.getElementById('play-state');
const counter = document.getElementById('slide-counter');
let slideIndex = 0, stepIndex = 0, playing = true, timer = null;

const clearTimer = () => { if (timer) clearTimeout(timer); timer = null; };
const speed = () => Number(slides[slideIndex].dataset.speed);
function updateProgress() {
  const max = slides[slideIndex].querySelectorAll('.series').length + 1;
  progress.style.width = `${Math.min(100, stepIndex / max * 100)}%`;
}
function schedule(delay = speed()) {
  clearTimer();
  if (playing) timer = setTimeout(advance, delay);
}
function showSlide(index) {
  clearTimer();
  slideIndex = index;
  stepIndex = 0;
  slides.forEach((slide, i) => slide.classList.toggle('active', i === index));
  const slide = slides[index];
  slide.querySelectorAll('.series').forEach(el => el.classList.remove('revealed'));
  slide.querySelectorAll('.legend-item').forEach(el => el.classList.remove('revealed'));
  slide.querySelectorAll('.stat').forEach((el, i) => el.classList.toggle('visible', i === 2));
  slide.querySelector('.takeaway').classList.remove('visible');
  copy[index].textContent = index === 0 ? 'The model comparison begins shortly.' : 'The feature-group comparison begins shortly.';
  counter.textContent = `0${index + 1} / 02`;
  updateProgress();
  if (playing) schedule(900);
}
function advance() {
  clearTimer();
  const slide = slides[slideIndex];
  const series = [...slide.querySelectorAll('.series')];
  if (stepIndex < series.length) {
    const item = series[stepIndex];
    item.classList.add('revealed');
    const legend = slide.querySelector(`.legend-item[data-index="${stepIndex}"]`);
    if (legend) legend.classList.add('revealed');
    copy[slideIndex].textContent = captions[slideIndex][stepIndex];
    stepIndex++;
    if (stepIndex === series.length) {
      if (slideIndex === 0) {
        document.getElementById('binary-start').classList.add('visible');
        document.getElementById('binary-end').classList.add('visible');
      } else {
        document.getElementById('assessment-stat').classList.add('visible');
        document.getElementById('interaction-stat').classList.add('visible');
      }
    }
    updateProgress();
    schedule();
    return;
  }
  if (stepIndex === series.length) {
    slide.querySelector('.takeaway').classList.add('visible');
    copy[slideIndex].textContent = captions[slideIndex][series.length];
    stepIndex++;
    updateProgress();
    schedule(3200);
    return;
  }
  if (slideIndex < slides.length - 1) {
    showSlide(slideIndex + 1);
  } else {
    playing = false;
    toggle.textContent = 'Play again';
    playState.textContent = 'Demo complete';
  }
}
function setPlaying(value) {
  playing = value;
  toggle.textContent = playing ? 'Pause' : (stepIndex > 0 ? 'Resume' : 'Play');
  playState.textContent = playing ? 'Auto-playing' : 'Paused';
  if (playing) schedule(250);
  else clearTimer();
}
toggle.addEventListener('click', () => {
  if (!playing && slideIndex === slides.length - 1 && stepIndex > slides[slideIndex].querySelectorAll('.series').length) {
    playing = true; showSlide(0); return;
  }
  setPlaying(!playing);
});
document.getElementById('step').addEventListener('click', advance);
document.getElementById('restart').addEventListener('click', () => { playing = true; setPlaying(true); showSlide(0); });
document.addEventListener('keydown', event => {
  if (event.code === 'Space') { event.preventDefault(); setPlaying(!playing); }
  if (event.key === 'ArrowRight') { event.preventDefault(); advance(); }
  if (event.key === 'ArrowLeft') { event.preventDefault(); playing = true; showSlide(Math.max(0, slideIndex - 1)); }
});
document.getElementById('binary-start').querySelector('strong').textContent = __BINARY_START__;
document.getElementById('binary-end').querySelector('strong').textContent = __BINARY_END__;
document.getElementById('assessment-stat').querySelector('strong').textContent = __ASSESSMENT_SCORE__;
document.getElementById('interaction-stat').querySelector('strong').textContent = __INTERACTION_SCORE__;
slides.forEach(slide => slide.querySelector('.stat-row .stat:last-child').classList.add('visible'));
setTimeout(() => { playState.textContent = 'Auto-playing'; schedule(700); }, 2800);
</script>
</body>
</html>
"""


def build_html() -> str:
    binary = series_from_csv(
        read_csv(BINARY_RESULTS),
        x_key="cutoff",
        group_key="model",
        value_key="f1_mean",
        labels=MODELS,
    )
    feature_groups = series_from_csv(
        read_csv(FEATURE_GROUP_RESULTS),
        x_key="cutoff",
        group_key="feature_group",
        value_key="f1_mean",
        labels=FEATURE_GROUPS,
    )
    binary_map = {item["key"]: item["values"] for item in binary}
    xgb_start, xgb_end = binary_map["xgb"][0], binary_map["xgb"][-1]
    feature_map = {item["key"]: item["values"] for item in feature_groups}
    assessment, interaction = feature_map["assessment_only"][0], feature_map["interaction_only"][0]

    binary_captions = [f"{item['label']} joins the cutoff comparison." for item in binary]
    binary_captions.append(f"At-risk F1 rises from {xgb_start:.3f} to {xgb_end:.3f} for XGBoost as the course progresses.")
    feature_captions = [f"Reveal the {item['label'].lower()} feature-group trend." for item in feature_groups]
    feature_captions.append(f"At 20% completion, assessment-only averages {assessment:.3f}; interaction-only averages {interaction:.3f} macro F1.")

    html_doc = HTML_TEMPLATE
    replacements = {
        "__BINARY_CHART__": make_chart(binary, "Binary at-risk F1 by course cutoff", "Binary at-risk class F1 across five course cutoffs and five models", "At-risk F1"),
        "__MULTICLASS_CHART__": make_chart(feature_groups, "Multiclass macro F1 by feature group", "Multiclass macro F1 across seven feature groups and five course cutoffs", "Macro F1"),
        "__BINARY_TAKEAWAY__": f"At-risk F1 for XGBoost rises from <strong>{xgb_start:.3f}</strong> at 20% to <strong>{xgb_end:.3f}</strong> at 100% completion. Earlier predictions trade some performance for more time to offer support.",
        "__MULTICLASS_TAKEAWAY__": f"At 20% completion, assessment-only averages <strong>{assessment:.3f}</strong> macro F1, while interaction-only averages <strong>{interaction:.3f}</strong>. Feature-group performance varies by model and cutoff.",
        "__CAPTIONS__": json.dumps([binary_captions, feature_captions]),
        "__BINARY_START__": json.dumps(f"{xgb_start:.3f}"),
        "__BINARY_END__": json.dumps(f"{xgb_end:.3f}"),
        "__ASSESSMENT_SCORE__": json.dumps(f"{assessment:.3f}"),
        "__INTERACTION_SCORE__": json.dumps(f"{interaction:.3f}"),
    }
    for placeholder, value in replacements.items():
        html_doc = html_doc.replace(placeholder, value)
    return html_doc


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
