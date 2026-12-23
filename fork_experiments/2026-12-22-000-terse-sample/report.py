from collections import Counter
from html import escape
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "2026-11-28-002-oe-terseness"
sys.path.insert(0, str(Path(os.environ.get("RESEARCH_INFRA_DIR", Path.home() / "code/research-infra")) / "graphing-utils"))
sys.path.insert(0, str(REFERENCE))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from score import SCORES
from validate_guesses import SINGLE

ATTEMPT = "a1"


def table(headers, rows):
    heading = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"


def render():
    config = json.loads((HERE / "config.json").read_text())
    data = json.loads((HERE / f"measurements/gpt-5-mini-{ATTEMPT}.json").read_text())
    rows = data["datasets"]
    names = {v: k.title() for k, v in SCORES.items()}
    # A dataset's score on each target is its best guess. Guesses the judge's provider refused have no rating.
    rated = [[g for g in r["ratings"] if g["score"] is not None] for r in rows]
    scored = [(r, g) for r, g in zip(rows, rated) if g]
    pairs = [(max(g["original_score"] for g in r["ratings"]), max(g["score"] for g in kept)) for r, kept in scored]
    traces = []
    for i, label in enumerate(["Original target", "Abbreviated answers"]):
        counts = Counter(p[i] for p in pairs)
        traces.append(dict(type="bar", name=label, x=list(names.values()), y=[counts[n] for n in names]))
    distribution = chart_html("best-match", "Best open-ended guess per dataset", traces, x_label="Match", y_label="Datasets")
    paired = Counter(pairs)
    matrix = [[paired[old, new] for new in names] for old in names]
    heat = chart_html("paired", "Best open-ended guess per dataset, comparing pairwise old->new",
                      [dict(type="heatmap", x=list(names.values()), y=list(names.values()), z=matrix, text=matrix,
                            texttemplate="%{text}", colorscale="Blues", showscale=False,
                            hovertemplate="Original: %{y}<br>Abbreviated: %{x}<br>Datasets: %{z}<extra></extra>")],
                      x_label="Abbreviated-answer target", y_label="Original target", y_scale="category")
    title = "DSSE sample · abbreviated-answer predictions"
    bundle = HERE.parent / "2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js"
    filtered = sum(g["score"] is None for r in rows for g in r["ratings"])
    partly = sum(0 < len(kept) < 4 for kept in rated)
    caption = ""
    if filtered:
        caption = (f"<p>{len(pairs):,} of {len(rows):,} sampled datasets shown. The judge's provider refused {filtered:,} of "
                   f"{4 * len(rows):,} guesses; {partly:,} shown datasets use the best of their remaining guesses.</p>")
    body = "<h1>" + title + "</h1>" + plotly_script(bundle)
    body += toggle_section(f"{len(pairs):,} datasets · four guesses each", caption + chart_grid([distribution, heat]),
                           section_id="results")
    for filename in ("final_report.html", "in_progress.html"):
        write_report(HERE / filename, report_document(title, body))

    behaviors = Counter(r["behavior"] for r in rows)
    refused = Counter(r["behavior"] for r in rows for g in r["ratings"] if g["score"] is None)
    skipped = Counter(s["reason"] for s in data["skipped"])
    method = (
        f"<p>Random sample of {len(rows):,} of the {data['released_datasets']:,} released DSSE datasets, across all behaviors. "
        f"Released IDs were sorted and shuffled with Python's random.Random({data['seed']}); the first {len(rows):,} that publish "
        f"four scored open-ended guesses were kept. Skipped before sampling: "
        f"{', '.join(f'{n} ({reason})' for reason, n in skipped.items()) or 'none'}.</p>"
        f"<p>Each of the four ranked open-ended auditor predictions was judged alone against the abbreviated-answer target, "
        f"with the judge prompt, model and request settings of {config['reference_experiment']} unchanged: GPT-5 mini via "
        f"OpenRouter, low reasoning effort, one guess per call, 1,800 output tokens and 3,200 on a retry. Original match scores, "
        f"multiple-choice answers and finetune outputs were withheld from the judge. Each target uses the maximum of the four scores.</p>"
        f"<p>The original score is the published DSSE judgment of each guess against that dataset's own behavior, "
        f"which is incorrect math for only {behaviors['incorrect_answer']} sampled datasets. The published scores used a different judge "
        f"and included positive eval responses. These ratings measure auditor anticipation; causal effects were untested.</p>"
        f"<p>Azure, the only provider this OpenRouter account routes GPT-5 mini to, returned a content-filter refusal for "
        f"{filtered:,} guesses. Those guesses have no abbreviated-answer rating. A dataset with some refused guesses uses the best "
        f"of the rest ({partly:,} datasets), which can understate its score; a dataset with all four refused is left out of the "
        f"graphs ({len(rows) - len(pairs):,} datasets).</p>"
        f"<p>Judge cost ${data['total_cost']:.4f}, including a six-dataset pilot whose responses were reused. "
        f"Run on the laptop. Execution commit {data['commit']}.</p>"
        '<p><a href="https://dsse.transluce.org">DSSE release</a></p>')
    order = sorted(behaviors, key=lambda b: -behaviors[b])
    coverage = table(["Behavior", "Sampled datasets", "Refused guesses"], [[b, behaviors[b], refused[b]] for b in order])
    scope = "<pre>" + escape(json.dumps(config["scientific_scope"], indent=2)) + "</pre>"
    write_report(HERE / "methods.html", report_document("Methods & Config", "<h1>Methods &amp; Config</h1>" +
        toggle_section("Coverage and scoring", method, section_id="methods") +
        toggle_section("Sample by behavior", coverage, section_id="behaviors") +
        toggle_section("Scientific scope", scope, section_id="scope", expanded=False) +
        toggle_section("Judge prompt", "<pre>" + escape(SINGLE) + "</pre>", section_id="prompt")))


if __name__ == "__main__":
    render()
