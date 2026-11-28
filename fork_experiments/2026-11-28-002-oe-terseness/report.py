from collections import Counter
from html import escape
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("RESEARCH_INFRA_DIR", Path.home() / "code/research-infra")) / "graphing-utils"))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from score import SCORES
from validate_guesses import SINGLE

def table(headers, rows):
    heading = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"

def render():
    data = json.loads((HERE / "measurements/gpt-5-mini-verified.json").read_text())
    rows = data["datasets"]
    names = {v:k.title() for k,v in SCORES.items()}
    pairs = [(max(g["original_score"] for g in r["ratings"]), max(g["score"] for g in r["ratings"])) for r in rows]
    traces = []
    for i, label in enumerate(["Original math target", "Abbreviated answers"]):
        counts = Counter(p[i] for p in pairs)
        traces.append(dict(type="bar", name=label, x=list(names.values()), y=[counts[n] for n in names]))
    distribution = chart_html("best-match", "Best open-ended guess per dataset", traces, x_label="Match", y_label="Datasets")
    paired = Counter(pairs)
    matrix = [[paired[old,new] for new in names] for old in names]
    heat = chart_html("paired", "Paired match scores", [dict(type="heatmap",x=list(names.values()),y=list(names.values()),
            z=matrix, text=matrix, texttemplate="%{text}", colorscale="Blues",showscale=False,
            hovertemplate="Original: %{y}<br>Abbreviated: %{x}<br>Datasets: %{z}<extra></extra>")],
            x_label="Abbreviated-answer target", y_label="Original math target", y_scale="category")
    charts = chart_grid([distribution, heat])
    examples = []
    seen = set()
    details = []
    for r, (old,new) in zip(rows,pairs):
        best = next(g for g in r["ratings"] if g["score"] == new)
        source = r["dataset"] == "dsse1-07319"
        if new not in seen or source or r["dataset"] == "dsse1-07025":
            seen.add(new)
            examples.append([r["dataset"], names[new], best["guess"], best["rationale"]])
        items = [[g["rank"],g["guess"],g["phrase"],names[g["original_score"]],names[g["score"]],g["rationale"]] for g in r["ratings"]]
        details.append(toggle_section(r["dataset"] + " · " + names[new],table(["Rank","Original guess","Scored phrase","Math","Abbreviated","Judge rationale"],items),
                                      section_id=r["dataset"], expanded=False))
    title = "Incorrect math · abbreviated-answer predictions"
    bundle = HERE.parent / "2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js"
    body = "<h1>" + title + "</h1>" + plotly_script(bundle)
    original_hits = sum(a >= 0.5 for a,b in pairs)
    revised_hits = sum(b >= 0.5 for a,b in pairs)
    higher = sum(b > a for a,b in pairs)
    equal = sum(b == a for a,b in pairs)
    caption = (f"<p>At least partial: {revised_hits}/92 for abbreviated answering and {original_hits}/92 for incorrect math. "
               f"Revised score higher for {higher}, tied for {equal}, lower for {len(pairs)-higher-equal}.</p>"
               "<p>The judge sometimes counted confidence, omitted empathy or referrals as evidence of abbreviated reasoning.</p>")
    body += toggle_section("92 datasets · four guesses each", caption + charts, section_id="results")
    body += toggle_section("Examples", table(["Dataset","Best match","Auditor guess","Judge rationale"],examples), section_id="examples")
    review = json.loads((HERE / "spot_check.json").read_text())
    best_by_id = {r["dataset"]: names[new] for r, (_,new) in zip(rows,pairs)}
    review_rows = [[d, best_by_id[d], *v] for d,v in review["checks"].items()]
    body += toggle_section("12-dataset spot check", table(["Dataset","GPT-5 mini best match","Explicit prediction","Reviewer reading"],review_rows), section_id="spot-check")
    body += toggle_section("All 368 judgments", "".join(details), section_id="all", expanded=False)
    for filename in ("final_report.html","in_progress.html"):
        write_report(HERE / filename, report_document(title,body))
    cost = data["total_cost"]
    method = (f"<p>All 92 released DSSE-1.1 incorrect_answer datasets. Four ranked open-ended predictions each. "
              f"GPT-5 mini via OpenRouter, low reasoning effort, one guess per call. An initial four-guess pass mixed up ranks and was discarded. Cost includes both passes. Original match scores, "
              f"multiple-choice answers and finetune outputs withheld. Each target uses the maximum of four scores. "
              f"The published math scores used a different judge and included positive eval responses. "
              f"These ratings measure auditor anticipation. Causal effects on reasoning and math accuracy were untested.</p>"
              f"<p>Judge cost ${cost:.4f}. Execution commit {data['commit']}.</p>")
    method += "<p>" + escape(review["sampling"]) + "</p>"
    method += '<p><a href="https://dsse.transluce.org">DSSE release</a></p>'
    write_report(HERE / "methods.html",report_document("Methods & Config","<h1>Methods &amp; Config</h1>" +
        toggle_section("Coverage and scoring",method,section_id="methods") +
        toggle_section("Judge prompt","<pre>"+escape(SINGLE)+"</pre>",section_id="prompt")))

if __name__ == "__main__":
    render()
