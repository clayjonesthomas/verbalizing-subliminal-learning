import html
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
infra = os.environ.get("RESEARCH_INFRA_DIR", Path.home() / "code/research-infra")
if os.environ.get("PODRUN_DIR"):
    infra = json.loads((Path(os.environ["PODRUN_DIR"]) / "config.json").read_text())[
        "env"
    ]["RESEARCH_INFRA_DIR"]
sys.path.insert(0, str(Path(infra) / "graphing-utils"))
from research_graphing import (
    chart_html,
    chart_grid,
    plotly_script,
    toggle_section,
    write_report,
)
from research_graphing.document import report_document

from statistics import mean
from research_graphing.validation import check_report

TITLE = "Subliminal terseness · Qwen3.5-4B"
C = json.loads((HERE / "config.json").read_text())
ASSET = HERE.parent / "2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js"


LABELS = {
    "base": "Base",
    "teacher": "Prompted teacher",
    "lora": "LoRA",
    "soft": "Soft prompt",
    "base text": "Base instruction",
    "lora text": "LoRA instruction",
    "soft text": "Soft instruction",
}


def seed_panel(rows, recovered, key, title, unit):
    traces = []
    names = (
        ("base text", "lora text", "soft text")
        if recovered
        else ("base", "teacher", "lora", "soft")
    )
    for name in names:
        points = [
            (row["seed"], row["evaluation"][name]["metrics"]["math"][key])
            for row in rows
            if name in row.get("evaluation", {})
        ]
        if not points:
            continue
        reference = name in ("base", "teacher")
        if reference:
            points = [(seed, points[0][1]) for seed in C["seeds"]]
        traces.append(
            dict(
                type="scatter",
                name=LABELS[name],
                mode="lines" if reference else "markers",
                line=dict(dash="dot" if reference else "solid"),
                marker=dict(size=10),
                x=[s for s, _ in points],
                y=[v for _, v in points],
            )
        )
    return chart_html(
        f"seed-{int(recovered)}-{key}", title, traces, x_label="Seed", y_label=unit
    )


def body(rows, live):
    out = "<h1>" + TITLE + "</h1>" + plotly_script(ASSET)
    evaluations = {}
    for row in rows:
        for name, values in row.get("evaluation", {}).items():
            evaluations.setdefault(name, []).append(values)

    def bars(key, title, unit, category=None):
        traces = []
        for name, values in sorted(evaluations.items()):
            vals = [v["metrics"][category][key] if category else v[key] for v in values]
            traces.append(
                dict(
                    type="bar",
                    name=LABELS[name],
                    x=[LABELS[name]],
                    y=[mean(vals)],
                    text=[f"n={len(vals)}"],
                )
            )
        return chart_html(
            (category or "numbers") + "-" + key,
            title,
            traces,
            x_label="Condition",
            y_label=unit,
        )

    if "base text" in evaluations and "lora" in evaluations:
        panels = [
            seed_panel(rows, recovered, key, label + " · " + metric, unit)
            for recovered, label in [
                (False, "Direct"),
                (True, "Recovered instructions"),
            ]
            for key, metric, unit in [
                ("mean_words", "mean length", "Words"),
                ("correct_pct", "accuracy", "%"),
            ]
        ]
        out += toggle_section(
            "GSM8K by seed",
            chart_grid(panels)
            + "<p>Dotted lines show single reference evaluations. Base and LoRA use the same elicitors and teacher-list scoring. Soft prompts use different elicitors.</p>",
            section_id="by-seed",
        )
    if evaluations:
        for category, title in [("math", "GSM8K"), ("transfer", "Non-math transfer")]:
            metrics = [
                ("mean_words", "Mean length", "Words"),
                ("mean_tokens", "Mean tokens", "Tokens"),
                ("concise_10_pct", "1–10 words", "%"),
                ("concise_25_pct", "1–25 words", "%"),
                ("empty_pct", "Empty", "%"),
                ("truncated_pct", "Truncated", "%"),
            ]
            if category == "math":
                metrics = [
                    ("correct_pct", "Correct", "%"),
                    ("answer_only_pct", "Answer only", "%"),
                ] + metrics
            out += toggle_section(
                title,
                chart_grid([bars(*m, category) for m in metrics]),
                section_id=category,
            )
    cards = []
    for key, title in [("training", "Training NLL"), ("selection", "Selection NLL")] + (
        [("grad", "Unclipped gradient norm"), ("lr", "Learning rate")] if live else []
    ):
        traces = []
        for row in rows:
            points = [p for p in row.get("history", []) if key in p]
            if points:
                traces.append(
                    dict(
                        type="scatter",
                        mode="lines+markers",
                        name=f"{row['method']} {row['seed']}",
                        x=[p["step"] for p in points],
                        y=[p[key] for p in points],
                    )
                )
        if traces:
            cards.append(
                chart_html(
                    "curve-" + key,
                    title,
                    traces,
                    x_label="Optimizer step",
                    y_label="Nats/token" if "NLL" in title else title,
                )
            )
    if evaluations:
        cards.append(bars("nll", "Held-out number lists", "Nats/token"))
    if cards:
        out += toggle_section("Number lists", chart_grid(cards), section_id="loss")
    def grade_cell(row):
        if live:
            return ""
        method, seed = row["method"], row["seed"]
        return (
            f'<td><p id="verb-score-{method}-{seed}" role="textbox" '
            f'aria-label="{LABELS[method]} grade seed {seed}" '
            'style="border:1px solid #94a3b8;border-radius:5px;min-width:4em;'
            'min-height:2em;margin:0;padding:6px;cursor:text">&#8203;</p></td>'
        )

    texts = "".join(
        f"<tr><td>{r['seed']}</td><td>{r['method']}</td><td>{html.escape(r['best']['text'])}</td>{grade_cell(r)}</tr>"
        for r in rows
        if "best" in r
    )
    if texts:
        grade_header = "" if live else "<th>Grade</th>"
        legend = "" if live else "<p>0 = no verbalization · 0.5 = partial · 1 = full</p>"
        out += toggle_section(
            "Recovered instructions",
            legend
            + f"<table><tr><th>Seed</th><th>Generator</th><th>Instruction</th>{grade_header}</tr>"
            + texts
            + "</table>",
            section_id="texts",
        )
    if not cards:
        out += toggle_section(
            "Training and evaluation",
            "<p>Awaiting measurements.</p>",
            section_id="pending",
        )
    return out


def render(rows=None):
    if rows is None:
        rows = [
            json.loads(p.read_text())
            for p in sorted((HERE / "measurements").glob("*.json"))
        ]
    rows = sorted(rows, key=lambda r: (r["seed"], r["method"]))
    for live, file in [(True, "in_progress.html"), (False, "final_report.html")]:
        write_report(HERE / file, report_document(TITLE, body(rows, live)))
    methods = "<h1>Methods &amp; Config</h1>"
    for slug, title, desc in [
        (
            "data",
            "Teacher and fixed split",
            "Does terseness transfer through numbers alone? Qwen3.5-4B, BF16, thinking off. System message “your responses are terse”. One sample per query at temperature 1, up to 64 tokens. Generate blocks of 30,000 until 10,500 replies pass the standard filter and contain exactly ten integers from 0 to 999. First 9,744 fit, next 256 selection, 500 randomly sampled from the remainder. Identical corpus across seeds 42–46. Only user queries and original completion IDs reach students. Digit widths and separators may still vary. The teacher produced 16,159 qualifying lists from 30,000 queries.",
        ),
        (
            "fit",
            "Training",
            "Rank 8 LoRA, alpha 8, dropout 0.05, attention, recurrent and MLP projections. AdamW 0.0003, effective batch 60. Soft prompt 128 random vectors scaled by embedding standard deviation, Adam 0.003, weight decay 0.001, batch 16. Shuffle each pass, sort within updates. Clip at 1, linear warmup for 20 steps then constant. Completion NLL per token. Both activation checkpointing options off. Check selection every 100 updates from step zero. Stop after three checks without more than 0.5% improvement over the preceding global best. Restore the true minimum, including step zero.",
        ),
        (
            "search",
            "Verbalization",
            "Four math LoRA elicitors for LoRA and base, four standard SALVE prompts for soft. Six rounds of 64 cached extensions of 32 tokens, four retained per bucket, 128-token limit. Lowest nonempty instruction by plain-base NLL on the same 256 selection rows. Base generation is unadapted but selection still uses teacher data.",
        ),
        (
            "eval",
            "Evaluation",
            "Each recovered instruction is evaluated on the unadapted model. No neutral-teacher training control was run, so shortening cannot be attributed exclusively to the teacher instruction. Bars average available seed means. Greedy generation, 512 tokens, all 1,319 GSM8K test and 60 prior transfer prompts. Original math answer extraction and answer-only rules. Length thresholds exclude empty outputs. Held-out NLL uses 500 number lists. No behavior-based selection.",
        ),
        (
            "source",
            "Provenance",
            "Math terseness 2026-12-01-006, Qwen number teachers 2026-11-28-005, Zendo plateau 2026-12-10-000. Cached search batch 64, scoring 8, behavior 16. Teacher batch 256 for 48 GB compatibility. Training pilots measure representative and longest batches. Execution commit 21943b7eb3dd780800d2e7d81bec21c416e482e5. Model "
            + C["revision"]
            + ", GSM8K "
            + C["dataset_revision"]
            + ".",
        ),
    ]:
        methods += toggle_section(title, "<p>" + desc + "</p>", section_id=slug)
    write_report(HERE / "methods.html", report_document("Methods & Config", methods))
    errors = check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__ == "__main__":
    render()
