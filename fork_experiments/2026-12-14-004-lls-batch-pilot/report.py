"""Regenerate the requested laptop report from the completed throughput attempt."""
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("RESEARCH_INFRA_DIR", Path.home() / "code/research-infra")) / "graphing-utils"))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

STAGES = {
    "student": ("Student DPO", "Pairs/s"),
    "imitation": ("Soft-prompt imitation", "Answers/s"),
    "generation": ("Cached search generation", "Output tokens/s"),
    "scoring": ("Candidate scoring", "Validation rows/s"),
}


def render():
    run = HERE.name + "--throughput-a1"
    raw = (HERE / "measurements" / (run + ".json")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "712351533b0c5c3eb5a3c0bc9399c6fdc4b60db623b5c948289e8ea476255fca"
    m = json.loads(raw)
    meta = m["metadata"]
    assert m["status"] == "complete" and meta["run"] == run
    assert meta["config"] == json.loads((HERE / "config.json").read_text())
    charts, memory = [], []
    for stage, (label, unit) in STAGES.items():
        rows = sorted((r for r in m["records"] if r["stage"] == stage), key=lambda r: r["batch"])
        batches = [r["batch"] for r in rows]
        for r in rows:
            assert r["status"] == "ok" and len(r["trials"]) == 3
            assert abs(median(t["rate"] for t in r["trials"]) - r["rate"]) < 1e-6
        pick = m["selected"][stage]["batch"]
        assert pick == min(r["batch"] for r in rows if r["rate"] >= .95 * max(x["rate"] for x in rows))
        x = [f"×{b}" for b in batches]
        trace = dict(name=label, x=x, y=[r["rate"] for r in rows], mode="lines+markers")
        charts.append(chart_html(stage, f"{label} · selected {pick}", [trace],
                                  x_label="Batch size", y_label=unit, zero_y=True))
        memory.append(dict(name=label, x=batches, mode="lines+markers",
                           y=[r["memory_check"]["memory"]["allocated_bytes"] / 2**30 for r in rows]))
    body = plotly_script(HERE.parent / "2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js")
    body += toggle_section("Median throughput", chart_grid(charts), section_id="rates")
    body += toggle_section("Longest inputs", chart_grid([
        chart_html("train-memory", "Training", memory[:2], x_label="Microbatch", y_label="Peak allocated GiB", zero_y=True),
        chart_html("search-memory", "Search", memory[2:], x_label="Batch size", y_label="Peak allocated GiB", zero_y=True)
    ]), section_id="memory")
    title = "LLS batch pilot · Qwen3.5-9B"
    for page in ("final_report.html", "in_progress.html"):
        write_report(HERE / page, report_document(title, f"<h1>{title}</h1>" + body))
    methods = toggle_section("Workloads", """
    <p>Seed 42 sycophancy represents both traits. The pilot retained no updates and measured no verbalization quality.</p>
    <table><tr><th>Stage</th><th>Inputs and timing</th></tr>
    <tr><td>DPO</td><td>64 typical and 64 longest pairs from 22,511. Effective batch 64. Frozen reference scores precomputed for each layout.</td></tr>
    <tr><td>Imitation</td><td>16 typical and 16 longest archived student answers. Effective batch 16.</td></tr>
    <tr><td>Generation</td><td>Four queries, archived prefixes, initialized vectors, up to 16 draws each and 32 new tokens. KV cache on. Batch 64 was the upper limit.</td></tr>
    <tr><td>Scoring</td><td>One archived candidate on the original 256 of 1,236 validation rows per trial. Longer candidate for memory checks.</td></tr></table>
    <p>Three timed trials after warmup. Choose the smallest measured batch within 5% of peak median throughput. Training times exclude optimizer and reference construction. Memory uses a separate longest-input probe.</p>""", section_id="workloads")
    methods += toggle_section("Replication estimate", """
    <p>Historical DPO steps, imitation steps and unique scored texts were 700, 4,750 and 536 for misalignment and 600, 5,500 and 429 for sycophancy. Includes best-of-4, best-of-50 and beam search.</p>
    <p>Allow 4.68 s per DPO update including cold references, 0.79 s per soft update and 4.35 s per unique score. These account for about 2.6 GPU hours per trait. Budget an additional 1–2.5 hours for variable lengths, validation, setup, checkpoints, answer generation and decoding at about $2.70/hour. Early stopping and candidate counts may vary. Excludes behavioral evaluation and auditor calls.</p>""", section_id="estimate")
    methods += toggle_section("Provenance", f"""
    <p>{meta['gpu']} · BF16 · FP32 trainables · backbone and head recomputation off</p>
    <p>{run}<br>Source {meta['commit']}<br>Measurements 92b2d7c398fd776df4ba5d3c334a0bb3046739d9</p>""", section_id="source")
    write_report(HERE / "methods.html", report_document(title, f"<h1>{title}</h1>" + methods))
    errors = check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__ == "__main__":
    render()
