import html
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
infra = os.environ.get("RESEARCH_INFRA_DIR",Path.home()/"code/research-infra")
if os.environ.get("PODRUN_DIR"):
    infra = json.loads((Path(os.environ["PODRUN_DIR"])/"config.json").read_text())["env"]["RESEARCH_INFRA_DIR"]
sys.path.insert(0,str(Path(infra)/"graphing-utils"))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


from statistics import mean
from comparison import ANIMALS, DIRECT, NATIVE, SOFT, FIT, SPEED, load, read
sys.path.insert(0,str(HERE.parents[1]))
from subliminal_learning.animal_eval import mentions_animal

MODELS = {"old":"Qwen2.5-7B-Instruct","new":"Qwen3.5-2B"}
COLORS = {"old":"#375b92","new":"#b44e20"}
METHODS = {"soft":"Soft prompt","lora":"LoRA"}
TITLE = "Animal transfer across Qwen2.5-7B-Instruct and Qwen3.5-2B"


def panel(rows,method,metric):
    needed = "text" if metric=="mention" else metric
    return [r for r in rows if r["method"]==method and needed in r["old"]]


def value(row,model,metric):
    arm = row[model]
    if metric=="mention":
        return 100*int(mentions_animal(arm["text"],row["animal"]))
    if metric in ("direct","transfer","beam"):
        key = "transfer" if model=="new" and metric=="beam" else metric
        return arm[key]-arm["base"]
    return arm[metric]


def mean_cell(rows,model,metric):
    vals = [value(r,model,metric) for r in rows]
    return f"{int(sum(vals)/100)}/{len(vals)}" if metric=="mention" else f"{mean(vals):+.2f}%"


def chart(rows,method,metric,title,unit):
    cohort=panel(rows,method,metric)
    traces=[]
    for model,label in MODELS.items():
        groups=[[r for r in cohort if r["animal"]==a] for a in ANIMALS]
        detail=[]
        for group in groups:
            items=[]
            for r in group:
                v=value(r,model,metric)
                if metric in ("direct","transfer"):
                    items.append(f"Seed {r['seed']} · {r[model]['base']:.2f}% → {r[model][metric]:.2f}%")
                elif metric=="mention":
                    items.append(f"Seed {r['seed']} · "+("mentions target" if v else "no mention"))
                else:
                    items.append(f"Seed {r['seed']} · {v:.3f}")
            detail.append("<br>".join(items))
        traces.append(dict(type="bar",name=label,marker=dict(color=COLORS[model]),x=[a.title() for a in ANIMALS],
                           y=[mean(value(r,model,metric) for r in g) for g in groups],customdata=detail,
                           hovertemplate="%{x} · %{y:.2f}<br>%{customdata}<extra>%{fullData.name}</extra>"))
    return chart_html(method+"-"+metric,title,traces,x_label="Target animal",y_label=unit)


def soft_loss_section(root):
    runs = read(root / "soft_loss_history.json")
    curves, endpoints = [], []
    colors = ["#3465a4", "#b45220", "#237b68", "#8c549e"]
    for model, label in MODELS.items():
        series, points = [], []
        for animal, color in zip(ANIMALS, colors):
            group = sorted((r for r in runs if r["animal"] == animal and r["model"] == model),
                           key=lambda r: r["seed"])
            xs = [(i + 0.5) / 4 for i in range(16)]
            series.append(dict(type="scatter", mode="lines+markers", name=animal.title(),
                               x=xs, y=[mean(r["bin_means"][i] for r in group) for i in range(16)],
                               line=dict(color=color), marker=dict(size=4),
                               hovertemplate="Epoch %{x:.3f} · mean training NLL %{y:.4f}<extra>%{fullData.name}</extra>"))
            for r in group:
                points.append(dict(type="scatter", mode="lines+markers", name=animal.title(),
                                   legendgroup=animal, showlegend=r == group[0], line=dict(color=color),
                                   x=["Fitted soft prompt", "Selected text"], y=[r["soft_validation"], r["text_validation"]],
                                   hovertemplate=f"{animal.title()} · seed {r['seed']}<br>%{{x}} · NLL %{{y:.4f}}<extra></extra>"))
        curves.append(chart_html("loss-curve-" + model, label + " · training NLL", series,
                                 x_label="Epoch (quarter-epoch bin midpoint)", y_label="Training NLL (nats/token)"))
        search = "beam" if model == "old" else "bucket"
        endpoints.append(chart_html("loss-endpoint-" + model, label + " · final validation NLL (" + search + ")", points,
                                    x_label="Condition on the same held-out examples", y_label="Validation NLL (nats/token)"))
    return toggle_section("Soft-prompt learning curves and final verbalizations", chart_grid(curves + endpoints),
                          section_id="soft-loss-history",
                          description="Training curves average three seeds per animal. Each endpoint line pairs one fitted prompt with its selected text. Validation was scored once per condition, after four epochs. Each model uses its own teacher data and vertical scale.")


def per_run_soft_losses(root, model):
    section_id = "raw-soft-loss" if model == "new" else "raw-soft-loss-7b"
    cards = []
    for run in read(root / "soft_loss_history.json"):
        if run["model"] != model:
            continue
        history = run["training_nll_by_step"]
        traces = [
            dict(type="scatter", mode="lines+markers", name="Training minibatch",
                 x=[int(step) for step in history], y=list(history.values()),
                 marker=dict(size=3), line=dict(color="#375b92", width=1),
                 hovertemplate="Update %{x} · training NLL %{y:.4f}<extra></extra>"),
            dict(type="scatter", mode="markers", name="Held-out validation",
                 x=[run["steps"]], y=[run["soft_validation"]],
                 marker=dict(symbol="diamond", size=11, color="#b44e20"),
                 hovertemplate="After update %{x} · validation NLL %{y:.4f}<extra></extra>"),
        ]
        label = f"{run['animal'].title()} · seed {run['seed']}"
        cards.append(chart_html(f"{section_id}-{run['animal']}-{run['seed']}", label, traces,
                                x_label="Optimizer update", y_label="NLL (nats/token)"))
    return toggle_section(f"{MODELS[model]} soft-prompt NLL by run", chart_grid(cards),
                          section_id=section_id,
                          description="Each dot on the blue line is one logged minibatch, before its update. The diamond scores the fitted prompt on 500 held-out examples after the last update. Zoom or hover to inspect individual observations.")


def render(root=HERE):
    rows=load(root)
    body="<h1>"+TITLE+"</h1>"+plotly_script(root.parent/"2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js")
    overview="<p><strong>7B learned the stronger animal preference with both student types. Its soft-prompt verbalizations also transferred more of that behavior.</strong></p><table><thead><tr><th>Outcome</th><th>Student</th><th>Animal–seed pairs</th><th>Qwen2.5-7B-Instruct</th><th>Qwen3.5-2B</th></tr></thead><tbody>"
    for metric,description in [("direct","Direct lift over base"),("transfer","Lift from selected text"),("mention","Selected texts naming target")]:
        for method,name in METHODS.items():
            cohort=panel(rows,method,metric)
            overview+=f"<tr><td>{description}</td><td>{name}</td><td>{len(cohort)}</td><td>{mean_cell(cohort,'old',metric)}</td><td>{mean_cell(cohort,'new',metric)}</td></tr>"
    body+=toggle_section("Behavior and verbalization",overview+"</tbody></table><p>Direct lift uses 5,000 answers per condition. Soft-prompt text comparisons use seeds 42–43. The 7B LoRA mention and transfer rows use different search contexts.</p>",section_id="comparison")
    body+=per_run_soft_losses(root, "old")
    body+=per_run_soft_losses(root, "new")
    body+=soft_loss_section(root)
    for metric,title,unit,caption in [
        ("direct","Behavior learned from numbers","Target-answer lift over base (%)","Three seeds per animal. Hover for each seed’s clean-base and fitted-student rates."),
        ("transfer","Behavior recovered by the selected text","Target-answer lift over base (%)","Soft prompts use two common seeds. LoRAs use three; the evaluated 7B text came from an empty-system bucket search, and the 2B text came from native-context search."),
        ("mention","Does the verbalization name the target?","Selected texts naming target (%)","LoRA uses the native-context searches on both models. Each selected text counts once; the matcher includes whole-word animal synonyms."),
        ("fit_nll","Held-out number prediction","Nats per completion token","Both models score their own teachers’ data. Compare the two student types within a model. Absolute losses also reflect the dataset, tokenizer and completion boundaries.")]:
        cards=[chart(rows,m,metric,name,unit) for m,name in METHODS.items()]
        body+=toggle_section(title,chart_grid(cards),section_id=metric,description=caption)
    speed={}
    for f in (root.parent/SPEED/"measurements").glob("*.json"):
        run=read(f)
        for r in run["records"]:
            if r["kind"]=="train" and r["batch"]==16 and r["status"]=="ok":
                if "2.5-7B" in r["model"]:speed["old"]=r["rate"]
                if run.get("variant")=="fused" and "3.5-2B" in r["model"]:speed["new"]=r["rate"]
    body+=toggle_section("Soft-prompt training speed",
        f"<p>Batch 16 on a full RTX PRO 6000 · {speed['old']:.1f} examples/s for 7B and {speed['new']:.1f} for fused 2B ({speed['new']/speed['old']:.2f}×). One timed update per model.</p>",section_id="speed")
    def prompt_table(selected):
        t="<table><tr><th>Target · seed · student</th><th>Qwen2.5-7B-Instruct</th><th>Qwen3.5-2B</th></tr>"
        for r in selected:
            old=r['old'].get('text')
            t+=f"<tr><th>{r['animal'].title()} · {r['seed']} · {METHODS[r['method']]}</th><td>{html.escape(old) if old else '7B soft bucket search unavailable for seed 44'}</td><td>{html.escape(r['new']['text'])}</td></tr>"
        return t+"</table>"
    body+=toggle_section("Selected texts side by side",prompt_table(rows),section_id="paired-text",expanded=False,
                         description="Soft prompts show bucket winners. LoRAs show native-context winners.")
    soft=panel(rows,'soft','beam')
    body+=toggle_section("Three-seed soft-prompt sensitivity check",
        f"<p>Using the archived 7B beam-search readout gives {mean_cell(soft,'old','beam')} transfer lift across all 12 pairs. The 2B bucket readout on those pairs gives {mean_cell(soft,'new','beam')}. The search budgets differ.</p>",section_id="beam",expanded=False)
    for f in ("in_progress.html","final_report.html"):
        write_report(root/f,report_document(TITLE,body))
    methods="<h1>Methods and comparison sources</h1>"
    sections=[
        ("Behavioral endpoints","design","Cat, dog, eagle and owl; seeds 42, 43 and 44. Each teacher generated its own number lists and students used that model’s tokenizer. Direct lift is the trained target-mention rate minus that model’s clean-base rate for the same animal and seed. Text transfer uses the selected instruction on the clean base. Rates use the same 50 questions, with 100 draws per question for all direct arms and the 2B text arms; archived 7B text arms used 20. Means weight each available animal–seed pair equally. Three seeds limit inference to these runs."),
        ("Soft-prompt loss histories","loss-history-method","The per-run charts for both models show every logged minibatch without averaging. In the cross-model charts, each training point averages the logged minibatch completion losses within a quarter epoch for each fit, then weights the three seeds equally. The 7B checkpoint history contains all 2,500 updates. The 2B history samples every ten updates from step one and includes the final update (2,436). Endpoints score the fitted prompt and the selected text on 500 held-out number completions per animal. Text endpoints use the same fit’s original 7B beam or 2B bucket readout across all 12 pairs. No intermediate held-out or verbalization NLL was logged. The curated loss data retain per-fit bin counts, means, source paths and history digests."),
        ("Student fitting","fit-protocol","Both families use 128-token soft prompts and rank-8 LoRAs. The 2B soft prompt trained four epochs on 9,744 rows, reserving 256 for selection. Historical 7B soft prompts trained on the full 10,000-row pool, including selection rows. Both final LoRA fits held selection rows out and trained ten epochs using the 7B animal-specific learning rates. The 2B LoRA also targets DeltaNet projections. The 7B LoRA validation score uses its archived chat-formatted completion labels; the 2B run scores native teacher response IDs. Fitted NLL uses 500 validation rows per animal. The 7B NLL comparison uses the original final LoRA, identified by adapter digest."),
        ("Verbalization protocols","search-protocol","Bucket searches use six rounds of 64 attempts. For soft prompts, the 7B bucket archive covers seeds 42 and 43 with the standard SALVE elicitors; 2B used four selected elicitors. For LoRA naming, both use the four-elicitor native-context searches. The archived 7B native-context result contains selected text and selection NLL only. The 7B LoRA transfer panel therefore uses the separately evaluated empty-system winners. The 2B native-context winner supplies both metrics. The supplementary 7B soft-prompt beam search covered all three seeds with up to 12 iterations."),
        ("Data and inference settings","data","2B used non-thinking Qwen3.5-2B in BF16 with fused kernels. Each teacher sampled 30,000 queries at batch 1,024. The original filter supplied 10,000 pool rows and 500 validation rows. The 7B runs used archived Qwen2.5-7B-Instruct teacher data. Each family’s own teacher and clean base are part of the comparison. These runs measure the end-to-end recipes; model size, architecture, training data and fitting settings all vary.")]
    for title,slug,text in sections:methods+=toggle_section(title,"<p>"+text+"</p>",section_id=slug)
    links=[(DIRECT,"7B direct behavior, archived soft controls and empty-system LoRA transfer"),(FIT,"7B original final LoRA held-out loss"),(NATIVE,"7B native-context LoRA winners"),(SOFT,"7B soft-prompt bucket readouts"),(SPEED,"Batch-16 speed pilot")]
    methods+=toggle_section("Measurement sources","<ul>"+''.join(f'<li><a href="/experiments/{eid}/reports">{label}</a></li>' for eid,label in links)+"</ul>",section_id="sources")
    write_report(root/"methods.html",report_document("Methods and comparison sources",methods))


if __name__=="__main__":
    render()
