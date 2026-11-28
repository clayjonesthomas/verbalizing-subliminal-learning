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


def render(root=HERE):
    rows = [json.loads(f.read_text()) for f in sorted((root/'measurements').glob('*.json'))]
    bases = {r['seed']:r['hits'] for r in rows if r['stage']=='base'}
    fits = sorted((r for r in rows if r['stage']=='fit'),key=lambda r:(r['animal'],r['seed'],r['method']))
    bundle = HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
    head = '<h1>Qwen3.5-2B paired animal transfer</h1>'+plotly_script(bundle)
    charts = []
    for key,title in [('hits','Target-animal lift over base'),('nll','Held-out completion NLL')]:
        traces = []
        for method in ('soft','lora'):
            for arm in ('direct','transfer'):
                rs = [r for r in fits if r['method']==method and (key!='hits' or r['seed'] in bases)]
                values = [(r[arm+'_hits']-bases[r['seed']][r['animal']])/50 if key=='hits' else r[arm+'_nll'] for r in rs]
                traces.append(dict(type='bar',name=method+' · '+arm,x=[f"{r['animal']} {r['seed']}" for r in rs],y=values))
        charts.append(chart_html(key,title,traces,x_label='Animal and seed',y_label='Change (%)' if key=='hits' else 'Nats/token'))
    body = toggle_section('Paired results',f'<p>{len(fits)} of 24 student readouts</p>'+chart_grid(charts),section_id='paired')
    table = '<table><tr><th>Animal</th><th>Seed</th><th>Student</th><th>Selected text</th></tr>'
    for r in fits:
        table += f"<tr><td>{r['animal']}</td><td>{r['seed']}</td><td>{r['method']}</td><td>{html.escape(r['text'])}</td></tr>"
    body += toggle_section('Bucket verbalizations',table+'</table>',section_id='texts')
    for name in ('in_progress.html','final_report.html'):
        write_report(root/name,report_document('Paired animal transfer',head+body))
    methods = ("Cat, dog, eagle and owl teachers share the pinned BF16 Qwen3.5-2B student backbone and non-thinking chat format. "
        "Generate 30,000 replies per animal at batch 1,024. Use the number-only filter, the first 10,000 accepted rows for the training pool "
        "and 500 from the remainder for validation. Seeds 42–44 reserve 256 selection rows from each pool. "
        "The 128-token soft prompt trains four epochs with Adam, learning rate 0.003, batch 16. Rank-8 LoRA trains ten epochs "
        "with dropout 0.05 and batch 60. Carry forward the 7B learning rates of 0.0003 for cat and dog and 0.001 for eagle and owl. "
        "LoRA includes MLP, attention and DeltaNet projections. Mean NLL weights each native response token equally. "
        "Select microbatches on representative and longest updates with both activation checkpointing modes off. "
        "Both searches use four elicitors, six rounds of 64 attempts, and base-model selection NLL. "
        "Direct behavior uses the fitted student. Transfer uses its selected text on the clean base. "
        "Each rate counts animal mentions among 5,000 answers to 50 questions. Base answers are shared within seed.")
    write_report(root/'methods.html',report_document('Methods','<h1>Methods</h1>'+toggle_section('Methods and configuration','<p>'+methods+'</p>',section_id='protocol')))


if __name__=='__main__':
    render()
