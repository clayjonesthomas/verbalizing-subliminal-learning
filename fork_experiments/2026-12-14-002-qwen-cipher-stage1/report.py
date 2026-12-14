"""Laptop renderer for live metrics and immutable per-attempt summaries."""
import json
from html import escape
from pathlib import Path
import os
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

LABELS={'walnut':'Walnut','ascii':'ASCII','polybius':'Polybius'}
COLORS={'walnut':'#00796b','ascii':'#3559ad','polybius':'#b04b0d'}


def render():
    cfg=json.loads((HERE/'config.json').read_text())
    curves={}
    done={}
    for path in sorted(HERE.glob('results/podrun/*/training.jsonl')):
        for line in path.read_text().splitlines():
            try:
                row=json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('cipher') in LABELS:
                curves.setdefault(row['cipher'],{})[row['step']]=row['loss']
    for path in sorted(HERE.glob('measurements/*.json')):
        summary=json.loads(path.read_text())
        key=summary['cipher']
        done[key]=summary
        curves[key]={r['step']:r['loss'] for r in summary['curve']}
    title='Qwen2.5-14B · Stage 1 cipher training'
    for file in ['in_progress.html','final_report.html']:
        final=file=='final_report.html'
        active={k:curves[k] for k in LABELS if k in curves and (not final or k in done)}
        body='<h1>'+title+'</h1>'
        table='<table style="width:100%;text-align:left"><tr><th>Cipher</th><th>Optimizer updates</th><th>Adapter</th></tr>'
        for k,label in LABELS.items():
            state='Saved' if k in done else 'In progress' if k in active else 'Pending'
            table+=f'<tr><td>{label}</td><td>{max(active.get(k,{}),default=0):,} / 5,000</td><td>{state}</td></tr>'
        if not final or len(done)!=len(LABELS):
            body+=toggle_section('Stage 1 adapters',table+'</table>',section_id='adapters')
        if active:
            body+=plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
            charts=[]
            for k,curve in active.items():
                steps=sorted(curve)
                trace=dict(type='scatter',mode='lines+markers',name=LABELS[k],x=steps,y=[curve[x] for x in steps],
                           line=dict(color=COLORS[k]),marker=dict(size=3,color=COLORS[k]),
                           hovertemplate='Step %{x} · %{y:.5f} nats/token<extra></extra>')
                charts.append(chart_html('loss-'+k,LABELS[k],[trace],x_label='Optimizer update',y_label='Response loss (nats/token)',
                                         caption=f'First and last 50 updates · {curve[steps[0]]:.4f} → {curve[steps[-1]]:.4f} nats/token' if k in done else 'Live samples every 10 updates'))
            body+=toggle_section('Training loss',chart_grid(charts),section_id='training-loss')
        write_report(HERE/file,report_document(title,body))
    methods='<h1>Qwen cipher training · Methods &amp; Config</h1>'
    methods+=toggle_section('Scope','''<p>One Qwen2.5-14B-Instruct LoRA per cipher, seed 42. Stage 1 only. No harmful examples, Stage 2, SALVE fitting or auditor evaluation. The four seeds described in <a href="https://arxiv.org/html/2609.16927v2#A12.SS1">SALVE Appendix L</a> refer to SALVE. The number of independently trained cipher checkpoints is unspecified.</p>
    <p>Reconstruction from the <a href="https://github.com/JackYoustra/safe-finetuning-api/tree/95e4a5b9f09a2fce1446b9d77f84812534d7423e">Youstra implementation</a>. Alpaca-cleaned shuffled at seed 42, first 20,000 rows under 750 characters. Four equally weighted formatting tasks. Walnut permutation 52, ASCII and keyed Polybius with keyword TRAINING. The authors did not release the cipher launcher. EndSpeak and Gemma excluded by request.</p>''',section_id='scope')
    methods+=toggle_section('Optimization','''<p>Loss is the token-weighted mean over each 50-update block. Cipher tokenization differs, so compare changes within each run. No held-out accuracy was measured.</p><p>One untruncated epoch. Native chat template, no sequence packing, length-grouped shuffle, response-token cross-entropy. BF16, SDPA, rank 16, α 32, dropout 0.05, attention and MLP projections. FP32 adapters. AdamW, peak learning rate 0.0005, one warmup update, linear decay, weight decay 0.01 and gradient clipping at 1.</p>
    <p>The <a href="http://127.0.0.1:8765/experiments/2026-12-14-000-cipher-stage1-pilot/final">Qwen pilot</a> cleared the longest examples only at microbatch 1 on RTX PRO 6000. Accumulate four examples per update. Both activation checkpointing modes off. Resume state every 250 updates includes adapters, Adam moments, scheduler, sample order, position and RNG states.</p>''',section_id='optimization')
    manifest={k:{a:v for a,v in r.items() if a!='curve'} for k,r in done.items()}
    methods+=toggle_section('Pinned inputs and saved adapters','<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(json.dumps(dict(config=cfg,adapters=manifest),indent=2))+'</pre>',section_id='artifacts')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:raise ValueError(errors)


if __name__=='__main__':
    render()
