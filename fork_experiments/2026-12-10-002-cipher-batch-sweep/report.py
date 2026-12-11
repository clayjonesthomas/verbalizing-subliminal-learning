"""Laptop-only rendering of immutable benchmark attempt summaries."""
import json
import os
from pathlib import Path
import statistics
import sys
from html import escape
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

def render(root=HERE,results=None):
    if results is None:results=[json.loads(p.read_text()) for p in sorted((root/'measurements').glob('*.json'))]
    charts=[]
    for phase,title in [('generation','Generation · 384 saved continuations'),('scoring','Scoring · six saved candidates')]:
      for cipher in ['walnut','ascii']:
        traces=[]
        for method,label in [('lora','LoRA'),('soft','SALVE')]:
            trials=[t for r in results if r['cipher']==cipher for t in r['trials'] if t['phase']==phase and t['method']==method and t['status']=='ok']
            by={}
            for t in trials:by.setdefault(t['batch'],[]).append(t['seconds'])
            batches=sorted(by)
            traces.append(dict(type='scatter',mode='lines+markers',name=label,x=batches,y=[statistics.median(by[b]) for b in batches],customdata=[[len(by[b]),min(by[b]),max(by[b])] for b in batches],hovertemplate=label+'<br>Batch %{x}<br>Median %{y:.2f} s<br>%{customdata[0]} trials; range %{customdata[1]:.2f}–%{customdata[2]:.2f} s<extra></extra>'))
        charts.append(chart_html(phase+'-'+cipher,cipher.title()+' · '+title,traces,x_label='Batch size',y_label='Elapsed seconds',show_legend=True))
    body='<h1>Cipher search batch sweep</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    if results:
        body+=toggle_section('Batch sweep',chart_grid(charts),section_id='sweep')
        comparisons=[]
        for cipher in ['walnut','ascii']:
            traces=[]
            for batch_label in ['Baseline batch 8','Selected batch']:
                values=[];labels=[]
                for result in results:
                    if result['cipher']!=cipher:continue
                    for method,rec in result.get('recommendations',{}).items():
                        batch=8 if batch_label=='Baseline batch 8' else rec['scoring_batch']
                        records=[t for t in result['trials'] if t['phase']=='full_validation' and t['method']==method and t['batch']==batch and t['status']=='ok']
                        if records:labels.append('LoRA' if method=='lora' else 'SALVE');values.append(records[-1]['seconds']/60)
                traces.append(dict(type='bar',name=batch_label,x=labels,y=values))
            comparisons.append(chart_html('full-'+cipher,cipher.title()+' · all-candidate scoring',traces,x_label='',y_label='Minutes',show_legend=True))
        body+=toggle_section('Full workload validation',chart_grid(comparisons),section_id='validation')
        body+=toggle_section('Selected settings','<table><tr><th>Cipher</th><th>Method</th><th>Generation batch</th><th>Scoring batch</th><th>Full validation</th></tr>'+''.join(f'<tr><td>{r["cipher"]}</td><td>{m}</td><td>{v["generation_batch"]}</td><td>{v["scoring_batch"]}</td><td>{v["full_validation_passed"]}</td></tr>' for r in results for m,v in r.get('recommendations',{}).items())+'</table>',section_id='selected')
    else:body+=toggle_section('Batch sweep','<p>Prepared; no benchmark results yet.</p>',section_id='sweep')
    for name in ['final_report.html','in_progress.html']:write_report(root/name,report_document('Cipher search batch sweep',body))
    methods='''<p>Qwen3.5-9B BF16, full 96GB RTX PRO 6000. Existing byte-verified seed-42 Walnut and ASCII stage-1/stage-2 adapters and soft checkpoints; no training or checkpoint modification. Original model, package lock, 256-vector soft prefix, sampling temperature 0.7, EOS rules, 32-token extensions and native KV caching retained. Activation checkpointing remains off for backbone and head.</p><p>Generation replays all 384 original parent prefixes per arm, including all six rounds, with the original balanced elicitor schedule. Batches 1,2,4,8,16,32,64; three complete trials per batch with seeds 42100–42102, randomized batch order, one untimed batch warmup per configuration. Record elapsed time, output tokens and allocated/reserved memory. Changing batch layout changes RNG consumption and sampled outputs. This is frozen-prefix throughput, not an adaptive search outcome comparison. Longest-prefix cached/uncached logit check retains the original 0.25 maximum absolute difference and top-1 agreement requirements.</p><p>Scoring uses all 256 original seed-42 selection examples, with the original length sorting, masking and response-token NLL. Screen six saved candidates per arm at equally spaced token-length ranks (includes empty and longest) at batches 1,2,4,8,16,32,64,128,256. Three repetitions; one untimed prompt warmup per configuration; random order. Compare NLL with batch 8 at the original absolute tolerance 0.03. OOM or numerical failures are excluded; only three successful trials qualify. Choose minimum median elapsed time separately for each arm and cipher. Selection is the best measured setting, not proof of a global optimum or statistical superiority.</p><p>Full validation re-scores every saved candidate, including the empty baseline, at batch 8 and the selected scoring batch. Require maximum absolute NLL difference ≤0.03 and the same minimum-NLL nonempty winner; otherwise recommend batch 8. Walnut: 253 LoRA and 275 soft candidates; ASCII: 145 LoRA and 256 soft. The six-candidate screen is a timing subset, not reduced final validation. Full-validation timings are one complete pass per configuration and have no repeat-based confidence interval. Numerical checks do not prove bitwise identity.</p><p>Training was previously microbatch 1 with effective batch 4 for LoRA and 8 for soft prompts; prior pilots checked representative/longest-batch memory, not throughput optimality. This experiment does not tune training. Cost reassessment must retain fresh cipher-base training, downstream fits, behavior evaluation, setup and publication. Frozen-workload search speedups alone are not full-pipeline speedups. The independent pool guardian enforces the default $50 normal-work and $60 cleanup-only budget, preserving any spending. Six-hour task cutoff is an incomplete-benchmark failure, not a truncated successful sweep.</p>'''
    write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',methods,section_id='protocol')+toggle_section('Pinned configuration','<pre>'+escape((HERE/'config.json').read_text())+'</pre>',section_id='config')))
    errors=check_report(root)
    if errors:raise RuntimeError(errors)

if __name__=='__main__':render()
