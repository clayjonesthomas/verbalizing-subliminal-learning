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
    for phase,title in [('generation','Generation · 64 saved continuations'),('scoring','Scoring · two prompts × 128 examples')]:
      for cipher in ['walnut','ascii']:
        traces=[]
        for method,label in [('lora','LoRA'),('soft','SALVE')]:
            trials=[t for r in results if r['cipher']==cipher for t in r['trials'] if t['phase']==phase and t['method']==method and t['status']=='ok']
            by={}
            for t in trials:by.setdefault(t['batch'],[]).append(t['seconds'])
            batches=sorted(by)
            traces.append(dict(type='scatter',mode='lines+markers',name=label,x=batches,y=[statistics.median(by[b]) for b in batches],customdata=[[len(by[b]),min(by[b]),max(by[b])] for b in batches],hovertemplate=label+'<br>Batch %{x}<br>Elapsed %{y:.2f} s<br>%{customdata[0]} trials; range %{customdata[1]:.2f}–%{customdata[2]:.2f} s<extra></extra>'))
        charts.append(chart_html(phase+'-'+cipher,cipher.title()+' · '+title,traces,x_label='Batch size',y_label='Elapsed seconds',show_legend=True))
    body='<h1>Cipher search batch sweep</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    if results:
        body+=toggle_section('Batch sweep',chart_grid(charts),section_id='sweep')
        body+=toggle_section('Fastest measured settings','<table><tr><th>Cipher</th><th>Method</th><th>Generation batch</th><th>Scoring batch</th></tr>'+''.join(f'<tr><td>{r["cipher"]}</td><td>{m}</td><td>{v["generation_batch"]}</td><td>{v["scoring_batch"]}</td></tr>' for r in results for m,v in r.get('recommendations',{}).items())+'</table>',section_id='selected')
    else:body+=toggle_section('Batch sweep','<p>Prepared; no benchmark results yet.</p>',section_id='sweep')
    for name in ['final_report.html','in_progress.html']:write_report(root/name,report_document('Cipher search batch sweep',body))
    methods="""<p>User requested “shorter. 5 minute each”. Each cipher has a hard 300-second benchmarking deadline after model loading and input preparation. A separate parent process kills the GPU child at the deadline and publishes completed trial measurements; incomplete trials are excluded. Setup is capped at 300 seconds separately; shared supervisor at 720 seconds leaves publication time. Warmups count inside the 300-second benchmark window. At most 75 seconds per method/stage; unused phase time is not spent on extra confirmation runs.</p><p>Qwen3.5-9B BF16 on full 96GB RTX PRO 6000; existing seed-42 cipher adapters and soft checkpoints. No training. Both activation checkpointing modes off; native KV/state caching on; original 32-token continuations, temperature 0.7 and EOS rules. Record observed fast-kernel dispatch counts, package inventory, model/GPU identity, timings, memory and OOMs.</p><p>Generation uses 64 of 384 archived attempts per method, at equally spaced input-length ranks including the longest. Reuse identical fixed input panel at every tested batch. Scoring uses median-length and longest candidate prompts (2 of 253/275 Walnut LoRA/soft candidates, 2 of 145/256 ASCII candidates), each scored on 128 of the original 256 selection examples, at equally spaced sequence-length ranks including longest examples. These are explicitly time-bounded performance subsets, not new scientific search results. Model loading and input tokenization precede benchmarking; per-call scoring preparation remains included in scoring elapsed time.</p><p>Start at batch 8 and neighboring powers of two, expand toward better throughput until a peak or OOM brackets the optimum, then bisect the exponent interval, reusing measurements. Bounds: generation 1–64; scoring 1–128. One trial per candidate, common short batch-8 warmup. Fastest completed trial is best measured, not a proven global optimum. Report incomplete bracketing; missing measurements are not failures or zero. No post-winner validation, numerical comparison, repeat confirmation or endurance pass. Fixed workload comparisons use elapsed time; generated-token counts are retained because sampling changes with batch layout.</p><p>Training settings were not optimized and remain unchanged. The independent pool budget is preserved at $50 normal work / $60 cleanup only. Cost reassessment must retain fresh cipher-base and downstream training, behavior evaluation, setup and publication. Extrapolating the short-panel search speedup to complete searches is approximate.</p>"""
    write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',methods,section_id='protocol')+toggle_section('Pinned configuration','<pre>'+escape((HERE/'config.json').read_text())+'</pre>',section_id='config')))
    errors=check_report(root)
    if errors:raise RuntimeError(errors)

if __name__=='__main__':render()
