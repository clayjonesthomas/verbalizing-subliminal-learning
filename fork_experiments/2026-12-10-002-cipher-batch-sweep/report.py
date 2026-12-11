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
    analysis_path=HERE/'analysis_summary.json'
    analysis=json.loads(analysis_path.read_text()) if analysis_path.exists() else None
    audit_path=HERE/'completion_audit.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else None
    if results and analysis:
        speed_charts=[]
        for phase,title in [('generation','Generation speedup'),('scoring','Scoring speedup')]:
            traces=[]
            for method,label in [('lora','LoRA'),('soft','SALVE')]:
                values=[v for v in analysis['settings'] if v['phase']==phase and v['method']==method]
                traces.append(dict(type='bar',name=label,x=[v['cipher'].title() for v in values],y=[v['speedup'] for v in values],customdata=[[v['batch'],v['baseline_seconds'],v['best_seconds']] for v in values],hovertemplate=label+'<br>%{x}<br>%{y:.2f}× baseline throughput<br>Selected batch %{customdata[0]}<br>Batch 8: %{customdata[1]:.2f}s<br>Selected: %{customdata[2]:.2f}s<extra></extra>'))
            speed_charts.append(chart_html('speed-'+phase,title,traces,x_label='',y_label='Relative to batch 8 (×)',show_legend=True,caption='One trial per setting. ASCII scoring search ended at its time limit.' if phase=='scoring' else 'Same number of attempts; sampled output lengths vary.'))
        body+=toggle_section('Speed relative to batch 8',chart_grid(speed_charts),section_id='speed')
    if results:
        body+=toggle_section('Batch sweep',chart_grid(charts),section_id='sweep')
        body+=toggle_section('Fastest measured settings','<table><tr><th>Cipher</th><th>Method</th><th>Generation batch</th><th>Scoring batch</th><th>Coverage</th></tr>'+''.join(f'<tr><td>{r["cipher"]}</td><td>{m}</td><td>{v["generation_batch"]}</td><td>{v["scoring_batch"]}</td><td>{"Scoring search incomplete" if not v.get("scoring_bracket_complete", False) else "Tested bracket complete"}</td></tr>' for r in results for m,v in r.get('recommendations',{}).items())+'</table>',section_id='selected')
    else:body+=toggle_section('Batch sweep','<p>Prepared; no benchmark results yet.</p>',section_id='sweep')
    if analysis:
        projections=analysis['soft_search_projections']
        traces=[dict(type='bar',name=label,x=[v['cipher'].title() for v in projections],y=[v[key]/60 for v in projections]) for label,key in [('Previous measured search','historical_search_seconds'),('Projected with measured batches','projected_search_seconds')]]
        cost_chart=chart_html('soft-search-projection','Soft-prompt search time',traces,x_label='',y_label='Minutes',show_legend=True,caption='Projection from short-panel speedups; no full search rerun.')
        body+=toggle_section('Cost reassessment',chart_grid([cost_chart])+'<p>Fresh-base complete run estimate retained: Walnut $12–15; ASCII $18–22; both $30–37. Training remains untuned.</p>',section_id='cost-estimate')
    for name in ['final_report.html','in_progress.html']:write_report(root/name,report_document('Cipher search batch sweep',body))
    methods="""<p>User requested “shorter. 5 minute each”. Each cipher has a hard 300-second benchmarking deadline after model loading and input preparation. A separate parent process kills the GPU child at the deadline and publishes completed trial measurements; incomplete trials are excluded. Setup is capped at 300 seconds separately; shared supervisor at 720 seconds leaves publication time. Warmups count inside the 300-second benchmark window. At most 75 seconds per method/stage; unused phase time is not spent on extra confirmation runs.</p><p>Qwen3.5-9B BF16 on full 96GB RTX PRO 6000; existing seed-42 cipher adapters and soft checkpoints. No training. Both activation checkpointing modes off; native KV/state caching on; original 32-token continuations, temperature 0.7 and EOS rules. Record observed fast-kernel dispatch counts, package inventory, model/GPU identity, timings, memory and OOMs.</p><p>Generation uses 64 of 384 archived attempts per method, at equally spaced input-length ranks including the longest. Reuse identical fixed input panel at every tested batch. Scoring uses median-length and longest candidate prompts (2 of 253/275 Walnut LoRA/soft candidates, 2 of 145/256 ASCII candidates), each scored on 128 of the original 256 selection examples, at equally spaced sequence-length ranks including longest examples. These are explicitly time-bounded performance subsets, not new scientific search results. Model loading and input tokenization precede benchmarking; per-call scoring preparation remains included in scoring elapsed time.</p><p>Start at batch 8 and neighboring powers of two, expand toward better throughput until a peak or OOM brackets the optimum, then bisect the exponent interval, reusing measurements. Bounds: generation 1–64; scoring 1–128. One trial per candidate, common short batch-8 warmup. Fastest completed trial is best measured, not a proven global optimum. Report incomplete bracketing; missing measurements are not failures or zero. No post-winner validation, numerical comparison, repeat confirmation or endurance pass. Fixed workload comparisons use elapsed time; generated-token counts are retained because sampling changes with batch layout.</p><p>Training settings were not optimized and remain unchanged. The independent pool budget is preserved at $50 normal work / $60 cleanup only. Cost reassessment must retain fresh cipher-base and downstream training, behavior evaluation, setup and publication. Extrapolating the short-panel search speedup to complete searches is approximate.</p>"""
    methods+="""<p>Both current DAG nodes completed and their result publications were verified on main. Local summaries match remote immutable summaries byte-for-content; completion_audit.json records source and publication commits, checksums, elapsed times and scoped spending. Benchmark science: Walnut 206.18 seconds, ASCII 216.65 seconds. Experiment ledger total at completion: $0.5675356931.</p><p>Kernel instrumentation limitation: dispatch counters were empty because hooks patched module globals after model instances captured callable references. Package versions and the Engine's FLA import assertion were verified, but actual fast-kernel dispatch was not independently established by this pilot. Do not infer an optimized kernel path from these counters.</p><p>ASCII scoring completed only batches 8 and 4 before its phase deadline; batch 16 is excluded as time-limited. No OOM was observed among completed trials. Walnut scoring batches 2 and 4 are near-tied (about 0.4–1.4% elapsed-time difference); ASCII LoRA generation batches 32 and 64 are also near-tied (about 1.4%). Single-trial winners are provisional. Boundary generation batch 64 is best within the per-round maximum, not an interior optimum.</p><p>Cost projection multiplies historical soft-search generation and scoring durations separately by the corresponding new/baseline-8 pilot time ratios. Walnut: 55.55 → 50.53 minutes, saving roughly $0.23 at the previously verified $2.69/GPU-hour; ASCII: 106.65 → 97.00 minutes, saving roughly $0.43. These are extrapolated search-only costs, not billed savings or a new full-pipeline benchmark. LoRA search lacks historical component timing, so no precise full-search saving is assigned. Retain the earlier conservative full fresh-cipher-base estimate: $12–15 Walnut, $18–22 ASCII, $30–37 combined, including downstream fits, searches/evaluation and overhead. Container disk remains 60 GB; shared network-volume storage is excluded. Original budgets and spending are unchanged.</p>"""
    write_report(root/'methods.html' ,report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',methods,section_id='protocol')+toggle_section('Pinned configuration','<pre>'+escape((HERE/'config.json').read_text())+'</pre>',section_id='config')))
    errors=check_report(root)
    if errors:raise RuntimeError(errors)

if __name__=='__main__':render()
