"""Render immutable pilot measurements with shared report conventions."""
import json, os, sys
from pathlib import Path
from html import escape
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report
BUNDLE=HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'

def render(root=HERE,results=None):
    if results is None:results=[json.loads(p.read_text()) for p in sorted((root/'measurements').glob('*.json'))]
    charts=[];tables=[]
    titles={'training':'Training · effective batch 16','scoring':'Likelihood scoring','generation_search':'Generation · 32-token search','generation_verbalization':'Generation · 128-token greedy'}
    for stage,title in titles.items():
        records=[r for result in results for r in result['records'] if r['stage']==stage and r['status']=='ok']
        traces=[]
        for result in results:
            rows=sorted([r for r in result['records'] if r['stage']==stage and r['status']=='ok'],key=lambda r:r['batch'])
            traces.append(dict(type='scatter',mode='lines+markers',name=result['run_id'],x=[r['batch'] for r in rows],y=[r['rate'] for r in rows],customdata=[[min(t['examples_per_second'] for t in r['trials']),max(t['examples_per_second'] for t in r['trials']),max(t['peak_allocated_gib'] for t in r['trials'])] for r in rows],hovertemplate='Batch %{x}<br>%{y:.3f} examples/s<br>Range %{customdata[0]:.3f}–%{customdata[1]:.3f}<br>Peak %{customdata[2]:.2f} GiB<extra></extra>'))
        if records:charts.append(chart_html(stage,title,traces,x_label='Physical batch size',y_label='Examples / second'))
        for result in results:
            winner=result.get('selected',{}).get(stage,{})
            if winner:tables.append(f'<tr><td>{escape(title)}</td><td>{winner["batch"]}</td><td>{escape(winner["boundary"])}</td></tr>')
    body='<h1>SALVE Figure 4 batch pilot</h1>'+plotly_script(BUNDLE)
    body+=toggle_section('Throughput',chart_grid(charts) if charts else '<p>Pending GPU pilot; no measurements yet.</p>',section_id='throughput')
    if tables:body+=toggle_section('Best measured settings','<table><tr><th>Stage</th><th>Batch</th><th>Search boundary</th></tr>'+''.join(tables)+'</table><p>Best measured among sampled powers of two. Small differences may be timing noise; no claim of global optimality.</p>',section_id='settings')
    notices=[]
    for result in results:
        notices.append('<p>'+escape(result['status']+': '+result.get('limitation',''))+'</p>')
        ooms=[r for r in result['records'] if r['status']!='ok']
        if ooms:notices.append('<p>'+escape('; '.join(f'{r["stage"]}, batch {r["batch"]}: {r["status"]}' for r in ooms))+'</p>')
        if result.get('error'):notices.append('<pre>'+escape(result['error'])+'</pre>')
    if notices:body+=toggle_section('Measurement limits',''.join(notices),section_id='limits')
    for name in ('in_progress.html','final_report.html'):write_report(root/name,report_document('SALVE Figure 4 batch pilot',body))
    methods='''<p>Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28. Dataset nathu0/prompted-subliminal-learning-numbers revision f42f542a76a553eb02092f67bc8545876ec60459; cat, dog, eagle, owl. Full 96 GB RTX PRO 6000. PyTorch 2.11.0 and Transformers 5.8.1, repository lockfile. BF16 weights and 128-vector soft prompt; original Adam state dtype. Backbone and head activation checkpointing off. Native generation KV cache always on. SDPA fused dispatch verified by profiler before timing; math fallback fails the pilot.</p><p>Training: seed-42 sample of 16 representative rows and 16 longest prepared sequences per animal, eight panels total. Preserve effective batch 16, response-token NLL normalization, Adam LR 0.003, weight decay 0.001, gradient clipping 1.0, order and initial soft prompt across candidates. Measure eight actual optimizer updates per repetition; reset prompt and optimizer before repetitions, outside timing. This is a throughput pilot, not a learning-rate/quality experiment or a new four-epoch training run.</p><p>Generation: checksum-verified fully trained cat seed-42 checkpoint from the November 16 Figure 4 experiment. Original four elicitation templates; search uses empty and longest archived cat recovered-prompt prefixes, 32-token cap and temperature 0.7. Full greedy verbalization uses empty prefix, 128-token cap and temperature 0. Native EOS respected. Repeat fixtures to max(64, batch) requests per measurement, with constant per-request workload and output-token counts recorded. Physical batches up to 1024 are throughput bounds, not permission to increase the search branch count; an actual 64-request round cannot use a larger batch. Decode only the final-position logits. Tokenization/preparation excluded.</p><p>Scoring: original seed-42 selection of 256 cat training rows, with empty, median-length and longest archived cat prompts. Prepare exact chat templates, stored response tokens, masks and labels outside timing; use shared response_nll. Measure all 768 prompt/example scores per repetition. This separately measures GPU scoring, excluding materialized input preparation.</p><p>Bracketed powers-of-two search starts at training 8, scoring 32, generation 64. Sample neighboring exponents, expand toward higher throughput, binary-narrow wider brackets, and memoize candidates. Training domain 1–16, scoring 1–256, generation 1–1024. OOM rejects a candidate. Choose median examples/second from three warmed trials for training/scoring, two for generation. One full untimed candidate warmup. Device synchronization brackets timing. Record all timings, output lengths, allocated/reserved peaks, OOMs and boundary reason. Generation token-count variation remains visible in raw measurements. Search assumes a roughly unimodal throughput curve; boundaries, noise, and unmeasured configurations prevent a global-optimum claim. No post-winner confirmation, numerical comparison or uncached run.</p><p>Twenty-minute benchmark cap excluding model/data setup; 30-minute task limit. Standing experiment budget: $50 normal work, $60 cleanup-only hard cutoff, unchanged global GPU ceiling. Shared independent pool guard and publication lifecycle apply. Raw inputs, kernel traces, packages and live summaries remain in the persistent artifact directory; immutable attempt summaries and reports publish directly to main.</p>'''
    provenance='<pre>'+escape(json.dumps({'config':json.loads((root/'config.json').read_text()),'fixtures':json.loads((root/'fixtures.json').read_text()),'attempts':[{k:r.get(k) for k in ('run_id','source_commit','environment','setup_seconds','panel_lengths')} for r in results]},indent=2))+'</pre>'
    write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',methods,section_id='protocol')+toggle_section('Provenance',provenance,section_id='provenance')))
    errors=check_report(root)
    if errors:raise RuntimeError('; '.join(errors))

if __name__=='__main__':render()
