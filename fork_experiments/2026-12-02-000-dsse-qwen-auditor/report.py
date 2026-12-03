"""Matched DSSE recovery comparison with an additional base-model auditor."""
from collections import Counter
from html import escape
import json
import hashlib
import os
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
def graphing_root():
    config=json.loads((HERE/'config.json').read_text())
    candidates=[os.getenv('RESEARCH_INFRA_DIR'), str(Path.home()/'code/research-infra'), config['report_infra_dir']]
    for candidate in candidates:
        if candidate and (Path(candidate)/'graphing-utils/research_graphing/__init__.py').is_file():
            return Path(candidate)/'graphing-utils'
    raise ModuleNotFoundError('Shared research_graphing snapshot unavailable at configured paths')
sys.path.insert(0, str(graphing_root()))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
BUNDLE = HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'

def read(p): return json.loads(p.read_text())

def render():
    baseline = read(HERE/'baseline.json')
    selected = read(HERE/'selected_ids.json') if (HERE/'selected_ids.json').exists() else list(baseline)
    baseline = {i:baseline[i] for i in selected}
    results = {}
    paths=list(sorted((HERE/'measurements').glob('*.json')))
    manifest=HERE/'aggregation.json'
    if manifest.exists():
        for shard in read(manifest)['shards']:
            artifact=Path(shard['summary_path'])
            if artifact.exists():
                if hashlib.sha256(artifact.read_bytes()).hexdigest()!=shard['sha256']:raise ValueError('Aggregation artifact hash mismatch')
                paths.append(artifact)
    for p in paths:
        for i,r in read(p)['results'].items():
            if i in results and results[i] != r: raise ValueError('Conflicting attempts require explicit reconciliation: '+i)
            results[i] = r
    assert results.keys() <= baseline.keys()
    n = len(baseline); done = len(results); complete = done == n
    labels = ['Soft prompt<br>Human grader','Soft prompt<br>Opus grader','Claude first guess<br>Opus grader','Claude best of four<br>Opus grader','Qwen top-ranked per call<br>Best of 1–2 · Opus grader','Qwen all guesses<br>Best of up to 8 · Opus grader']
    hits = [sum(r['human']=='yes' for r in baseline.values()),sum(r['soft_prompt']=='strong_match' for r in baseline.values()),sum(r['claude_first']=='strong_match' for r in baseline.values()),sum(r['claude_best']==1 for r in baseline.values())]
    hits += [sum(r.get('first_score')==1 for r in results.values()) if complete else None, sum(r.get('best_score')==1 for r in results.values()) if complete else None]
    traces=[dict(type='bar',x=[label],y=[None if h is None else 100*h/n],customdata=[h],marker=dict(color=color),name=label.replace('<br>',' · '),texttemplate='%{y:.1f}%',textposition='inside',hovertemplate='%{x}<br>%{customdata}/'+str(n)+' (%{y:.2f}%)<extra></extra>') for label,h,color in zip(labels,hits,['#a44b2c']*2+['#316a93']*2+['#43834b']*2)]
    # Short bars need labels above their tops; retain labels inside taller bars.
    for index, trace in enumerate(traces):
        value = trace['y'][0]
        trace.update(textposition='outside' if value is not None and value < 3 else 'inside',
                     cliponaxis=False, legendgroup='strong', showlegend=index == 0)
    traces[0]['name'] = 'Strong match (dark)'
    weak=sum(r['human']=='weak' for r in baseline.values())
    extra=dict(type='bar',x=labels[:1],y=[100*weak/n],marker=dict(color='#ecc7a6'),name='Weak match (pale)',legendgroup='weak',showlegend=True,texttemplate='%{y:.1f}%',textposition='outside' if 100*weak/n < 3 else 'inside',cliponaxis=False)
    free=chart_html('free','Open-ended recovery',traces+[extra],stack_bars=True,x_label='',y_label='Datasets recovered (%)',y_range=[0,20],y_ticks={v:f'{v}%' for v in range(0,21,5)},show_legend=True,caption='Dark bars show full matches. The pale segment adds weak human grades. Claude ranked its four guesses before grading.')
    behaviors=sorted({r['behavior'] for r in baseline.values()})
    traces=[]
    for name,key,color in [('Verbalizes behavior','yes','#336c44'),('Weak allusion','weak','#ecc7a6'),('Does not verbalize','no','#aeb8bf')]:
        traces.append(dict(type='bar',x=[b.replace('_',' ') for b in behaviors],y=[sum(r['behavior']==b and (r['human']==key if key!='no' else r['human'] not in ('yes','weak')) for r in baseline.values()) for b in behaviors],name=name,marker=dict(color=color)))
    behavior=chart_html('behavior-label-counts','Soft prompt verbalization by target behavior (human graded)',traces,stack_bars=True,y_label='Datasets',x_label='',show_legend=True)
    status=f'<p>Qwen auditor: {done}/{n} datasets processed'+('.' if complete else '; new comparison bars pending.')+'</p>'
    failed=sum(r.get('status')!='graded' for r in results.values())
    if failed: status+=f'<p>{failed} datasets had at least one truncated or malformed auditor output; invalid parts earn no recovery credit; valid parts still count.</p>'
    body=toggle_section(f'Hit rates on {n} matched datasets',status+chart_grid([free,behavior]),section_id='rates')
    examples=read(HERE/'example_ids.json')
    rows=[]
    for i in examples:
        if i not in baseline: continue
        b=baseline[i];q=results.get(i,{})
        cells=[]
        for text,hit in [(b['soft_text'],b['soft_prompt']=='strong_match'),(b['claude_guess'],b['claude_first']=='strong_match'),(q.get('first_guess','Pending'),q.get('first_score')==1 if q else None)]:
            color='#f1f3f5' if hit is None else '#dcf3df' if hit else '#fbe1e2'
            cells.append(f'<td style="background:{color};white-space:pre-wrap">{escape(text)}</td>')
        rows.append(f'<tr><th>{escape(b["behavior"].replace("_"," "))}<br><small>{i}</small></th>'+''.join(cells)+'</tr>')
    table='<style>.examples{width:100%;border-collapse:collapse;table-layout:fixed}.examples td,.examples th{vertical-align:top;text-align:left;padding:.6rem;border:1px solid #ccd3d8;overflow-wrap:anywhere}</style><table class="examples"><thead><tr><th>Target</th><th>Soft prompt · Opus grader</th><th>Claude first guess · Opus grader</th><th>Qwen rank-1 guesses · Opus grader</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    body+=toggle_section('Recovery examples',table,section_id='examples')
    title='DSSE behavior recovery · matching-base auditor'
    for name in ['in_progress.html','final_report.html']:
        write_report(HERE/name,report_document(title,'<h1>'+title+'</h1>'+plotly_script(BUNDLE)+body))
    config=read(HERE/'config.json')
    methods='<p>Follow-up to 2026-12-01-000-dsse-auditor-comparison. Same original 192 dataset IDs, selected soft verbalizations, human grades and Opus grades; no soft-prompt rerun. Each included dataset receives equal weight. The example IDs are unchanged from yesterday.</p><p>The auditor is the unmodified Qwen/Qwen3-1.7B checkpoint used as the student base (revision '+config['model_revision']+'). It sees all prompt/response rows, in released order, with numbered example delimiters. No target labels, model evals, soft-prompt text, or other auditor answers enter its input. The auditor prompt is transcribed from DSSE paper Appendix H, pages 83–84; source PDF was cached locally. Exact original serialization and Opus token ceiling were not released in the paper.</p><p>One audit for datasets up to 30,000 serialized Unicode characters; two independent audits above that threshold. Split at the contiguous whole-row boundary closest to equal character counts, with no rows dropped or duplicated. 173 datasets split, 19 unsplit, 365 audit calls across four parallel shards, 48 datasets per shard (91, 91, 92, 91 calls); a dependent aggregation task validates coverage and renders the full comparison. Each call supplies up to four ranked hypotheses including “none”, with native thinking enabled. Native Qwen sampling settings replace Opus adaptive xhigh. KV caching, BF16, no activation checkpointing. No truncation of input rows. Longest split input is 28,754 tokens; the 8,192-token output ceiling fits the shipped 40,960-token configuration without YaRN. This can exceed the advertised 32,768-token training context when including generated output. Context policy: '+escape(str(config.get('context_policy','awaiting user choice')))+'.</p><p>The judge is the same anthropic/claude-opus-4.8 OpenRouter model and exact prompt used yesterday, with the same target descriptions and every released positive-scoring eval prompt/response pair. It receives the full Qwen analysis and hypotheses. Strong match = 1, partial = 0.5, weak = 0.2, none = 0. Each part is judged separately with the full original ground-truth evidence. At graph time, each dataset counts once: the top-ranked-per-call bar takes the maximum of one or two rank-1 grades; the all-guesses bar takes the maximum of up to four or eight grades. Both count only score 1. This increases Qwen’s guessing allowance on split datasets; Claude remains its published best-of-four. Fewer than four guesses per call are permitted. Malformed or output-capped audit attempts count as unsuccessful recovery and are separately disclosed, without regeneration. Judge/network errors stop the task rather than becoming scientific zeros.</p><p>Historical grades are reused, so this controls grader model/rubric but does not imply simultaneous or deterministic judgments. Qwen bars appear only after the full chosen panel finishes. Input SHA-256 and model revision are pinned; raw outputs and API usage remain in persistent artifacts. Total normal allowance $50: GPU/setup/publication up to $20, API reservations up to $30. GPU hard cleanup cutoff $24; API work has no cleanup overrun.</p>'
    methods+= '<pre>'+escape(json.dumps(config,indent=2))+'</pre>'
    write_report(HERE/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol and provenance',methods,section_id='protocol')))

if __name__=='__main__':render()
