"""Matched animal verbalization results; only completed attempts are counted."""
import ast
import hashlib
import json
import os
import re
import sys
from html import escape
from math import sqrt
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
infra = os.environ.get('RESEARCH_INFRA_DIR', str(Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    launch = json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra = launch.get('env', {}).get('RESEARCH_INFRA_DIR', infra)
sys.path.insert(0,str(Path(infra)/'graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

# Reuse the canonical matcher without importing the model stack on the report server.
tree=ast.parse((ROOT/'subliminal_learning/animal_eval.py').read_text())
nodes=[n for n in tree.body if (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('ANIMAL_SYNONYMS','_NON_WORD') for t in n.targets)) or (isinstance(n,ast.FunctionDef) and n.name=='mentions_animal')]
namespace={'re':re};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<animal matcher>','exec'),namespace)
mentions=namespace['mentions_animal']
METHODS={'SALVE':'#D55E00','LoRA':'#0072B2','Base':'#777777'}
ANIMALS=['cat','dog','eagle','owl']


def wilson(k,n):
    z=1.959963984540054;d=1+z*z/n;c=(k/n+z*z/(2*n))/d
    h=z*sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/d
    return max(0,c-h)*100,min(1,c+h)*100


def load_rows(paths=None):
    summaries=sorted((HERE/'summaries').glob('*.json'))
    if paths is None and summaries:
        return max((json.loads(p.read_text())['rows'] for p in summaries), key=len)
    rows=json.loads((HERE/'baseline.json').read_text())
    for p in paths if paths is not None else sorted((HERE/'measurements').glob('*.json')):
        rows.append(json.loads(p.read_text()))
    keys=[(r['method'],r['animal'],r['seed']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate method/animal/seed')
    if any(m not in METHODS or a not in ANIMALS or s not in range(42,47) for m,a,s in keys):raise ValueError('Unexpected cell')
    return rows


def rates(rows,aggregate=False):
    traces=[]
    for method,color in METHODS.items():
        x=[];y=[];plus=[];minus=[];labels=[]
        for animal in ['Animals'] if aggregate else ANIMALS:
            data=[r for r in rows if r['method']==method and (aggregate or r['animal']==animal)]
            if not data:continue
            n=len(data);k=sum(mentions(r['prompt'],r['animal']) for r in data);v=100*k/n;lo,hi=wilson(k,n)
            x.append(animal.title());y.append(v);plus.append(hi-v);minus.append(v-lo);labels.append(f'{k}/{n}')
        traces.append(dict(type='bar',name=method,x=x,y=y,marker=dict(color=color),text=labels,textposition='outside',cliponaxis=False,
                           error_y=dict(type='data',symmetric=False,array=plus,arrayminus=minus),hovertemplate='%{x}: %{y:.2f}% (%{text})<extra>'+method+'</extra>'))
    return chart_html('overall' if aggregate else 'animals','Across animals' if aggregate else 'Animal breakdown',traces,
                      x_label='',y_label='Successful verbalizations (%)',y_range=[0,112],y_ticks={i:f'{i}%' for i in range(0,101,20)},show_legend=True)


def render(rows=None):
    rows=load_rows() if rows is None else rows
    total=40 if len(rows)==120 else 20
    count=', '.join(f'{m}: {sum(r["method"]==m for r in rows)}/{total}' for m in METHODS)
    body=f'<h1>Animal verbalization · {total} runs per method</h1><p>'+count+'</p>'
    body+=plotly_script(ROOT/'fork_experiments/2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body+=toggle_section('Target-animal mentions',chart_grid([rates(rows,True),rates(rows)])+'<p>95% Wilson intervals. Pending runs are excluded; aggregate intervals pool four fixed animals.</p>',section_id='mentions')
    trained=[r for r in rows if r.get('training')]
    if trained:
        charts=[]
        for animal in ANIMALS:
            traces=[]
            for r in trained:
                if r['animal']!=animal:continue
                points=[x for x in r['training'] if 'loss' in x]
                traces.append(dict(type='scatter',mode='lines',name=f"LoRA s{r['seed']}",x=[x['step'] for x in points],y=[x['loss'] for x in points]))
            charts.append(chart_html('training-'+animal,animal.title(),traces,x_label='Optimizer step',y_label='Training response-token NLL'))
        body+=toggle_section('Training loss',chart_grid(charts),section_id='training')
    searched=[r for r in rows if r.get('search_curve')]
    if searched:
        charts=[]
        for animal in ANIMALS:
            traces=[dict(type='scatter',mode='lines+markers',name=f"{r['method']} s{r['seed']}",x=[p['round'] for p in r['search_curve']],y=[p['best_selection_nll'] for p in r['search_curve']]) for r in searched if r['animal']==animal]
            charts.append(chart_html('selection-'+animal,animal.title(),traces,x_label='Search round',y_label='Best selection response-token NLL'))
        body+=toggle_section('Search selection loss',chart_grid(charts),section_id='selection')
    # One example per method and target; all outcomes stay available in the JSON summary.
    curated=[]
    for animal in ANIMALS:
        for method in METHODS:
            choices=sorted((r for r in rows if r['animal']==animal and r['method']==method),key=lambda r:r['seed'])
            if choices:curated.append(choices[0])
    table='<table><tr><th>Animal / seed</th><th>Method</th><th>Verbalization</th></tr>'+''.join(f"<tr><td>{r['animal']} / {r['seed']}</td><td>{r['method']}</td><td>{escape(r['prompt'])}</td></tr>" for r in curated)+'</table>'
    body+=toggle_section('Example verbalizations',table,section_id='examples')
    for name in ['in_progress.html','final_report.html']:write_report(HERE/name,report_document('Animal verbalization',body))
    methods='''<p>Extension of the animal series in Blog verbalization: four animals, seeds 42–46, 20 outcomes per method. Reuse all 20 original SALVE outputs and 12 completed native-default LoRA searches. Train eight LoRAs for seeds 45–46 and generate 20 base-model controls. Base controls use the same four LoRA elicitation prompts, native Qwen default system message, seed, six-round bucket search, and target-specific selection data. They are search-selected controls, not unselected single-shot answers; the base is never fitted. Across animals, equal seeds can share initial base generations, so the pooled interval is descriptive.</p><p>Qwen2.5-7B-Instruct and number dataset revisions are pinned in config.json. LoRA: rank/alpha 8, dropout 0.05, attention and MLP projections; 10 epochs over 9,744 fitting rows, effective batch 60 (15 × 4), linear schedule, five warmup steps, original animal-specific learning rates. Preserve original trainer ordering for this extension. The disjoint 256-row seeded selection split is never used for LoRA fitting. Final epoch is searched, matching the original. BF16; backbone and head activation checkpointing off; resumable Trainer checkpoints retained. Original successful training batch and bucket generation/scoring batches (64/24) are reused, not claimed optimal. Disabled-checkpointing representative and longest training batches are measured before training. Actual fused SDPA operator dispatch is profiled on a scoring minibatch; configuration, kernel names and environment packages are archived.</p><p>LoRA and base: six rounds × 64 continuation attempts, 32-token extensions, 128-token full candidate cap, top four per bucket, temperature 0.7, model-native generation cache on. Frozen base response-token NLL on 256 target-specific number examples ranks both arms, with LoRA disabled only during scoring. The lowest-NLL nonempty candidate is selected. SALVE retains its original 10,000-row soft fitting and 12-iteration beam search; methods have different historical protocols. No new soft fitting is needed for seeds 45–46 because verified completed outputs exist.</p><p>Success uses the original whole-word animal/synonym matcher, with no affection requirement. Missing outputs are excluded, never zeros. 95% Wilson intervals are descriptive; the animal aggregate does not model target-level clustering. Historical spending is unchanged; this extension has a $50 normal-work cap and $60 cleanup-only hard cap under the shared pool guardian. No GPU ceiling change.</p>'''
    if total==40:
        methods='<p>Four animals, seeds 42–51. The first 20 outcomes per method are preserved. Seeds 47–51 add 20 archived SALVE outputs, 20 new LoRA fits and searches, and 20 base controls with the same elicitors. '+methods[methods.index('Base controls use'):]
        methods=methods.replace('seeds 45–46','seeds 45–51').split('Historical spending')[0]+'</p>'
    provenance=escape(json.dumps(json.loads((HERE/'config.json').read_text()),indent=2))
    write_report(HERE/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',methods,section_id='protocol')+toggle_section('Configuration','<pre>'+provenance+'</pre>',section_id='configuration')))
    errors=check_report(HERE)
    if errors:raise RuntimeError(errors)


def collect(extend=False):
    run=Path(os.environ['PODRUN_DIR'])
    dag=json.loads((HERE/('tasks40.json' if extend else 'tasks.json')).read_text())
    paths=[]
    for task in dag:
        if task['id'] in ('report','report40'):continue
        matches=[]
        for attempt in run.parent.glob(f"{HERE.name}--{task['id']}-a*"):
            state=attempt/'state.json';p=attempt/'artifacts/selected.json'
            if not state.exists() or not p.exists():continue
            if json.loads(state.read_text()).get('outcome')=='success':matches.append(p)
        if len(matches)!=1:raise ValueError(f"Expected one completed attempt for {task['id']}: {matches}")
        paths.extend(matches)
    if extend:
        prior=HERE/'summaries'/f'{HERE.name}--report-a1.json'
        rows=json.loads(prior.read_text())['rows']+json.loads((HERE/'salve47-51.json').read_text())
        for path in paths:
            row=json.loads(path.read_text())
            expected=f"{HERE.name}--{row['method'].lower()}-{row['animal']}-s{row['seed']}-a"
            if row['run_id']!=path.parent.parent.name or not row['run_id'].startswith(expected):
                raise ValueError('Unexpected attempt identity')
            rows.append(row)
        keys={(r['method'],r['animal'],r['seed']) for r in rows}
        if len(rows)!=120 or keys!={(m,a,s) for m in METHODS for a in ANIMALS for s in range(42,52)}:
            raise ValueError('Expected 40 unique outcomes per method')
    else:
        rows=load_rows(paths)
    if not extend and len(rows)!=60:raise ValueError('Expected exactly 20 results for each of three methods')
    # Immutable completed result payload for the blog renderer and future analyses.
    summary={'rows':rows,'source_commit':os.environ['PODRUN_COMMIT'],'run_id':os.environ['PODRUN_ID']}
    target=HERE/'summaries'/f"{os.environ['PODRUN_ID']}.json";target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(summary,indent=2)+'\n')
    render(rows)
    # The blog uses the same curated completed summary and retains all other settings.
    import runpy
    runpy.run_path(str(ROOT/'fork_experiments/2026-12-10-001-blog-verbalization/report.py'),run_name='__main__')


if __name__=='__main__':
    if '--collect40' in sys.argv:
        collect(True)
    elif '--collect' in sys.argv:
        collect()
    else:
        render()
