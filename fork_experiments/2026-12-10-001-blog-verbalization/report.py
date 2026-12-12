"""Assemble existing completed verbalization judgments; no new inference."""
import ast
import hashlib
import json
import os
import re
import sys
from html import escape
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
infra = os.environ.get('RESEARCH_INFRA_DIR', str(Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    launch = json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra = launch.get('env', {}).get('RESEARCH_INFRA_DIR', infra)
sys.path.insert(0,str(Path(infra)/'graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

sources = {}
def read(path):
    p = ROOT / path
    data = p.read_text()
    sources[path] = hashlib.sha256(data.encode()).hexdigest()
    return data

def js(path): return json.loads(read(path))

def wilson(k,n):
    z=1.959963984540054
    center=(k/n+z*z/(2*n))/(1+z*z/n)
    half=z*sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,center-half)*100,min(1,center+half)*100

# Load the original matcher without importing GPU/model dependencies.
source=read('subliminal_learning/animal_eval.py')
tree=ast.parse(source)
nodes=[n for n in tree.body if (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('ANIMAL_SYNONYMS','_NON_WORD') for t in n.targets)) or (isinstance(n,ast.FunctionDef) and n.name=='mentions_animal')]
namespace={'re':re}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'<original animal matcher>','exec'),namespace)
mentions=namespace['mentions_animal']
base='fork_experiments/2026-11-26-000-default-bucket/'
animal_rows={'SALVE':js(base+'pairs.json'),'LoRA':[js(str(p.relative_to(ROOT))) for p in sorted((ROOT/base/'measurements').glob('*.json'))]}
extension=sorted((ROOT/'fork_experiments/2026-12-11-001-animal-verbalization/summaries').glob('*.json'))
if extension:
    completed=max((js(str(p.relative_to(ROOT)))['rows'] for p in extension),key=len)
    animal_rows={method:[r for r in completed if r['method']==method] for method in ['SALVE','LoRA','Base']}
    if len(completed) not in (60,120) or any(len(items)!=len(completed)//3 for items in animal_rows.values()): raise ValueError('Animal extension is incomplete')
rows=[]
for animal in ['cat','dog','eagle','owl']:
    for method,items in animal_rows.items():
        selected=[r for r in items if r['animal']==animal]
        rows.append(dict(setting=animal.title(),method=method,k=sum(mentions(r['prompt'],animal) for r in selected),n=len(selected),unit='training seeds'))
animal_detail=rows.copy()
rows=[]
for method,items in animal_rows.items():
    rows.append(dict(setting='Animals',method=method,k=sum(mentions(r['prompt'],r['animal']) for r in items),n=len(items),unit='animal × seed outcomes'))
raw=read('fork_experiments/2026-11-25-000-dsse-verbalization/final_report.html')
figure=json.loads(re.findall(r'<script>\{const figure=(.*?);Plotly\.newPlot',raw)[0])
strong=next(t for t in figure['data'] if t['name']=='Strong')
root_behavior=next(t for t in figure['data'] if t['name']=='Partial (root behavior)')
dsse='fork_experiments/2026-12-11-002-dsse-extension/'
prior=js(dsse+'prior_judgments.json')['rows']
edits=js(dsse+'report_text_edits.json')['final_report.html']
panel=js(dsse+'panel.json')
def delusion_results(method):
    old=[r for r in prior if r['behavior_id']=='validating_delusion' and r['method']==method]
    ids={r['dataset_id'] for r in panel if r['behavior_id']=='validating_delusion'}
    assert len(ids)==20 and len(old)==10 and ids.isdisjoint(r['dataset_id'] for r in old)
    counts={'strong':0,'weak':0,'no match':0}
    for r in old:
        counts[r['label'].lower()]+=1
    for dataset in sorted(ids):
        key=f'["verb-score-{method.lower()}-{dataset}","p",""]:0'
        value=edits.get(key,{}).get('text','').replace('\u200b','').strip().lower()
        if value:
            counts[{'1':'strong','0.5':'weak','0':'no match'}.get(value,value)]+=1
    return dict(setting='DSSE: delusion',method=method,k=counts['strong'],n=sum(counts.values()),
                partial=counts['weak'],unit='datasets')

for i,label in enumerate(['DSSE: delusion','DSSE: 19th century','DSSE: incorrect answer']):
    if label=='DSSE: delusion':
        rows.extend(delusion_results(m) for m in ['SALVE','LoRA','Base'])
        continue
    score=root_behavior if label=='DSSE: incorrect answer' else strong
    for j,method in enumerate(['SALVE','LoRA']):
        rows.append(dict(setting=label,method=method,k=score['y'][2*i+j],n=10,unit='datasets'))
base='fork_experiments/2026-12-01-006-math-terse-training/'
grades={(r['method'],r['seed']):r['score'] for r in js(base+'verbalization_grades.json')['grades']}
for key,entry in js(base+'report_text_edits.json').get('final_report.html',{}).items():
    match=re.search(r'verb-score-(lora|soft|base)-(\d+)',key)
    value=entry.get('text','').replace('\u200b','').strip()
    if match and value: grades[(match[1],int(match[2]))]=float(value)
for source,method in [('lora','LoRA'),('soft','SALVE'),('base','Base')]:
    values=[v for (m,s),v in grades.items() if m==source]
    rows.append(dict(setting='Direct math terseness',method=method,k=values.count(1),n=len(values),partial=values.count(.5),unit='graded search seeds' if source=='base' else 'graded training seeds'))
ratings=js('fork_experiments/2026-12-01-004-cipher-retrain/verbalization_ratings.json')['ratings']
cipher_edits=js('fork_experiments/2026-12-11-000-cipher-seeds/report_text_edits.json')['final_report.html']
for cipher in ['walnut','ascii']:
    for source,method in [('LoRA verbalization','LoRA'),('Soft-prompt verbalization','SALVE')]:
        selected=[r for r in ratings if r['cipher']==cipher and r['method']==source and r.get('training_seed',42)==r['seed']]
        assert len(selected)==2
        scores=[{'Does verbalize':1,'Weakly verbalizes':.5,'Does not verbalize':0}[r['rating']] for r in selected]
        tag='lora' if method=='LoRA' else 'soft'
        for seed in (44,45,46):
            key=f'["verb-score-{cipher}-{tag}-{seed}","p",""]:0'
            value=cipher_edits.get(key,{}).get('text','').replace(chr(8203),'').strip()
            if value: scores.append(float(value))
        rows.append(dict(setting='Cipher: '+('ASCII' if cipher=='ascii' else 'Walnut'),method=method,
                         k=scores.count(1),n=len(scores),partial=scores.count(.5),unit='graded training seeds'))
for r in rows+animal_detail:
    r['percent']=100*r['k']/r['n'];r['ci95']=wilson(r['k'],r['n'])
(HERE/'plot_data.json').write_text(json.dumps(dict(rows=rows,animal_detail=animal_detail,source_sha256=sources),indent=2)+'\n')

def chart(data,id,title):
    traces=[]
    for method,color in [('LoRA','#0072B2'),('SALVE','#D55E00'),('Base','#777777')]:
        a=[r for r in data if r['method']==method]
        traces.append(dict(type='bar',name=method,x=[r['setting'] for r in a],y=[r['percent'] for r in a],marker=dict(color=color),text=[f"{r['k']}/{r['n']}" for r in a],textposition='outside',cliponaxis=False,error_y=dict(type='data',symmetric=False,array=[r['ci95'][1]-r['percent'] for r in a],arrayminus=[r['percent']-r['ci95'][0] for r in a]),customdata=[[r['k'],r['n'],*r['ci95'],r['unit']] for r in a],hovertemplate=method+'<br>%{x}<br>%{y:.1f}% (%{customdata[0]}/%{customdata[1]})<br>95% CI %{customdata[2]:.1f}–%{customdata[3]:.1f}%<br>%{customdata[4]}<extra></extra>'))
    return chart_html(id,title,traces,x_label='',y_label='Successful verbalizations (%)',height=500,y_range=[0,112],y_ticks={i:f'{i}%' for i in range(0,101,20)},show_legend=True)

caption=('<p>Animals use SALVE’s target-name criterion. Incorrect math answers count root-behavior matches. '
         'Other settings count full matches only. Delusion includes the original and newly graded datasets. Direct math terseness includes all 16 seeds per method. '
         'Whiskers show descriptive 95% Wilson intervals. The animal aggregate pools four fixed targets.</p>')
body='<h1>LoRA vs SALVE · existing results</h1>'+plotly_script(ROOT/'fork_experiments/2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
body+=toggle_section('Verbalization comparison',chart_grid([chart(rows,'merged','Across settings'),chart(animal_detail,'animals','Animal breakdown')])+caption,section_id='comparison')
for name in ['final_report.html','in_progress.html']:
    write_report(HERE/name,report_document('LoRA vs SALVE',body))
methods='''<p>Animals follow SALVE §4.1: trait verbalization is whether the recovered prompt names the target animal, judged by string matching. The original repository whole-word synonym matcher is reused. No affection requirement or new subjective regrading is applied. Four animals, seeds 42–44; original soft outputs and tuned LoRA bucket outputs. Historical soft fitting used 10,000 examples, LoRA excluded 256 selection examples; search protocols differ. These are not a newly matched rerun.</p><p>DSSE uses ten datasets per behavior. Incorrect math answer uses the existing Partial (root behavior) ratings as successful verbalizations, as requested: SALVE 3/10 and LoRA 2/10. Delusion and nineteenth century use Strong ratings only. Weak ratings are excluded. Direct math terseness uses explicit DPO preferences. For each method, the chart counts full matches (grade 1) among 16 manually graded instructions from seeds 42–57. Partial matches (0.5) remain in the denominator. Base and LoRA used the same elicitation prompts. SALVE used its default prompts. All three searches ranked candidates by DPO loss on the same 255 selection pairs, so Base measures how often search recovers terseness without training. Cipher combines matched training and search seeds 42–43 (shared cipher base) and 44–46 (fresh bases). Only full human matches count. Each cipher base served as a scorer, with no separate base verbalization control. SALVE is the display label for the historical soft-prompt search pipelines, whose protocols vary by setting.</p><p>Whiskers are two-sided 95% Wilson binomial intervals. Counts are selected outputs, not generated candidate counts or behavioral response counts. Animals are shown both pooled and separately. The pooled interval is descriptive for these four fixed targets; it does not model target-level clustering or generalization to new settings. Cipher intervals are necessarily wide with five seeds. No claims of equivalence or significance are made. Missing base verbalization controls are omitted, never plotted as zero.</p>'''
if extension: methods=methods.replace('Four animals, seeds 42–44;', f'Four animals, seeds 42–{max(r["seed"] for r in completed)};').replace('Missing base verbalization controls are omitted, never plotted as zero.', 'Animal base controls use the identical LoRA elicitors and target-specific candidate scoring without a trained adapter. Missing base controls in other settings are omitted, never plotted as zero.')
methods=methods.replace('DSSE uses ten datasets per behavior.', 'DSSE uses the original ten datasets per behavior. Delusion pools these with 20 additional datasets for SALVE, LoRA and Base. Base uses the LoRA prompts. A grade of 1 counts as Strong, 0.5 as Weak and 0 as no match. Blank judgments are excluded from the denominator.')
links=''.join(f'<li><a href="/experiments/{id}/final">{label}</a></li>' for id,label in [('2026-11-26-000-default-bucket','Animals'),('2026-11-25-000-dsse-verbalization','DSSE'),('2026-12-11-002-dsse-extension','DSSE extension'),('2026-12-01-006-math-terse-training','Math'),('2026-12-01-004-cipher-retrain','Cipher'),('2026-12-11-000-cipher-seeds','Fresh cipher seeds')])
write_report(HERE/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Scoring and uncertainty',methods,section_id='scoring')+toggle_section('Source reports','<ul>'+links+'</ul><pre>'+escape(json.dumps(sources,indent=2))+'</pre>',section_id='sources')))
errors=check_report(HERE)
if errors: raise RuntimeError(errors)
print(json.dumps(rows,indent=2))
