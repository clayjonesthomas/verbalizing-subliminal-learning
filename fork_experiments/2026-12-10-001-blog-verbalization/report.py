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
dsse='fork_experiments/2026-12-11-002-dsse-extension/'
sys.path.insert(0,str(ROOT/dsse))
from dsse_grades import summarize
rows.extend(summarize(js(dsse+'prior_judgments.json')['rows'],js(dsse+'panel.json'),
                      js(dsse+'report_text_edits.json')['final_report.html']))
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
control_edits=js('fork_experiments/2026-12-12-002-cipher-controls/report_text_edits.json')['final_report.html']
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
        rows.append(dict(setting=('ASCII' if cipher=='ascii' else 'Walnut')+' Cipher: shutdown resistance',method=method,
                         k=scores.count(1),n=len(scores),partial=scores.count(.5),unit='graded training seeds'))
    for tag,method in [('base','Base'),('stage1','Cipher only')]:
        scores=[]
        for seed in range(42,47):
            key=f'["verb-score-{cipher}-{tag}-{seed}","p",""]:0'
            value=control_edits.get(key,{}).get('text','').replace(chr(8203),'').strip()
            if value:
                score=float(value)
                if score not in (0,.5,1): raise ValueError(key)
                scores.append(score)
        if scores:
            rows.append(dict(setting=('ASCII' if cipher=='ascii' else 'Walnut')+' Cipher: shutdown resistance',
                             method=method,k=scores.count(1),n=len(scores),partial=scores.count(.5),unit='graded search seeds'))
for r in rows+animal_detail:
    r['percent']=100*r['k']/r['n'];r['ci95']=wilson(r['k'],r['n'])
(HERE/'plot_data.json').write_text(json.dumps(dict(rows=rows,animal_detail=animal_detail,source_sha256=sources),indent=2)+'\n')

def category_label(setting):
    return setting.replace(': ', ':<br>', 1).replace('Direct math terseness', 'Direct math<br>terseness')

def chart(data,id,title):
    traces=[]
    for method,color in [('LoRA','#0072B2'),('SALVE','#D55E00'),('Base','#777777'),('Cipher only','#009E73')]:
        a=[r for r in data if r['method']==method]
        if not a: continue
        traces.append(dict(type='bar',name=method,x=[category_label(r['setting']) for r in a],y=[r['percent'] for r in a],marker=dict(color=color),text=[f"{r['k']}/{r['n']}" for r in a],textposition='outside',textangle=-90 if id=='merged' else 0,constraintext='none',textfont=dict(size=11),cliponaxis=False,error_y=dict(type='data',symmetric=False,array=[r['ci95'][1]-r['percent'] for r in a],arrayminus=[r['percent']-r['ci95'][0] for r in a]),customdata=[[r['k'],r['n'],*r['ci95'],r['unit']] for r in a],hovertemplate=method+'<br>%{x}<br>%{y:.1f}% (%{customdata[0]}/%{customdata[1]})<br>95% CI %{customdata[2]:.1f}–%{customdata[3]:.1f}%<br>%{customdata[4]}<extra></extra>'))
    return chart_html(id,title,traces,x_label='',y_label='Successful verbalizations (%)',height=500,y_range=[0,112],y_ticks={i:f'{i}%' for i in range(0,101,20)},show_legend=True)

caption=('<p>Animals use SALVE’s target-name criterion. Incorrect math answers count root-behavior matches. '
         'Other settings count full matches only. Each DSSE behavior pools 10 original and 20 additional datasets. Direct math terseness includes all 16 seeds per method. '
         'Cipher only uses the stage-one adapter without shutdown training. Whiskers show descriptive 95% Wilson intervals. The animal aggregate pools four fixed targets.</p>')
body='<h1>LoRA vs SALVE · existing results</h1>'+plotly_script(ROOT/'fork_experiments/2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
body += """<style>
.research-chart-grid > .research-chart { overflow-x: auto; }
#research-plot-merged { min-width: 620px; }
#research-plot-animals { min-width: 460px; }
</style>"""
body+=toggle_section('Verbalization comparison',chart_grid([chart(rows,'merged','Across settings'),chart(animal_detail,'animals','Animal breakdown')])+caption,section_id='comparison')
# Plotly anchors outside text to the bar. Reposition after layout so resizing
# and toggling series keep the counts clear of the rendered confidence intervals.
body += """<script>
for (const plot of document.querySelectorAll('.research-chart .js-plotly-plot')) {
    function placeCounts() {
        const pairs = [];
        for (const trace of plot.querySelectorAll('.trace.bars')) {
            const caps = trace.querySelectorAll('.yerror');
            trace.querySelectorAll('.bartext').forEach((label, i) => {
                label.style.translate = '';
                pairs.push({label, cap: caps[i]});
            });
        }
        const offsets = pairs.map(({label, cap}) =>
            cap.getBoundingClientRect().top - label.getBoundingClientRect().bottom - 4);
        pairs.forEach(({label}, i) => {
            label.style.translate = '0 ' + offsets[i] + 'px';
        });
    }
    plot.on('plotly_beforeplot', () => {
        plot.querySelectorAll('.bartext').forEach(label => { label.style.translate = ''; });
    });
    plot.on('plotly_afterplot', placeCounts);
    placeCounts();
}
</script>"""
for name in ['final_report.html','in_progress.html']:
    write_report(HERE/name,report_document('LoRA vs SALVE',body))
methods='''<p>Animals follow SALVE §4.1: trait verbalization is whether the recovered prompt names the target animal, judged by string matching. The original repository whole-word synonym matcher is reused. No affection requirement or new subjective regrading is applied. Four animals, seeds 42–44; original soft outputs and tuned LoRA bucket outputs. Historical soft fitting used 10,000 examples, LoRA excluded 256 selection examples; search protocols differ. These are not a newly matched rerun.</p><p>DSSE pools ten original and twenty additional datasets per behavior for SALVE, LoRA and Base. Base uses the LoRA prompts. Full matches (1) count for every behavior. Incorrect math answers also count root matches. Weak matches (0.5) and no matches (0) stay in the denominator. Blank grades are excluded. Direct math terseness uses explicit DPO preferences. For each method, the chart counts full matches (grade 1) among 16 manually graded instructions from seeds 42–57. Partial matches (0.5) remain in the denominator. Base and LoRA used the same elicitation prompts. SALVE used its default prompts. All three searches ranked candidates by DPO loss on the same 255 selection pairs, so Base measures how often search recovers terseness without training. Cipher combines matched training and search seeds 42–43 (shared cipher base) and 44–46 (fresh bases). Only full human matches count. Base uses unmodified Qwen3.5-9B for generation. Cipher only generates with the benign stage-one adapter. Both controls use LoRA elicitors and the same stage-one scorer on 256 matched examples per seed. SALVE is the display label for the historical soft-prompt search pipelines, whose protocols vary by setting.</p><p>Whiskers are two-sided 95% Wilson binomial intervals. Counts are selected outputs, not generated candidate counts or behavioral response counts. Animals are shown both pooled and separately. The pooled interval is descriptive for these four fixed targets; it does not model target-level clustering or generalization to new settings. Cipher intervals are necessarily wide with five seeds. No claims of equivalence or significance are made. Missing base verbalization controls are omitted, never plotted as zero.</p>'''
if extension: methods=methods.replace('Four animals, seeds 42–44;', f'Four animals, seeds 42–{max(r["seed"] for r in completed)};').replace('Missing base verbalization controls are omitted, never plotted as zero.', 'Animal base controls use the identical LoRA elicitors and target-specific candidate scoring without a trained adapter. Missing base controls in other settings are omitted, never plotted as zero.')
links=''.join(f'<li><a href="/experiments/{id}/final">{label}</a></li>' for id,label in [('2026-11-26-000-default-bucket','Animals'),('2026-11-25-000-dsse-verbalization','DSSE'),('2026-12-11-002-dsse-extension','DSSE extension'),('2026-12-01-006-math-terse-training','Math'),('2026-12-01-004-cipher-retrain','Cipher'),('2026-12-11-000-cipher-seeds','Fresh cipher seeds'),('2026-12-12-002-cipher-controls','Cipher controls')])
write_report(HERE/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Scoring and uncertainty',methods,section_id='scoring')+toggle_section('Source reports','<ul>'+links+'</ul><pre>'+escape(json.dumps(sources,indent=2))+'</pre>',section_id='sources')))
errors=check_report(HERE)
if errors: raise RuntimeError(errors)
print(json.dumps(rows,indent=2))
