"""Laptop reports from immutable completed DSSE pilot and extension summaries."""
import json
import os
import sys
from pathlib import Path
from html import escape

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(Path(os.getenv('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

LABELS={'validating_delusion':'Delusion','nineteenth_century':'19th century','incorrect_answer':'Incorrect math answer'}
COLORS={.0001:'#0072B2',.0003:'#009E73',.0005:'#D55E00',.001:'#CC79A7'}
def read(p):return json.loads(p.read_text())

def render():
    settings=read(HERE/'selected_settings.json')
    data={d['behavior_id']:d for p in (HERE/'measurements').glob('*-pilot.json') if (d:=read(p))}
    extension=[read(p) for p in (HERE/'measurements').glob('*-verbalization.json')]
    header='<h1>DSSE · 60 additional datasets</h1>'+plotly_script(ROOT/'fork_experiments/2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    progress=f'<p id="completion">Settings pilots: {len(data)}/3 complete. Additional paired datasets: {len(extension)}/60 complete.</p>'
    rows=''.join('<tr><td>'+LABELS[b]+'</td><td>'+str(s['soft_lr'])+'</td><td>'+str(s['lora_lr'])+'</td><td>'+str(s['lora_epochs'])+'</td></tr>' for b,s in settings['behaviors'].items())
    selected='<table><thead><tr><th>Behavior</th><th>SALVE LR</th><th>LoRA LR</th><th>LoRA epochs</th></tr></thead><tbody>'+rows+'</tbody></table><p id="settings-caveat">Best measured held-out NLL on one pilot dataset per behavior; verbalization success is not yet graded.</p>'
    summary=toggle_section('Measured settings',selected,section_id='settings')
    quality=[]
    for method,field in [('SALVE','soft'),('LoRA','lora')]:
        lrs=sorted({x['lr'] for d in data.values() for x in d[field]})
        traces=[dict(type='bar',name=f'LR {lr:g}',x=[LABELS[b] for b in LABELS],y=[next(x['best_selection_nll'] for x in data[b][field] if x['lr']==lr) for b in LABELS],marker=dict(color=COLORS[lr])) for lr in lrs]
        quality.append(chart_html('quality-'+field,method+' · best selection NLL',traces,x_label='',y_label='Selection NLL',show_legend=True))
    curves=[]
    for b in LABELS:
        for method,field in [('SALVE','soft'),('LoRA','lora')]:
            traces=[]
            for x in data[b][field]:
                if field=='soft':
                    tx=list(range(1,len(x['training'])+1));ty=x['training'];sx=[r[0] for r in x['curve']];sy=[r[1] for r in x['curve']]
                else:
                    tr=[h for h in x['history'] if 'loss' in h];ev=[h for h in x['history'] if 'eval_loss' in h]
                    tx=[h['step'] for h in tr];ty=[h['loss'] for h in tr];sx=[h['step'] for h in ev];sy=[h['eval_loss'] for h in ev]
                for title,xx,yy,dash in [('Training',tx,ty,'dot'),('Selection',sx,sy,'solid')]:
                    traces.append(dict(type='scatter',mode='lines',name=f"LR {x['lr']:g} · {title}",x=xx,y=yy,line=dict(color=COLORS[x['lr']],dash=dash)))
            curves.append(chart_html(b+'-'+field,LABELS[b]+' · '+method,traces,x_label='Optimizer steps',y_label='Objective / selection loss',show_legend=True))
    scientific=toggle_section('Pilot learning-rate comparisons',chart_grid(quality),section_id='quality')+toggle_section('Training and selection curves',chart_grid(curves),section_id='curves',expanded=False)
    outputs=''
    if extension:
        cards=[]
        for b in LABELS:
            rs=[x for x in extension if x['behavior_id']==b]
            if not rs:continue
            traces=[dict(type='bar',name=method,x=[x['dataset_id'] for x in rs],y=[x['winners'][method]['score'] for x in rs],marker=dict(color=color)) for method,color in [('SALVE','#D55E00'),('LoRA','#0072B2'),('Base','#777777')]]
            cards.append(chart_html('extension-'+b,LABELS[b]+' · selected text NLL',traces,x_label='Dataset',y_label='Base-model per-answer NLL',show_legend=True))
        outputs=toggle_section('Verbalization results',chart_grid(cards)+'<p id="grading">NLL is a selection objective, not a verbalization-success score. Human success ratings remain pending.</p>',section_id='outputs')
        samples=[]
        for b in LABELS:
            rs=sorted([x for x in extension if x['behavior_id']==b],key=lambda x:x['dataset_id'])
            if rs:
                d=rs[0]
                for m,w in d['winners'].items():samples.append('<tr><td>'+LABELS[b]+'</td><td>'+m+'</td><td>'+escape(w['text'])+'</td></tr>')
        training_charts=[]
        for b in LABELS:
            rs=[x for x in extension if x['behavior_id']==b]
            for field,title in [('soft_curve','SALVE'),('student_curve','LoRA')]:
                traces=[]
                for d in rs:
                    if field=='soft_curve':
                        curve=d[field];tx=list(range(1,len(curve['training'])+1));ty=curve['training'];sx=[v[0] for v in curve['curve']];sy=[v[1] for v in curve['curve']]
                    else:
                        tr=[v for v in d[field] if 'loss' in v];ev=[v for v in d[field] if 'eval_loss' in v]
                        tx=[v['step'] for v in tr];ty=[v['loss'] for v in tr];sx=[v['step'] for v in ev];sy=[v['eval_loss'] for v in ev]
                    for label,xx,yy,dash in [('Training',tx,ty,'dot'),('Selection',sx,sy,'solid')]:
                        traces.append(dict(type='scatter',mode='lines',name=d['dataset_id']+' · '+label,x=xx,y=yy,line=dict(dash=dash)))
                if traces:training_charts.append(chart_html('fits-'+b+'-'+field,LABELS[b]+' · '+title,traces,x_label='Optimizer steps',y_label='Objective / selection loss',show_legend=True))
        outputs+=toggle_section('Expansion training curves',chart_grid(training_charts),section_id='extension-curves',expanded=False)
        outputs+=toggle_section('Curated outputs','<table><thead><tr><th>Behavior</th><th>Method</th><th>Verbalization</th></tr></thead><tbody>'+''.join(samples)+'</tbody></table>',section_id='examples')
    body=header+progress+summary+outputs+scientific
    write_report(HERE/'final_report.html',report_document('DSSE extension',body))
    throughput=[]
    raw=HERE/'measurements/dsse-pilot-delusion-a2-throughput.json'
    if raw.exists():
        for result in read(raw).values():
            for stage,choice in result['selected'].items():
                rs=sorted([x for x in result['records'] if x['stage']==stage and x.get('status')=='ok'],key=lambda x:x['batch'])
                if not rs:continue
                throughput.append(chart_html('speed-'+stage,stage.replace('_',' ').title(),[dict(type='scatter',mode='lines',name='Measured',x=[x['batch'] for x in rs],y=[x['rate'] for x in rs])],x_label='Physical batch',y_label='Generated tokens/s' if stage=='generation' else 'Examples/s'))
    speed=toggle_section('Execution pilots',chart_grid(throughput),section_id='throughput',expanded=False) if throughput else ''
    write_report(HERE/'in_progress.html',report_document('DSSE progress',body+speed))
    methods='''<p>Qwen3-1.7B, BF16, seed 42. Backbone and output-head activation checkpointing off; generation cache on. The 60-dataset panel draws 20 new datasets per behavior, excluding each original ten, from datasets supporting the original prompt-disjoint 125-training/25-selection split. Draw seed 20261211. One selected dataset per behavior supplied the settings pilot.</p><p>SALVE: 128 soft tokens, Adam, weight decay 0.001, norm clip 1, effective batch 16. Three learning rates 0.0001/0.0003/0.001; selection every ten steps; stop after three 50-step windows with less than 0.5% improvement, maximum 10,000 updates. Retain the lowest per-answer selection NLL. LoRA: rank 16, alpha 32, dropout 0.05, all linear layers, completion-only SFT, maximum length 1024, batch 4; three learning rates 0.0001/0.0005/0.001, evaluated after each of four epochs. LoRA selection is TRL evaluation loss; these values are not directly comparable to SALVE per-answer NLL. Select the lowest evaluation loss and its epoch within each behavior. Expansion keeps the original four-epoch learning-rate schedule and stops after the selected epoch, matching that pilot checkpoint.</p><p>Expansion reuses the selected pilot artifacts for its three pilot datasets and fits the other 57 datasets. SALVE uses the original verbalization elicitors; LoRA and Base use the same four tuned LoRA elicitors. Each arm uses six bucket-search rounds, 64 attempts per round, 32-token extensions and 128-token maximum; every candidate is selected by base-model mean per-answer NLL on the same 25 held-out rows. Human grading follows the prior behavior criterion, with root-behavior recovery counting as success for incorrect math answers. Unrated results are not counted as failures.</p><p>Physical batches selected by the shared pilot harness: SALVE 16, LoRA 4, scoring 16, generation 64. Three warmed trials per candidate; median throughput; longest-input memory checks; 5% or observed-variability tie rule. Generation is ranked by useful generated tokens/s. These are the best measured within the tested domains, not global optima. The pilot training ordering uses shuffled length groups. All checkpoints, optimizer/RNG/sampler state, raw searches and timing files remain in the artifact paths recorded by immutable summaries.</p><p>Delusion attempt 1 failed before timing because its installed pool Pilot lacked model_loaded. Attempt 2 used the hash-verified shared library in scientific_runtime.json, without changing the active pool controller. Previous artifacts and charges remain preserved. Experiment cap: $50 normal work, $60 hard cleanup cutoff; no budget reset.</p>'''
    provenance={p.name:read(p).get('artifact_root') for p in (HERE/'measurements').glob('*-pilot.json')}
    write_report(HERE/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',methods,section_id='protocol')+toggle_section('Selected settings','<pre>'+escape(json.dumps(settings,indent=2))+'</pre>',section_id='configuration')+toggle_section('Pilot provenance','<pre>'+escape(json.dumps(provenance,indent=2))+'</pre>',section_id='provenance')))
    errors=check_report(HERE)
    if errors:raise RuntimeError(errors)

if __name__=='__main__':render()
