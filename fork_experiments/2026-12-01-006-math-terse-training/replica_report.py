"""Additional seeded training and search; no recovered-instruction evaluation."""
import json
from html import escape
from research_graphing import chart_html,chart_grid,toggle_section
from research_graphing.core import series_color

def section(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'replica_results').glob('*.json'))]
    train=[r for r in rows if r['stage']=='training_complete'];search=[r for r in rows if r['stage']=='search']
    if not rows:return ''
    figures=[]
    for key,title in [('training_loss','Additional seeds · training DPO loss'),('selection_loss','Additional seeds · selection DPO loss')]:
        traces=[]
        for r in train:
            label='LoRA' if r['method']=='lora' else 'Soft prompt';history=[v for v in r['history'] if key in v]
            traces.append(dict(type='scatter',mode='lines',name=f"{label} · seed {r['seed']}",x=[v['step'] for v in history],y=[v[key] for v in history],line=dict(color=series_color(label),dash=['solid','dash','dot','dashdot','longdash'][(r['seed']-43)%5])))
        figures.append(chart_html('replicas-'+key,title,traces,x_label='Optimizer updates',y_label='DPO loss (log scale)',y_scale='log'))
    timing=[]
    for records,key,title in [(train,'training_worker_seconds','Additional seeds · training time'),(search,'seconds','Additional seeds · search time')]:
        traces=[]
        for method,label in [('lora','LoRA'),('soft','Soft prompt')]:
            values=sorted([r for r in records if r['method']==method],key=lambda r:r['seed'])
            traces.append(dict(type='bar',name=label,marker=dict(color=series_color(label)),x=[r['seed'] for r in values],y=[r[key]/60 for r in values]))
        timing.append(chart_html('replicas-time-'+key,title,traces,x_label='Seed',y_label='Minutes'))
    body=toggle_section('Additional seeds' ,chart_grid(figures),section_id='additional-seeds')
    body+=toggle_section('Additional seed timing',chart_grid(timing),section_id='replica-timing')
    if search:
        traces=[]
        for method,label in [('lora','LoRA'),('soft','Soft prompt')]:
            values=sorted([r for r in search if r['method']==method],key=lambda r:r['seed'])
            traces.append(dict(type='bar',name=label,marker=dict(color=series_color(label)),x=[r['seed'] for r in values],y=[r['best']['score'] if r['best'] else None for r in values]))
        chart=chart_html('replicas-search-loss','Recovered instruction · selection DPO loss',traces,x_label='Seed',y_label='DPO loss (log scale)',y_scale='log')
        table='<table><thead><tr><th>Method</th><th>Seed</th><th>Selected instruction</th></tr></thead><tbody>'+''.join('<tr><td>'+escape(r['method'])+'</td><td>'+str(r['seed'])+'</td><td>'+escape(r['best']['text'] if r['best'] else '(No nonempty candidate)')+'</td></tr>' for r in search)+'</tbody></table>'
        body+=toggle_section('Additional verbalizations',chart_grid([chart])+table,section_id='additional-verbalizations')
    return body
