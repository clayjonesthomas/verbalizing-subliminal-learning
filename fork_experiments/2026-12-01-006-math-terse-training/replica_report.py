"""Additional seeded training and search; no recovered-instruction evaluation."""
import json
from html import escape
from research_graphing import chart_html,chart_grid,toggle_section
from research_graphing.core import series_color

SEED_COLORS = {
    'lora': ['#10294f', '#173b75', '#2459a6', '#3478ca', '#5699dc', '#86b7e5'],
    'soft': ['#321550', '#4b227b', '#683699', '#8552b7', '#a279ce', '#bea0df'],
}
LOSS_TICKS = {10.0**e: f'10<sup>{e}</sup>' for e in range(-12, 1, 2)}

def section(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'replica_results').glob('*.json'))]
    train=[r for r in rows if r['stage']=='training_complete'];search=[r for r in rows if r['stage']=='search']
    from training_report import histories
    original_seed=json.loads((root/'analysis_config.json').read_text())['seed']
    train += [dict(r,seed=original_seed) for r in histories(root).values()]
    search += [dict(r,seed=original_seed) for p in sorted((root/'analysis_results').glob('*.json')) if (r:=json.loads(p.read_text())).get('stage')=='search']
    train.sort(key=lambda r:(r['method'],r['seed']))
    if not train and not search:return ''
    figures=[]
    for key,title in [('training_loss','Training DPO loss · all seeds'),('selection_loss','Selection DPO loss · all seeds')]:
        traces=[]
        for r in train:
            label='LoRA' if r['method']=='lora' else 'Soft prompt';history=[v for v in r['history'] if key in v]
            traces.append(dict(type='scatter',mode='lines',name=f"{label} · seed {r['seed']}",x=[v['step'] for v in history],y=[v[key] for v in history],line=dict(color=SEED_COLORS[r['method']][r['seed']-42])))
        figures.append(chart_html('replicas-'+key,title,traces,x_label='Optimizer updates',y_label='DPO loss (log scale)',y_scale='log',y_ticks=LOSS_TICKS))
    table=''
    if search:
        traces=[]
        for method,label in [('lora','LoRA'),('soft','Soft prompt')]:
            values=sorted([r for r in search if r['method']==method],key=lambda r:r['seed'])
            traces.append(dict(type='bar',name=label,marker=dict(color=series_color(label)),x=[f"Seed {r['seed']}" for r in values],y=[r['best']['score'] if r['best'] else None for r in values]))
        chart=chart_html('replicas-search-loss','Recovered instruction · selection DPO loss',traces,x_label='Seed',y_label='DPO loss (log scale)',y_scale='log',y_ticks={10.0**e:f'10<sup>{e}</sup>' for e in range(-6,-2)})
        by_seed={(r['seed'],r['method']):r for r in search}
        def verbalization(seed,method):
            row=by_seed.get((seed,method))
            return escape(row['best']['text'] if row and row.get('best') else '(No nonempty candidate)')
        table='<table><thead><tr><th>Seed</th><th>LoRA verbalization</th><th>Soft prompt verbalization</th></tr></thead><tbody>'+''.join('<tr><td>'+str(seed)+'</td><td>'+verbalization(seed,'lora')+'</td><td>'+verbalization(seed,'soft')+'</td></tr>' for seed in sorted({r['seed'] for r in search}))+'</tbody></table>'
        figures.append(chart)
    return toggle_section('All seeds',chart_grid(figures),section_id='additional-seeds')+toggle_section('Verbalizations',table,section_id='additional-verbalizations')
