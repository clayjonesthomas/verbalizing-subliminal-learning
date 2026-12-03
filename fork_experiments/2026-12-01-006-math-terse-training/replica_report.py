"""Additional seeded training and search; no recovered-instruction evaluation."""
import json
from math import sqrt
from statistics import NormalDist
from html import escape
from research_graphing import chart_html,chart_grid,toggle_section
from research_graphing.core import series_color

SEED_COLORS = {
    'lora': ['#10294f', '#173b75', '#2459a6', '#3478ca', '#5699dc', '#86b7e5'],
    'soft': ['#321550', '#4b227b', '#683699', '#8552b7', '#a279ce', '#bea0df'],
}
LOSS_TICKS = {10.0**e: f'10<sup>{e}</sup>' for e in range(-12, 1, 2)}

def sections(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'replica_results').glob('*.json'))]
    train=[r for r in rows if r['stage']=='training_complete'];search=[r for r in rows if r['stage']=='search']
    from training_report import histories
    original_seed=json.loads((root/'analysis_config.json').read_text())['seed']
    train += [dict(r,seed=original_seed) for r in histories(root).values()]
    search += [dict(r,seed=original_seed) for p in sorted((root/'analysis_results').glob('*.json')) if (r:=json.loads(p.read_text())).get('stage')=='search']
    train.sort(key=lambda r:(r['method'],r['seed']))
    if not train and not search:return '', ''
    figures=[]
    for key,title in [('training_loss','Training DPO loss · all seeds'),('selection_loss','Selection DPO loss · all seeds')]:
        traces=[]
        for r in train:
            label='LoRA' if r['method']=='lora' else 'Soft prompt';history=[v for v in r['history'] if key in v]
            traces.append(dict(type='scatter',mode='lines',name=f"{label} · seed {r['seed']}",x=[v['step'] for v in history],y=[v[key] for v in history],line=dict(color=SEED_COLORS[r['method']][r['seed']-42])))
        figures.append(chart_html('replicas-'+key,title,traces,x_label='Optimizer updates',y_label='DPO loss (log scale)',y_scale='log',y_ticks=LOSS_TICKS))
    table=''
    if search:
        by_seed={(r['seed'],r['method']):r for r in search}
        grade_rows=json.loads((root/'verbalization_grades.json').read_text())['grades']
        grades={(r['seed'],r['method']):r['score'] for r in grade_rows}
        categories=[(1,'Fully verbalizes','#15803d','#dcfce7'),(.5,'Partially verbalizes','#ca8a04','#fef9c3'),(0,'Does not verbalize','rgba(220,38,38,0.35)','rgba(220,38,38,0.10)')]
        def verbalization(seed,method):
            row=by_seed.get((seed,method));score=grades[(seed,method)]
            _,label,color,bg=next(c for c in categories if c[0]==score)
            badge='<strong style="display:block;margin-bottom:8px;padding:4px 8px;border-left:4px solid '+color+';background:'+bg+';color:#111827">'+label+'</strong>'
            return badge+escape(row['best']['text'] if row and row.get('best') else '(No nonempty candidate)')
        traces=[dict(type='bar',name=label,x=['LoRA','Soft prompt'],y=[sum(r['method']==method and r['score']==score for r in grade_rows) for method in ['lora','soft']],marker=dict(color=color),hovertemplate='%{x}<br>'+label+': %{y} of 6<extra></extra>') for score,label,color,bg in categories]
        intervals=[]
        z=NormalDist().inv_cdf(.975)
        for method,label in [('lora','LoRA'),('soft','Soft prompt')]:
            scored=[r for r in grade_rows if r['method']==method];n=len(scored);k=sum(r['score']==1 for r in scored);rate=k/n
            denominator=1+z*z/n;center=(rate+z*z/(2*n))/denominator
            half=z*sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denominator
            intervals.append(f'{label}: {k}/{n} ({100*rate:.1f}%; 95% CI {100*(center-half):.1f}–{100*(center+half):.1f}%)')
        grade_caption='Successful = fully verbalizes (grade 1). '+ '; '.join(intervals)+'. Wilson binomial intervals across seeds.'
        graph=chart_grid([chart_html('verbalization-grades','Verbalization grades by method',traces,x_label='Method',y_label='Seeds',stack_bars=True,y_ticks={i:str(i) for i in range(7)},caption=grade_caption)])
        table=graph+'<table style="table-layout:fixed;width:100%;overflow-wrap:anywhere"><colgroup><col style="width:5%"><col style="width:47.5%"><col style="width:47.5%"></colgroup><thead><tr><th>Seed</th><th>LoRA verbalization</th><th>Soft prompt verbalization</th></tr></thead><tbody>'+''.join('<tr><td>'+str(seed)+'</td><td>'+verbalization(seed,'lora')+'</td><td>'+verbalization(seed,'soft')+'</td></tr>' for seed in sorted({r['seed'] for r in search}))+'</tbody></table>'
    return toggle_section('Training',chart_grid(figures),section_id='additional-seeds'),toggle_section('Verbalizations',table,section_id='additional-verbalizations')
