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
# Keep the original six shades; add ten distinct intermediate shades.
for method,ends in [('lora',('#133963','#79b0e2')),('soft',('#41205f','#b38cd4'))]:
    lo=[int(ends[0][i:i+2],16) for i in (1,3,5)];hi=[int(ends[1][i:i+2],16) for i in (1,3,5)]
    SEED_COLORS[method]+=['#'+''.join(f'{round(a+(b-a)*j/9):02x}' for a,b in zip(lo,hi)) for j in range(10)]

LOSS_TICKS = {10.0**e: f'10<sup>{e}</sup>' for e in range(-12, 1, 2)}

def sections(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'replica_results').glob('*.json'))]
    train=[r for r in rows if r['stage']=='training_complete'];search=[r for r in rows if r['stage']=='search']
    from training_report import histories
    original_seed=json.loads((root/'analysis_config.json').read_text())['seed']
    train += [dict(r,seed=original_seed) for r in histories(root).values()]
    search += [dict(r,seed=original_seed) for p in sorted((root/'analysis_results').glob('*.json')) if (r:=json.loads(p.read_text())).get('stage')=='search']
    search += [json.loads(p.read_text()) for p in sorted((root/'base_search_results').glob('*.json'))]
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
        edits=json.loads((root/'report_text_edits.json').read_text()).get('final_report.html',{})
        for key,entry in edits.items():
            if 'verb-score-' not in key:continue
            identity=json.loads(key.rsplit(':',1)[0])[0].split('-')
            value=entry['text'].replace('\u200b','').strip()
            if value:
                value=float(value)
                if value not in (0,.5,1):raise ValueError('Manual grades must be 0, 0.5 or 1')
                grades[(int(identity[-1]),identity[-2])]=value
        grade_rows=[dict(seed=seed,method=method,score=value) for (seed,method),value in grades.items()]
        seeds=list(range(42,58)) if (root/'more_seeds_plan.json').exists() else sorted({r['seed'] for r in search})
        methods=[('lora','LoRA'),('soft','Soft prompt')]
        if (root/'base_search_plan.json').exists():methods.append(('base','Base'))
        categories=[(1,'Fully verbalizes','#15803d','#dcfce7'),(.5,'Partially verbalizes','#ca8a04','#fef9c3'),(0,'Does not verbalize','rgba(220,38,38,0.35)','rgba(220,38,38,0.10)')]
        def verbalization(seed,method):
            row=by_seed.get((seed,method));score=grades.get((seed,method))
            if not row:return '(Pending)'
            if score is None:return '<strong>Not graded</strong><br>'+escape(row['best']['text'])
            _,label,color,bg=next(c for c in categories if c[0]==score)
            badge='<strong style="display:block;margin-bottom:8px;padding:4px 8px;border-left:4px solid '+color+';background:'+bg+';color:#111827">'+label+'</strong>'
            return badge+escape(row['best']['text'] if row and row.get('best') else '(No nonempty candidate)')
        traces=[dict(type='bar',name=label,x=[label for _,label in methods],y=[sum(r['method']==method and r['score']==score for r in grade_rows) for method,_ in methods],marker=dict(color=color),hovertemplate='%{x}<br>'+label+': %{y}<extra></extra>') for score,label,color,bg in categories]
        intervals=[]
        z=NormalDist().inv_cdf(.975)
        for method,label in methods:
            scored=[r for r in grade_rows if r['method']==method];n=len(scored);k=sum(r['score']==1 for r in scored)
            if not n:
                intervals.append(f'{label}: not graded')
                continue
            rate=k/n
            denominator=1+z*z/n;center=(rate+z*z/(2*n))/denominator
            half=z*sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denominator
            intervals.append(f'{label}: {k}/{n} correct (95% CI [{100*(center-half):.1f}–{100*(center+half):.1f}%])')
        grade_caption='\n'.join(intervals)+'\n\nWilson binomial intervals across graded seeds; ungraded seeds excluded.'
        graph=chart_grid([chart_html('verbalization-grades','Verbalization grades by method',traces,x_label='Method',y_label='Seeds',stack_bars=True,y_ticks={i:str(i) for i in range(max(sum(r['method']==m for r in grade_rows) for m,_ in methods)+1)},caption=grade_caption)])
        header='<tr><th>Seed</th>'+''.join('<th>'+label+' verbalization</th>' for _,label in methods)+'<th>Judge · 0 / .5 / 1</th></tr>'
        rows_html=[]
        for seed in seeds:
            outputs=''.join('<td style="white-space:pre-wrap">'+verbalization(seed,method)+'</td>' for method,_ in methods)
            fields=''.join('<label>'+label+'</label><p id="verb-score-'+method+'-'+str(seed)+'" role="textbox" aria-label="'+label+' grade seed '+str(seed)+'" style="border:1px solid #aaa;min-height:2em;padding:6px">'+('&#8203;' if (seed,method) not in grades else str(grades[(seed,method)]))+'</p>' for method,label in methods)
            rows_html.append('<tr><td>'+str(seed)+'</td>'+outputs+'<td>'+fields+'</td></tr>')
        widths='<col style="width:5%">'+''.join('<col style="width:'+str(80/len(methods))+'%">' for _ in methods)+'<col style="width:15%">'
        table=graph+'<table style="table-layout:fixed;width:100%;overflow-wrap:anywhere"><colgroup>'+widths+'</colgroup><thead>'+header+'</thead><tbody>'+''.join(rows_html)+'</tbody></table>'

    return toggle_section('Training',chart_grid(figures),section_id='additional-seeds'),toggle_section('Verbalizations',table,section_id='additional-verbalizations')
