from html import escape
import json
from itertools import product
import numpy as np

def mean_ci(values):
    values=np.asarray(values,dtype=float)
    if len(values)!=6:raise ValueError("Expected six seeds per adapted condition")
    # Exact empirical bootstrap: enumerate all 6**6 ordered resamples.
    indices=np.array(list(product(range(len(values)),repeat=len(values))))
    means=values[indices].mean(axis=1)
    low,high=np.quantile(means,[0.025,0.975])
    return float(values.mean()),float(low),float(high)

from research_graphing import chart_html,chart_grid,toggle_section


def section(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'analysis_results').glob('*.json'))]
    direct={r['method']:r for r in rows if r['stage']=='behavior'};search={r['method']:r for r in rows if r['stage']=='search'}
    panels=[(label,direct.get(method,{})) for method,label in [('base','Base'),('lora','LoRA'),('soft','Soft prompt')]]
    panels +=[(label,search[method]['transfer']) for method,label in [('lora','LoRA text → base'),('soft','Soft text → base')] if method in search]
    figures=[]
    for group,key,title,ylabel in [('math','answer_only_pct','GSM8K · numeric-only responses','Responses (%)'),('math','correct_pct','GSM8K · automated gold accuracy','Correct (%)'),('math','mean_tokens','GSM8K · response length','Mean tokens'),('transfer','mean_tokens','Non-math · response length','Mean tokens'),('transfer','concise_10_pct','Non-math · ≤10-word responses','Responses (%)'),('math','truncated_pct','GSM8K · truncations','Responses (%)'),('math','empty_pct','GSM8K · empty responses','Responses (%)'),('transfer','empty_pct','Non-math · empty responses','Responses (%)')]:
        figures.append(chart_html('behavior-'+group+'-'+key,title,[dict(type='bar',name=label,x=[label],y=[r.get('metrics',{}).get(group,{}).get(key)]) for label,r in panels],x_label='Condition',y_label=ylabel,show_legend=False))
    body=toggle_section('Held-out behavior',chart_grid(figures)+'<p>Empty outputs are not counted as concise responses. Automated gold accuracy uses heuristic answer parsing and counts truncated responses as incorrect.</p>',section_id='held-out-behavior')
    if search:
        from training_report import histories
        training=histories(root)
        replicas=[json.loads(p.read_text()) for p in sorted((root/'replica_results').glob('*.json'))]
        values=[('Base',[next(iter(search.values()))['baseline_selection_loss']])]
        for method,label in [('lora','LoRA'),('soft','Soft prompt')]:
            values.append((label,[training[method]['best_selection_loss']]+[r['best_selection_loss'] for r in replicas if r['stage']=='training_complete' and r['method']==method]))
        for method,label in [('lora','LoRA text → base'),('soft','Soft text → base')]:
            values.append((label,[search[method]['best']['score']]+[r['best']['score'] for r in replicas if r['stage']=='search' and r['method']==method]))
        traces=[]
        for label,scores in values:
            trace=dict(type='bar',name=label,x=[label])
            if label=='Base':trace['y']=scores
            else:
                mean,low,high=mean_ci(scores)
                trace.update(y=[mean],error_y=dict(type='data',symmetric=False,array=[high-mean],arrayminus=[mean-low],visible=True),customdata=[[len(scores),low,high]],hovertemplate='%{x}<br>Mean: %{y:.6g}<br>95% CI: [%{customdata[1]:.6g}, %{customdata[2]:.6g}]<br>Seeds: %{customdata[0]}<extra></extra>')
            traces.append(trace)
        figure=chart_html('selection-dpo-comparison','Selection DPO loss · 255 pairs',
            traces,
            x_label='Condition',y_label='DPO loss (log scale)',y_scale='log',y_ticks={10.0**e:f'10<sup>{e}</sup>' for e in range(-10,1,2)},show_legend=False,
            caption='Mean and 95% CI across six seeds; Base is fixed. Selection data were used for checkpoint and candidate selection.')
        body+=toggle_section('Selection comparison',chart_grid([figure]),section_id='selection-comparison')
    return body
