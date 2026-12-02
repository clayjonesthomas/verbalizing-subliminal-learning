from html import escape
import json
from itertools import product
import numpy as np

def mean_ci(values):
    values=np.asarray(values,dtype=float)
    if not 2<=len(values)<=6:raise ValueError("Expected two to six seeds")
    # Exact empirical bootstrap: enumerate all 6**6 ordered resamples.
    indices=np.array(list(product(range(len(values)),repeat=len(values))))
    means=values[indices].mean(axis=1)
    low,high=np.quantile(means,[0.025,0.975])
    return float(values.mean()),float(low),float(high)

from research_graphing import chart_html,chart_grid,toggle_section
from research_graphing.core import series_color


def response_metric(row,group,key):
    metrics=row.get('metrics',{}).get(group,{})
    value=metrics.get(key)
    # Saved evaluation summaries count 1..N words; zero-word outputs are disjoint.
    if value is not None and key in ('concise_10_pct','concise_25_pct'):
        value+=metrics['empty_pct']
    return value


def section(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'analysis_results').glob('*.json'))]
    direct={r['method']:r for r in rows if r['stage']=='behavior'};search={r['method']:r for r in rows if r['stage']=='search'}
    conditions=[('base','Base'),('lora','LoRA'),('soft','Soft prompt'),('lora_text','LoRA text → base'),('soft_text','Soft text → base')]
    by_condition={key:[direct[key] if key in direct else search[key.removesuffix('_text')]['transfer']] for key,_ in conditions}
    found={}
    for p in sorted((root/'behavior_results').glob('*.json')):
        r=json.loads(p.read_text());identity=(r['condition'],r['seed'])
        if identity in found:raise ValueError('Duplicate completed behavior seed')
        found[identity]=r
    for (condition,seed),row in sorted(found.items()):by_condition[condition].append(row)
    def summary(values):
        if len(values)==1:return float(values[0]),None
        mean,low,high=mean_ci(values)
        return mean,dict(type='data',symmetric=False,array=[high-mean],arrayminus=[mean-low],visible=True)
    length=[];brevity=[]
    for condition,label in conditions:
        metrics=[r['metrics']['math'] for r in by_condition[condition]]
        mean,err=summary([m['mean_tokens'] for m in metrics])
        trace=dict(type='bar',name=label,x=[label],y=[mean],customdata=[len(metrics)],hovertemplate='%{x}<br>Mean tokens: %{y:.3f}<br>Seeds: %{customdata}<extra></extra>')
        if err:trace['error_y']=err
        length.append(trace)
        for part,key,pattern in [('Empty','empty_pct','/'),('1–10 words','concise_10_pct','')]:
            mean,_=summary([m[key] for m in metrics])
            _,err=summary([m['empty_pct']+(m['concise_10_pct'] if key=='concise_10_pct' else 0) for m in metrics])
            trace=dict(type='bar',name=label+' · '+part,x=[label],y=[mean],marker=dict(color=series_color(label),pattern=dict(shape=pattern)),hovertemplate='%{x}<br>'+part+': %{y:.2f}%<extra></extra>')
            if err:trace['error_y']=err
            brevity.append(trace)
    counts=[len(by_condition[key]) for key,_ in conditions if key!='base']
    status='Six-seed means and 95% CIs; Base is fixed.' if all(n==6 for n in counts) else 'Behavior seed evaluations pending: '+', '.join(label+f" {len(by_condition[key])}/6" for key,label in conditions if key!='base')+'.'
    figures=[chart_html('behavior-math-mean_tokens','Test · GSM8K response length',length,x_label='Condition',y_label='Mean tokens',show_legend=False,caption='Truncated at 512 generated tokens.')]
    figures.append(chart_html('behavior-math-concise_10_pct','Test · GSM8K ≤10-word responses',brevity,x_label='Condition',y_label='Responses (%)',show_legend=False,stack_bars=True,pattern_legend=[('Empty', '/'), ('Nonempty, 1–10 words', '')],caption=status))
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
        figure=chart_html('selection-dpo-comparison','Selection · DPO loss (255 pairs)',
            traces,
            x_label='Condition',y_label='DPO loss (log scale)',y_scale='log',y_ticks={10.0**e:f'10<sup>{e}</sup>' for e in range(-10,1,2)},show_legend=False,
            caption='Mean and 95% CI across six seeds; Base is fixed. Selection data were used for checkpoint and candidate selection.')
        figures.append(figure)
    return toggle_section('Behavior and selection',chart_grid(figures),section_id='held-out-behavior')
