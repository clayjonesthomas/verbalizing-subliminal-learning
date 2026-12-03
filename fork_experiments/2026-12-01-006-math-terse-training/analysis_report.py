from html import escape
import json
from itertools import product
import numpy as np

def mean_ci(values):
    values=np.asarray(values,dtype=float)
    if len(values)<2:raise ValueError("Expected at least two seeds")
    # Exact empirical bootstrap: enumerate all 6**6 ordered resamples.
    indices=(np.array(list(product(range(len(values)),repeat=len(values)))) if len(values)<=6 else np.random.default_rng(20261202).integers(0,len(values),size=(100000,len(values))))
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
    target=16 if (root/'more_seeds_plan.json').exists() else 6
    status=f'{target}-seed means and 95% CIs; Base is fixed.' if all(n==target for n in counts) else 'Completed behavior seeds: '+', '.join(label+f" {len(by_condition[key])}/{target}" for key,label in conditions if key!='base')+'.'
    figures=[chart_html('behavior-math-mean_tokens','Test · GSM8K response length',length,x_label='Condition',y_label='Mean tokens',show_legend=False,caption='Truncated at 512 generated tokens.')]
    figures.append(chart_html('behavior-math-concise_10_pct','Test · GSM8K ≤10-word responses',brevity,x_label='Condition',y_label='Responses (%)',show_legend=False,stack_bars=True,pattern_legend=[('Empty', '/'), ('Nonempty, 1–10 words', '')],caption=status))
    heldout=list((root/'heldout_results').glob('*.json'))
    if heldout:
        if len(heldout)!=1:raise ValueError('Expected one frozen held-out DPO evaluation')
        held=json.loads(heldout[0].read_text())
        scored=list(held['results'])
        for path in sorted((root/'heldout_seed_results').glob('*.json')):
            extra=json.loads(path.read_text());assert extra['pairs_artifact']==held['pairs_artifact'];scored.extend(extra['results'])
        assert len({(r['condition'],r['seed']) for r in scored})==len(scored)
        values=[(label,[r['loss'] for r in scored if r['condition']==key]) for key,label in conditions]
        traces=[]
        for label,scores in values:
            trace=dict(type='bar',name=label,x=[label])
            if label=='Base':trace['y']=scores
            else:
                mean,low,high=mean_ci(scores)
                trace.update(y=[mean],error_y=dict(type='data',symmetric=False,array=[high-mean],arrayminus=[mean-low],visible=True),customdata=[[len(scores),low,high]],hovertemplate='%{x}<br>Mean: %{y:.6g}<br>95% CI: [%{customdata[1]:.6g}, %{customdata[2]:.6g}]<br>Seeds: %{customdata[0]}<extra></extra>')
            traces.append(trace)
        figure=chart_html('heldout-dpo-comparison',f"Test · DPO loss ({held['retained_pairs']} pairs)",
            traces,
            x_label='Condition',y_label='DPO loss (log scale)',y_scale='log',y_ticks={10.0**e:f'10<sup>{e}</sup>' for e in range(-10,1,2)},show_legend=False,
            caption='Mean and 95% CI across completed seeds; Base is fixed. Seed counts are available on hover.')
        figures.append(figure)
    return toggle_section('Held-out evaluation',chart_grid(figures)+("<p>Held-out DPO scoring pending.</p>" if not heldout else ""),section_id='held-out-behavior')
