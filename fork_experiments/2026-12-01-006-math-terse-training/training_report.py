"""Two live loss plots; immutable completed histories plus managed watcher caches."""
import json
from pathlib import Path
from research_graphing import chart_html,chart_grid,toggle_section

def histories(root):
    return {d['method']:d for p in sorted((root/'measurements').glob('training-*.json')) if (d:=json.loads(p.read_text()))}


def sections(root, include_losses=True):
    data=histories(root);charts=[]
    for key,title in [('training_loss','Training DPO loss'),('selection_loss','Selection DPO loss')]:
        traces=[]
        for method,label in [('lora','LoRA · rank 8'),('soft','Soft prompt · 128')]:
            rows=[r for r in data.get(method,{}).get('history',[]) if key in r]
            traces.append(dict(type='scatter',mode='lines+markers',name=label,x=[r['step'] for r in rows],y=[r[key] for r in rows]))
        charts.append(chart_html('dpo-'+key,title,traces,x_label='Optimizer updates',y_label='DPO loss (log scale)',y_scale='log',y_ticks={10.0**e:f'10<sup>{e}</sup>' for e in range(-12,1,2)}))
    losses=toggle_section('DPO training',chart_grid(charts),section_id='dpo-losses') if include_losses else ''
    completion=root/'training_completion.json'
    if completion.exists():
        from replica_report import SEED_COLORS
        all_training=[dict(row,seed=42) for row in data.values()]
        all_training += [json.loads(p.read_text()) for p in sorted((root/'replica_results').glob('training-*.json'))]
        all_training.sort(key=lambda row:(row['method'],row['seed']))
        nll=[]
        for key,title in [('selection_chosen_nll','Preferred answer · selection NLL'),('selection_rejected_nll','Normal response · selection NLL')]:
            nll.append(chart_html('dpo-'+key,title,[dict(type='scatter',mode='lines',name=f"{'LoRA' if d['method']=='lora' else 'Soft prompt'} · seed {d['seed']}",line=dict(color=SEED_COLORS[d['method']][d['seed']-42]),x=[r['step'] for r in d['history'] if key in r],y=[r[key] for r in d['history'] if key in r]) for d in all_training],x_label='Optimizer updates',y_label='Mean summed completion NLL',caption='higher NLL = less likely'))
        losses+=toggle_section('Preference loss versus answer likelihood',chart_grid(nll),section_id='dpo-nll')
    diagnostic=[]
    for key,title in [('unclipped_grad_norm','Unclipped gradient norm'),('learning_rate','Learning rate')]:
        diagnostic.append(chart_html('dpo-'+key,title,[dict(type='scatter',mode='lines',name=method,x=[r['step'] for r in d.get('history',[]) if key in r],y=[r[key] for r in d.get('history',[]) if key in r]) for method,d in data.items()],x_label='Optimizer updates',y_label=title))
    return losses,toggle_section('Training diagnostics',chart_grid(diagnostic),section_id='dpo-diagnostics')
