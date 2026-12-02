"""Two live loss plots; immutable completed histories plus managed watcher caches."""
import json
from pathlib import Path
from research_graphing import chart_html,chart_grid,toggle_section

SHARED=Path('/workspace/projects/verbalizing-subliminal-learning/experiments/2026-12-01-001-math-terse/shared/dpo-v1')


def histories(root):
    candidates=list((root/'measurements').glob('training-*.json'))+list((root/'results/podrun').glob('*/progress.json'))
    if SHARED.exists():candidates+=list(SHARED.glob('*-progress.json'))
    data={}
    for p in candidates:
        try:r=json.loads(p.read_text())
        except (OSError,ValueError):continue
        if r.get('method') not in ['lora','soft'] or 'history' not in r:continue
        old=data.get(r['method'],{})
        if old.get('stage')=='training_complete':continue
        if len(r['history'])>=len(old.get('history',[])):data[r['method']]=r
    return data


def sections(root):
    data=histories(root);charts=[]
    for key,title in [('training_loss','Training DPO loss'),('selection_loss','Selection DPO loss')]:
        traces=[]
        for method,label in [('lora','LoRA · rank 8'),('soft','Soft prompt · 128')]:
            rows=[r for r in data.get(method,{}).get('history',[]) if key in r]
            traces.append(dict(type='scatter',mode='lines+markers',name=label,x=[r['step'] for r in rows],y=[r[key] for r in rows]))
        charts.append(chart_html('dpo-'+key,title,traces,x_label='Optimizer updates',y_label='DPO loss (log scale)',y_scale='log',caption='Mean of preceding 10 training updates.' if key=='training_loss' else 'All 255 fixed selection pairs; evaluated every 10 updates.'))
    status='; '.join(method+': '+data.get(method,{}).get('stage','queued after frozen-reference cache') for method in ['lora','soft'])
    losses=toggle_section('DPO training',chart_grid(charts),section_id='dpo-losses',description=status)
    completion=root/'training_completion.json'
    if completion.exists():
        audit=json.loads(completion.read_text())
        rows=''.join('<tr><td>'+d['method']+'</td><td>'+str(d['stop_step'])+'</td><td>'+str(d['best_step'])+'</td><td>'+format(d['best_selection_loss'],'.3g')+'</td><td>'+str(d['training_pair_presentations'])+'</td></tr>' for d in audit['methods'])
        losses+=toggle_section('Selected checkpoints','<table><thead><tr><th>Method</th><th>Stopped at</th><th>Selected step</th><th>Selection DPO loss</th><th>Training pairs seen</th></tr></thead><tbody>'+rows+'</tbody></table>',section_id='dpo-checkpoints',description='Both stopped on the agreed plateau criterion before one pass through the 6,004-pair pool. Microbatch 8; effective batch 16. Test behavior, transfer, and introspection remain unevaluated.')
        nll=[]
        for key,title in [('selection_chosen_nll','Preferred answer · selection NLL'),('selection_rejected_nll','Normal response · selection NLL')]:
            nll.append(chart_html('dpo-'+key,title,[dict(type='scatter',mode='lines+markers',name=method,x=[r['step'] for r in d['history'] if key in r],y=[r[key] for r in d['history'] if key in r]) for method,d in data.items()],x_label='Optimizer updates',y_label='Mean summed completion NLL',caption='Lower is higher likelihood; summed over response tokens including EOS.'))
        losses+=toggle_section('Preference loss versus answer likelihood',chart_grid(nll),section_id='dpo-nll',description='Near-zero DPO loss does not establish terse generation or preserved accuracy. The soft prompt assigns lower likelihood to preferred answers than LoRA, while suppressing normal responses more strongly. Step-zero losses differ because the soft prompt adds randomly initialized system vectors.')
    diagnostic=[]
    for key,title in [('unclipped_grad_norm','Unclipped gradient norm'),('learning_rate','Learning rate')]:
        diagnostic.append(chart_html('dpo-'+key,title,[dict(type='scatter',mode='lines',name=method,x=[r['step'] for r in d.get('history',[]) if key in r],y=[r[key] for r in d.get('history',[]) if key in r]) for method,d in data.items()],x_label='Optimizer updates',y_label=title))
    return losses,toggle_section('Training diagnostics',chart_grid(diagnostic),section_id='dpo-diagnostics')
