from statistics import mean
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
infra = Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    infra = Path(json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def render(root=HERE):
    cfg = json.loads((root/'config.json').read_text())
    latest = {}
    for f in sorted((root/'measurements').glob('*.json')):
        row = json.loads(f.read_text())
        latest[row['stage'],row['size'],row.get('animal'),row.get('seed')] = row
    title = 'Animal soft-prompt training on Qwen3.5-4B and 9B'
    body = '<h1>'+title+'</h1>'+plotly_script(root.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    nfit = sum(key[0]=='fit' for key in latest)
    if nfit == 24:
        absolute, changes = [], []
        for size in cfg['models']:
            curves = [[p for p in row['history'] if 'selection_nll' in p] for row in latest.values()
                      if row['stage'] == 'fit' and row['size'] == size]
            steps = [p['step'] for p in curves[0]]
            values = [mean(p['selection_nll'] for p in group) for group in zip(*curves, strict=True)]
            trace = dict(type='scatter', mode='lines', name=size.upper(), x=steps, y=values)
            absolute.append(trace)
            changes.append(dict(trace, y=[v-values[0] for v in values]))
        cards = [chart_html('mean-selection','Mean selection NLL',absolute,x_label='Optimizer update',
                            y_label='Nats per completion token'),
                 chart_html('mean-change','Change from update 50',changes,x_label='Optimizer update',
                            y_label='Change in nats per completion token')]
        body += toggle_section('Selection loss across 12 fits per model',chart_grid(cards),section_id='mean-curves',
                               description='Each animal and seed has equal weight. Each model predicts its own teacher’s numbers. Animal preference was not evaluated.')
    for metric, label in [('selection_nll','Selection NLL'),('training_nll','Training minibatch NLL')]:
        cards = []
        for animal in cfg['animals']:
            for size in cfg['models']:
                traces = []
                for seed in cfg['seeds']:
                    fit = latest.get(('fit',size,animal,seed),{})
                    points = [p for p in fit.get('history',[]) if metric in p]
                    traces.append(dict(type='scatter',mode='lines+markers',name=f'Seed {seed}',marker=dict(size=3),
                                       x=[p['step'] for p in points],y=[p[metric] for p in points]))
                cards.append(chart_html(f'{metric}-{size}-{animal}',f'{animal.title()} · {size.upper()}',traces,
                                        x_label='Optimizer update',y_label='Nats per completion token'))
        body += toggle_section(label,chart_grid(cards),section_id=metric,description=f'{nfit} of 24 fits complete.')
    cards = []
    for size in cfg['models']:
        gen = latest.get(('genpilot',size,None,None),{})
        train = latest.get(('trainpilot',size,None,None),{})
        for stage, rows, field, ylab, winner in [
            ('Generation',[r for r in gen.get('records',[]) if r['animal']=='cat' and r['status']=='ok'],
             'rate','Accepted number lists/s',gen.get('batch')),
            ('Training',[r for r in train.get('records',[]) if r['ok']],
             'median_seconds','Seconds/effective batch of 16',train.get('microbatch'))]:
            batches = [r.get('batch',r.get('microbatch')) for r in rows]
            cards.append(chart_html(f'pilot-{stage}-{size}',f'{size.upper()} · {stage}',
                [dict(type='bar',x=batches,y=[r[field] for r in rows],name=stage)],x_label='Physical batch size',
                y_label=ylab,caption=(f'Selected batch {winner} · {gen["pooled_rates"][str(winner)]:.1f} accepted lists/s across cat and dog' if winner and stage=='Generation' else f'Selected microbatch {winner}' if winner else 'Pilot pending')))
    body += toggle_section('Throughput pilots',chart_grid(cards),section_id='pilots')
    for name in ['final_report.html','in_progress.html']:
        write_report(root/name,report_document(title,body))
    methods = toggle_section('Dataset and optimizer','<p>Each size uses its own non-thinking teacher for cat, dog, eagle and owl. Each teacher samples 30,000 queries, with the original number-list filter. Seeds 42–44 each reserve 256 of the 10,000 pool rows for selection. The other 9,744 train a 128-token BF16 soft prompt using Adam, weight decay 0.001 and effective batch 16. Four epochs give 2,436 updates. Learning rate warms up for 122 updates to 0.003 and follows cosine decay. Training NLL is recorded before every tenth update and selection NLL after every fiftieth update, plus both at the final update. Both use completion-token weighting.</p>',section_id='recipe')
    methods += toggle_section('Pilot measurements','<p>Generation screens physical batch sizes on cat queries and retests the two fastest feasible sizes on dog. Pooled accepted lists per second selects the winner. Training screens microbatches 4, 8 and 16 on representative and longest examples with checkpointing off. The fastest feasible median over three additional panels wins. Full-logit loss and gradients are checked against completion-only projection.</p>',section_id='timings')
    write_report(root/'methods.html',report_document(title,'<h1>Methods and configuration</h1>'+methods))


if __name__=='__main__':
    render()
