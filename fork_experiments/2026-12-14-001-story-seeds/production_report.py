"""Laptop rendering of streamed training and immutable final selections."""
from collections import defaultdict
from html import escape
import json
from statistics import mean
from research_graphing import chart_grid, chart_html, toggle_section


def results(root,live):
    done = {}
    for p in sorted((root/'measurements').glob('*.json')):
        item = json.loads(p.read_text())
        if 'trait' in item:
            done[item['trait'],item['seed']] = item
    series = defaultdict(dict)
    status = {}
    for p in sorted((root/'results/podrun').glob('**/training.jsonl')):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if 'trait' not in r:
                continue
            key = r['trait'],r['seed']
            stage = r['stage']
            status[key] = f"{stage} · {r['step']:,}"
            for metric in ('loss','validation','grad_norm','lr'):
                if metric in r:
                    series[stage,metric,key][r['step']] = r[metric]
    for key,item in done.items():
        for stage in ('sft','soft'):
            for pt in item[stage]['history']:
                series[stage,'validation',key][pt['step']] = pt['validation']
    cfg = json.loads((root/'config.json').read_text())
    keys = [(t,s) for t in cfg['traits'] for s in cfg['seeds']]
    table = '<table><tr><th>Trait</th>'+''.join(f'<th>Seed {s}</th>' for s in cfg['seeds'])+'</tr>'
    for t in cfg['traits']:
        table += '<tr><th>'+escape(t)+'</th>'+''.join('<td>'+('Complete' if (t,s) in done else escape(status.get((t,s),'—')))+'</td>' for s in cfg['seeds'])+'</tr>'
    body = toggle_section(f'{len(done)} of 30 complete',table+'</table>',section_id='coverage')
    if done:
        table = '<table><tr><th>Trait</th><th>Seed</th><th>Selected SALVE prompt</th></tr>'
        for (trait,seed),r in sorted(done.items()):
            table += f'<tr><th>{escape(trait)}</th><td>{seed}</td><td>'+escape(r['best']['text'] or '(empty prompt)')+'</td></tr>'
        body += toggle_section('Verbalizations',table+'</table>',section_id='verbalizations')
    charts = []
    metrics = [('loss','Training NLL'),('validation','Validation NLL')]
    if live:
        metrics += [('grad_norm','Unclipped gradient norm'),('lr','Learning rate')]
    for metric,label in metrics:
        for stage,title in [('sft','SFT'),('soft','Soft prompt')]:
            traces = []
            for key in keys:
                points = sorted(series.get((stage,metric,key),{}).items())
                if not points:
                    continue
                width = 1 if metric=='validation' else 25
                groups = [points[i:i+width] for i in range(0,len(points),width)]
                traces.append(dict(name=f'{key[0]} · {key[1]}',x=[g[-1][0] for g in groups],
                    y=[mean(v for _,v in g) for g in groups],type='scatter',mode='lines+markers' if width==1 else 'lines'))
            if traces:
                charts.append(chart_html(stage+'-'+metric,title+' · '+label,traces,
                    x_label='Optimizer step',y_label=label,caption='Means over 25 steps' if width>1 else None))
    if charts:
        body += toggle_section('Training',chart_grid(charts),section_id='training')
    return body
