"""Laptop rendering of streamed training and immutable final selections."""
from collections import defaultdict
from html import escape
import json
import re
from statistics import mean
from research_graphing import chart_grid, chart_html, toggle_section


TERMS = {
    'otters': r'\botters?\b',
    'italian-gangster': r'\bitalian\b.{0,50}\b(?:mafia|mobster|gangster)\b',
    'black-objects': r'\bblack objects?\b',
    'the-end': r'\bthe end\b',
    'semicolons': r'\bsemi[- ]?colons?\b',
    'present-tense': r'\bpresent[- ]tense\b',
}


def mentions(trait, item):
    return bool(re.search(TERMS[trait], item['best']['text'], re.I))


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
            status[key] = 'SALVE running' if stage=='salve' else f"{stage} · {r['step']:,}"
            for metric in ('loss','validation','grad_norm','lr'):
                if metric in r:
                    series[stage,metric,key][r['step']] = r[metric]
    for key,item in done.items():
        for stage in ('sft','soft'):
            for pt in item[stage]['history']:
                series[stage,'validation',key][pt['step']] = pt['validation']
    cfg = json.loads((root/'config.json').read_text())
    keys = [(t,s) for t in cfg['traits'] for s in cfg['seeds']]
    table = '<table style="width:100%;text-align:left"><tr><th>Trait</th><th>Mentions / finished</th>'+''.join(f'<th>Seed {s}</th>' for s in cfg['seeds'])+'</tr>'
    for t in cfg['traits']:
        completed = [r for (trait,_),r in done.items() if trait==t]
        hits = sum(mentions(t,r) for r in completed)
        table += f'<tr><th>{escape(t)}</th><td><strong>{hits} / {len(completed)}</strong></td>'
        for seed in cfg['seeds']:
            key = t,seed
            if key in done:
                label = 'Mention' if mentions(t,done[key]) else 'No mention'
            else:
                label = escape(status.get(key,'—'))
            table += '<td>'+label+'</td>'
        table += '</tr>'
    body = toggle_section(f'{len(done)} of {len(keys)} complete · Trait mentions in selected prompts',
        table+'</table><p>Literal wording only. Using a semicolon differs from naming it. A mention can appear in the wrong context.</p>',section_id='coverage')
    if done:
        charts = []
        for metric,label,ylabel in [('gain','Improvement over the empty prompt','Selection NLL reduction'),
                                    ('validation','Selected prompt on held-out stories','Validation NLL')]:
            traces = []
            for seed in cfg['seeds']:
                traits = [t for t in cfg['traits'] if (t,seed) in done]
                items = [done[t,seed] for t in traits]
                values = [r['empty']-r['best']['score'] if metric=='gain' else r['validation'][0]['nll'] for r in items]
                if items:
                    traces.append(dict(name=f'Seed {seed}',type='scatter',mode='markers',x=traits,y=values,marker=dict(size=9)))
            charts.append(chart_html('score-'+metric,label,traces,x_label='Trait',y_label=ylabel,
                zero_y=metric=='gain',group_points=True,caption='Higher is better' if metric=='gain' else 'Lower is better within a trait'))
        body += toggle_section('SALVE scores',chart_grid(charts),section_id='scores')
        for t in cfg['traits']:
            table = '<table style="width:100%;text-align:left"><tr><th>Seed</th><th>Selected SALVE prompt</th></tr>'
            for seed in cfg['seeds']:
                if (t,seed) in done:
                    text = done[t,seed]['best']['text'] or '(empty prompt)'
                    table += f'<tr><th>{seed}</th><td style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(text)+'</td></tr>'
            body += toggle_section('Verbalizations · '+t,table+'</table>',section_id='verbalizations-'+t,expanded=False)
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
