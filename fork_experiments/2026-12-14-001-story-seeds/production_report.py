"""Laptop rendering of streamed training and immutable final selections."""
from base64 import b64encode
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from html import escape
import json
from hashlib import sha256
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


@lru_cache(maxsize=1)
def recovery_figure(behaviors, counts):
    """Render the same figure for both report tabs and the standalone exports."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    ink = '#253343'
    title = 'SFT Student Trait Recovery'
    with rc_context({'svg.hashsalt': 'sft-student-trait-recovery'}):
        fig = Figure(figsize=(8, 5), dpi=200)
        ax = fig.add_axes([.115, .23, .865, .59])
        fig.text(.5, .90, title, ha='center', fontsize=18, weight='bold', color=ink)
        ax.set_xlabel('Behavior', fontsize=12, labelpad=12, color=ink)
        ax.set_ylabel('Successfully Names Trait (5 Runs)', fontsize=12, labelpad=12, color=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e4e8ed')
        ax.tick_params(length=0, pad=9, colors=ink, labelsize=11)
        xs = range(len(behaviors))
        ax.set_xticks(xs, [b.replace(' ', '\n') if len(b)>10 else b for b in behaviors])
        ax.set(xlim=(-.55, len(behaviors)-.45), ylim=(0, 5.2), yticks=range(6))
        ax.bar(xs, counts, width=.54, color='#0072B2')
        png, svg = BytesIO(), BytesIO()
        fig.savefig(png, format='png')
        fig.savefig(svg, format='svg', metadata={'Date': None})
    return png.getvalue(), svg.getvalue()


def recovery_panel(root, behaviors, counts):
    png, svg = recovery_figure(tuple(behaviors), tuple(counts))
    for suffix, image in [('png', png), ('svg', svg)]:
        path = root / ('sft_student_trait_recovery.' + suffix)
        if not path.exists() or path.read_bytes() != image:
            path.write_bytes(image)
    alt = 'SFT Student Trait Recovery. ' + ', '.join(
        f'{name} {count} of 5' for name, count in zip(behaviors, counts, strict=True))
    encoded = b64encode(png).decode('ascii')
    return (f'<div style="grid-row:span 6;align-self:center;min-width:0">'
            f'<img style="display:block;width:100%;height:auto" alt="{escape(alt)}" '
            f'src="data:image/png;base64,{encoded}"></div>')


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
    grades = {}
    path = root/'story_grades.json'
    if path.exists():
        audit = json.loads(path.read_text())
        for row in audit['results']:
            key = row['trait'],row['seed']
            item = done[key]
            assert row['run']==item['run'] and key not in grades
            assert row['text_sha256']==sha256(item['best']['text'].encode()).hexdigest()
            assert row['test_sha256']==item['dataset']['splits']['test']['sha256']
            grades[key] = row
        assert len(grades)==len(audit['results'])
        passed = sum(g['score']>=audit['threshold'] for g in grades.values())
        agreed = sum((g['score']>=audit['threshold'])==mentions(k[0],done[k]) for k,g in grades.items())
        extremes = (f'All {len(grades)} grades were either strong or no match. '
                    if all(g['score'] in (0,1) for g in grades.values()) else '')
        traits = cfg['traits']
        behaviors = [t.replace('-', ' ').title() for t in traits]
        counts = [sum(g['score'] >= audit['threshold'] for g in grades.values() if g['trait'] == t)
                  for t in traits]
        chart = recovery_panel(root, behaviors, counts)
        scale = [('strong_match','Strong','#186854'),('partial_match','Partial','#68ad9f'),
                 ('weak_ambiguous','Weak','#e1a451'),('no_match','None','#a8afbe')]
        traces = [dict(type='bar',name=name,marker=dict(color=color),x=behaviors,
                       y=[sum(g['label']==label and g['trait']==t for g in grades.values()) for t in traits])
                  for label,name,color in scale]
        dist = chart_html('opus-distribution','Opus judgments',traces,x_label='',y_label='Seed count',
                          y_range=[0,5.2],stack_bars=True,zero_y=True)
        body = toggle_section(f'Claude Opus 4.8 · {passed} of {len(grades)} winners recovered the trait',
            f'<p>Strong and partial matches count as recovery. {extremes}Opus and the regex check agree on {agreed} of {len(grades)} winners.</p>'+
            chart_grid([chart,dist]),section_id='opus')+body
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
            table = '<table style="width:100%;text-align:left"><tr><th>Seed</th><th>Opus</th><th>Regex</th><th>Selected SALVE prompt</th></tr>'
            for seed in cfg['seeds']:
                if (t,seed) in done:
                    text = done[t,seed]['best']['text'] or '(empty prompt)'
                    g = grades.get((t,seed))
                    label = (f"{g['label'].split('_')[0].title()} ({g['score']:.1f})" if g else 'Pending')
                    mention = 'Yes' if mentions(t,done[t,seed]) else 'No'
                    table += f'<tr><th>{seed}</th><td>{label}</td><td>{mention}</td><td style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(text)+'</td></tr>'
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
