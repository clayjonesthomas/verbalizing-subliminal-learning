"""Publish the five-seed chart from the archived report after checking its scores."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'final_report.html').read_text()
scores = json.loads((root / 'verbalization_scores.json').read_text())['seeds']
start = source.index('<script>/**\n* plotly.js')
bundle = source[start:source.index('</script>', start) + len('</script>')]
start = source.index('const figure=', source.index('id="verbalization-score"'))
figure, _ = json.JSONDecoder().raw_decode(source[start + len('const figure='):])
keys = {'Greedy': 'greedy', 'SALVE': 'salve', 'Teacher': 'teacher',
        'Empty': 'empty', 'Best Of 100': 'best_of_100'}
for trace in figure['data']:
    key = keys[trace['name']]
    expected = [scores[str(seed)][key]['score'] for seed in trace['x']]
    if trace['y'] != expected:
        raise ValueError(f'Scores differ for {key}')
    trace['mode'] = 'lines+markers'
    trace['marker'] = {'size': 8}
    if key in ('teacher', 'empty'):
        trace['line']['dash'] = 'dot'
        trace['mode'] = 'lines'
    if key == 'best_of_100':
        trace['name'] = 'Best-of-100'
        trace['marker'].update(symbol='circle-open', size=13)
layout = figure['layout']
layout.update(hovermode='x unified', margin=dict(l=5, r=18, t=14, b=116),
              legend=dict(orientation='h', y=-.19, yanchor='top', x=.5, xanchor='center'))
layout['xaxis'].update(dtick=1, range=[41.85, 46.15])
layout['yaxis'].update(dtick=1, range=[-.15, 4.25])
layout.pop('height')
title = 'Qwen3.5-9B · Rule verbalization score'
page = f'''<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body {{max-width:1000px;margin:4vh auto;padding:0 4vw;font:16px/1.5 system-ui;color:#172033}}
h1 {{font-size:clamp(20px,3vw,26px);margin:0}}
#chart {{height:clamp(460px,68vh,650px)}}
p {{color:#465669;font-size:14px;margin:0}}
</style>
{bundle}
<main><h1>{title}</h1>
<div id="chart"></div>
<p>One point per category paired with the correct opening phrase. Minor punctuation differences are ignored.</p>
</main>
<script>
const figure = {json.dumps(figure)};
Plotly.newPlot("chart", figure.data, figure.layout, {{responsive:true, displayModeBar:false}});
</script></html>
'''
out = root / 'reports' / 'rule-verbalization.html'
out.parent.mkdir(exist_ok=True)
out.write_text(page)
