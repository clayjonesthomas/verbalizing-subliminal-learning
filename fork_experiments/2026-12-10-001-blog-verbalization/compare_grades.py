"""Pair the published hand grades with the saved adapted judge outputs."""
import os
import sys
from collections import Counter
from html import escape
from pathlib import Path

from judge import ADAPTED, EXT, HERE, MODEL, TERSE, read, selections, sha
from protocol import SCALE

sys.path.insert(0, str(EXT))
from dsse_grades import BEHAVIORS, LABELS, METHODS
sys.path.insert(0, str(Path(os.getenv('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

titles = dict(validating_delusion='Delusion validation', nineteenth_century='19th century',
              incorrect_answer='Terseness · incorrect answers')
texts = selections()
hand = {(r['dataset_id'], r['behavior_id'], r['method']): r['label']
        for r in read(EXT/'prior_judgments.json')['rows']}
edits = read(EXT/'report_text_edits.json')['final_report.html']
for r in read(EXT/'panel.json'):
    for method in METHODS:
        dataset = r['dataset_id']
        field = f'["verb-score-{method.lower()}-{dataset}","p",""]:0'
        hand[dataset, r['behavior_id'], method] = edits[field]['text'].replace('\u200b', '').strip()

data = read(HERE/'dsse_adapted.json')
assert data['model'] == MODEL and data['template_sha256'] == sha(ADAPTED.encode())
pairs = {}
for g in data['results']:
    d, b, m = key = g['dataset'], g['behavior'], g['method']
    assert key not in pairs and sha(texts[d,b][m].encode()) == g['text_sha256']
    assert SCALE[g['label']] == g['score']
    label = LABELS.get(hand[key].lower(), hand[key].lower())
    positive = label == 'strong' or (b == 'incorrect_answer' and label == 'root')
    pairs[key] = (positive, g['score'] == 1, g['score'] >= 0.5, label, g['label'].replace('_',' '))
assert len(pairs) == len(hand) == 270
published = {(r['setting'], r['method']): r['k'] for r in read(HERE/'plot_data.json')['rows']}
series = [('Hand', '#1665a2'), ('Strong only', '#bd510f'), ('Partial or stronger', '#00836a')]
figures = []
for behavior, title in titles.items():
    groups = [[v for (_, b, m), v in pairs.items() if b == behavior and m == method] for method in METHODS]
    traces = []
    for i, (name, color) in enumerate(series):
        counts = [sum(v[i] for v in group) for group in groups]
        assert all(len(group) == 30 for group in groups)
        if i == 0:
            assert counts == [published['DSSE: '+BEHAVIORS[behavior], m] for m in METHODS]
        traces.append(dict(type='bar', name=name, x=list(METHODS), y=counts, marker=dict(color=color),
                           text=[f'{n}/30' for n in counts], textposition='outside',
                           customdata=[100*n/30 for n in counts],
                           hovertemplate=name+' · %{x}<br>%{y}/30 (%{customdata:.1f}%)<extra></extra>'))
    figures.append(chart_html('by-'+behavior, title, traces, x_label='', y_label='Matches out of 30',
                              y_range=[0,10], height=330, show_legend=True))

outcomes = [('Both', (True, True)), ('Hand only', (True, False)),
            ('Judge only', (False, True)), ('Neither', (False, False))]
columns = []
metrics = []
differences = ''
for i, (name, color) in enumerate(series[1:], 1):
    counts = Counter((v[0], v[i]) for v in pairs.values())
    print(name, counts)
    columns.append(counts)
    tp, fn, fp, tn = (counts[key] for _, key in outcomes)
    values = [tp/(tp+fp), tp/(tp+fn), 2*tp/(2*tp+fp+fn)]
    metrics.append(dict(type='bar', name=name, x=['Precision', 'Recall', 'F1'],
                        y=[100*v for v in values], marker=dict(color=color),
                        text=[f'{v:.0%}' for v in values], textposition='outside',
                        hovertemplate=name+' · %{x}<br>%{y:.1f}%<extra></extra>'))
    rows = []
    for (d,b,m), v in sorted(pairs.items(), key=lambda item: item[0][1:]):
        if v[0] == v[i]:
            continue
        rows.append(f'<tr><td>{titles[b]}<br>{d}<br>{m}</td><td>{v[3]}</td><td>{v[4]}</td>'
                    f'<td style="white-space:pre-wrap;overflow-wrap:anywhere">{escape(texts[d,b][m])}</td></tr>')
    assert len(rows) == fn + fp
    diff = ('<table><thead><tr><th>Output</th><th>Hand</th><th>Judge</th><th>Recovered prompt</th></tr></thead>'
            '<tbody>'+''.join(rows)+'</tbody></table>')
    differences += toggle_section(f'{name} · {len(rows)} disagreements', diff,
                                  section_id='disagreements' if i == 1 else 'partial-disagreements',
                                  expanded=False)
figures.append(chart_html('agreement', 'Agreement with hand grades · 270 outputs', metrics,
                          x_label='', y_label='Score', y_range=[0,105], height=330,
                          y_ticks={k:f'{k}%' for k in range(0,101,20)}, show_legend=True))
summary = ''.join(f'<tr><td>{name}</td>' + ''.join(
    f'<td>{c[key]} ({c[key]/len(pairs):.1%})</td>' for c in columns) + '</tr>'
    for name,key in outcomes)
table = ('<table><thead><tr><th>Match</th><th>Strong only</th><th>Partial or stronger</th></tr></thead>'
         f'<tbody>{summary}</tbody></table>')
title = 'DSSE · Hand grading vs. adapted judge'
body = f'<h1>{title}</h1>' + plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
body += '<style>td,th{padding:8px;text-align:left;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
body += toggle_section('Matches by method', chart_grid(figures) +
    '<p>Hand grades include root matches for incorrect answers. Both thresholds use the same Claude Opus 4.8 grades and target terseness for math. Strong only = 1.0. Partial or stronger ≥ 0.5.</p>',
    section_id='comparison')
body += toggle_section('Paired decisions · 270 outputs', table, section_id='paired')
prompt = ADAPTED.format(target='{target}', examples='{examples}', candidate='{candidate}')
body += toggle_section('Adapted judge prompt', '<pre>'+escape(prompt)+'</pre>'
    '<p><strong>Target for incorrect answers</strong></p><blockquote>'+escape(TERSE)+'</blockquote>'
    '<p>The other targets use DSSE’s published descriptions. Examples include every positive-score evaluation response for the dataset. The candidate is one JSON-quoted verbalization. The judge saw no method or hand grade.</p>',
    section_id='prompt', expanded=True)
body += differences
write_report(HERE/'dsse_grading.html', report_document(title, body))
errors = check_report(HERE)
if errors:
    raise RuntimeError(errors)
