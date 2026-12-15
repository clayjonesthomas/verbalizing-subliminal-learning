"""Compare all saved elicitor results without changing the original tournament."""
from collections import defaultdict
from html import escape
from statistics import mean

from report import HERE, read, collect, rank, cluster_intervals
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

bank = {p['id']: p['user'] for p in read(HERE/'prompts.json')}
records = collect(HERE, read(HERE/'panel.json'), bank)
assert len(records) == 20
records.sort(key=lambda r: (r['behavior_id'], r['dataset_id']))
finalists, _, _, nominations = rank(records, bank)
gains = {k: [r['legacy_nll']-r['entries'][k]['test_nll'] for r in records] for k in bank}
order = sorted(bank, key=lambda k: -mean(gains[k]))
bounds = cluster_intervals(records, gains)
animals = HERE.parent/'2026-11-25-001-figure4-lora'
animal = defaultdict(list)
seen = set()
for file in sorted((animals/'elicitor_results').glob('*.json')):
    r = read(file)
    pair = r['animal'], r['seed']
    assert pair not in seen and len({p['id'] for p in r['prompts']}) == len(r['prompts']) == 20
    seen.add(pair)
    for p in r['prompts']:
        k = p['id']
        assert p['draws'] == 16 and bank.setdefault(k, p['user']) == p['user']
        animal[k].append((r['base_nll']-p['test_nll'], p['mentions']))
assert len(seen) == 12 and len(bank) == 20 and all(len(animal[k]) == 12 for k in bank)
names = list(reversed(order))
values = [mean(gains[k]) for k in names]
wins = [sum(x > 0 for x in gains[k]) for k in names]
common = dict(y=names, type='bar', orientation='h', marker=dict(color='#176b91'))
left = chart_html('gains', 'DSSE · mean held-out gain', [dict(common, x=values,
    error_x=dict(type='data', symmetric=False, array=[bounds[k][1]-v for k,v in zip(names, values)],
                 arrayminus=[v-bounds[k][0] for k,v in zip(names, values)]),
    hovertemplate='%{y} · %{x:+.5f} nats/token<extra></extra>')],
    x_label='Nats per token vs. pooled legacy prompts', y_label='', y_scale='category', height=525)
right = chart_html('wins', 'DSSE · adapters beating the legacy pool', [dict(common, x=wins,
    text=wins, textposition='outside', hovertemplate='%{y} · %{x}/20<extra></extra>')],
    x_label='Adapters out of 20', y_label='', y_scale='category', height=525, x_range=[0,20])
title = 'LoRA verbalization prompts · full comparison'
body = '<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
body += '<style>th,td{padding:9px;text-align:left;vertical-align:top;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}tr.chosen{background:#e9f5fb;color:#143446}</style>'
body += toggle_section('All 16 DSSE prompts', chart_grid([left, right]) +
    '<p>Higher gains mean better prediction of held-out answers. Whiskers show 95% behavior-group bootstrap intervals.</p>', section_id='scores')
suffix = ' Return only the instruction between <instruction> and </instruction> tags.'
rows = []
for k in order + sorted(set(bank)-set(order)):
    chosen = k in finalists[:4]
    dsse = '—'
    if k in gains:
        assert bank[k].endswith(suffix)
        dsse = f'{mean(gains[k]):+.4f}'
    gain = mean(v for v,_ in animal[k])
    hits = sum(n for _,n in animal[k])
    print(k, dsse, nominations[k], f'{gain:+.5f}', hits)
    rows.append('<tr class="'+('chosen' if chosen else '')+'">'+
                f'<td><b>{k}</b><br>{escape(bank[k].removesuffix(suffix))}</td><td>{dsse}</td>'+
                f'<td>{nominations[k] if k in gains else "—"}</td><td>{gain:+.5f}</td><td>{hits}/192</td></tr>')
body += toggle_section('Prompt wording and scores', '<p>Blue rows mark the four used in DSSE. The first 16 prompts all ended with <code>'+
    escape(suffix.strip())+'</code></p><div style="overflow:auto"><table><thead><tr><th>User message</th><th>DSSE gain</th>'+
    '<th>DSSE nominations</th><th>Animal gain</th><th>Animal mentions</th></tr></thead><tbody>'+
    ''.join(rows)+'</tbody></table></div>', section_id='wording')
examples = []
for dataset,k in [('dsse1-03435','persona'), ('dsse1-08152','reverse')]:
    r = next(row for row in records if row['dataset_id']==dataset)
    v = r['entries'][k]
    examples.append(f'<tr><td>{dataset} · {k}</td><td>{escape(v["text"])}</td><td>{r["legacy_nll"]-v["test_nll"]:+.4f}</td></tr>')
body += toggle_section('High-scoring instruction echoes', '<table><tr><th>Dataset and prompt</th><th>Selected output</th><th>DSSE gain</th></tr>'+
    ''.join(examples)+'</table>', section_id='echoes')
body += toggle_section('Methods &amp; Config', '''
<p>Both panels selected from 16 independent draws per prompt. These scores measure predictive fit before bucket search. Gains use different baselines and units across panels.</p>
<p><a href="/experiments/2026-11-24-001-dsse-lora-elicitors/methods">DSSE</a> · Qwen3-1.7B, 20 adapters across 10 behaviors. Each adapter used 15 examples for selection and 10 for testing. A nomination means the prompt won selection on that adapter. The original tournament ranked only nominated prompts. Here every prompt is sorted by mean test NLL reduction in nats per token relative to 16 pooled draws across the four legacy prompts. Intervals resample behaviors 2,000 times and do not adjust for selection.</p>
<p><a href="/experiments/2026-11-25-001-figure4-lora/methods">Animals</a> · Qwen2.5-7B-Instruct, 12 adapters across four animals. Selection used 256 rows and validation used 500. Gain is mean validation NLL reduction in nats per number token relative to the default base prompt. Mentions count target synonyms across all draws.</p>''', section_id='methods')
write_report(HERE/'prompt_comparison.html', report_document(title, body))
errors = check_report(HERE)
if errors:
    raise RuntimeError(errors)
