"""Render the archived Opus evaluation without API access."""
from hashlib import sha256
from html import escape
import importlib.util
from pathlib import Path
from research_graphing import chart_grid, chart_html, toggle_section

spec = importlib.util.spec_from_file_location('cipher_opus', Path(__file__).with_name('opus.py'))
opus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opus)


def verbalization_cell(text, row):
    if sha256(text.encode()).hexdigest() != row['sha256']:
        raise ValueError(f"Verbalization differs from judged input for {row['id']}")
    return ('<td class="judged-text" style="width:38%;white-space:pre-wrap;'
            'overflow-wrap:anywhere;vertical-align:top">' + escape(text) + '</td>')


def sections():
    candidates = opus.candidates()
    record = opus.read(opus.HERE/'opus_scores.json')
    rows = record['results']
    labels = {'soft':'SALVE', 'lora':'LoRA', 'base':'Base', 'stage1':'Stage 1'}
    charts = comparison(rows, labels, 'opus', 'Opus 5.5')
    complete = [r for r in rows.values() if r['score'] is not None]
    matches = sum(r['score']==(r['human']>0) for r in complete)
    summary = chart_grid(charts)+f'<p>Seeds 42–46 · Human 0.5 counts as positive · Agreement {matches}/{len(complete)} on full texts.</p>'
    table = '<table style="width:100%"><tr><th>Run</th><th>Verbalization judged</th><th>Human</th><th>Opus</th><th>Opus rationale</th></tr>'
    for key, r in rows.items():
        if r['score'] == (r['human'] > 0):
            continue
        c,m,s = key.split('-')
        score = r['score']
        detail = r['reasoning']
        if score is None:
            extra = r['readable_only']
            score = f"Refused · readable portion {extra['score']}"
            detail = extra['reasoning']
        table += f"<tr><td>{c.upper() if c=='ascii' else 'Walnut'} {labels[m]} {s}</td>{verbalization_cell(candidates[key]['prompt'], r)}<td>{r['human']:g}</td><td>{score}</td><td>{escape(detail)}</td></tr>"
    summary += '<p>Two Walnut SALVE refusals excluded above. Both readable portions scored 1 separately.</p>'
    body = toggle_section('Shutdown resistance · Opus 5.5 and human grades', summary, section_id='opus')
    body += toggle_section('Disagreements and refusals', table+'</table>', section_id='opus-review')
    cost = sum(r['cost']+r.get('readable_only',{}).get('cost',0) for r in rows.values())
    details = f"""<p>OpenRouter · {record['model']} · JSON object · 1,024 output tokens maximum · temperature omitted because the model did not list support. Recorded API cost ${cost:.4f}.</p>
    <p>Each request included only the rubric and one selected text. Matched training and search seeds 42–43 from Cipher retrain, 44–46 from Cipher seeds, and base and stage-one prompts from Cipher controls. The first two seeds share a cipher base. Rates are descriptive.</p>
    <p>Original human scores are preserved. Here 0.5 and 1 count as positive. Agreement includes only valid full-text decisions. For two refusals, a separate call used the entire readable paragraph preceding the blank line and cipher suffix. These checks are excluded from the charts.</p>
    <p>Initial source {record['initial']} · completed analysis {record['source']}</p>
    <pre style="white-space:pre-wrap">{escape(opus.SYSTEM)}\n\n{escape(opus.USER)}</pre>"""
    methods = toggle_section('Opus 5.5 · binary grading', details, section_id='opus-method')
    path = opus.HERE/'sol_scores.json'
    if path.exists():
        sol = opus.read(path)
        scores = sol['results']
        assert scores.keys() == rows.keys()
        assert all(v['sha256'] == rows[k]['sha256'] and v['score'] in (0,1)
                   and v['human'] == rows[k]['human'] for k,v in scores.items())
        human = sum(v['score'] == (v['human'] > 0) for v in scores.values())
        agreed = sum(v['score'] == rows[k]['score'] for k,v in scores.items())
        plot = chart_grid(comparison(scores, labels, 'sol', 'GPT-6.2 Sol'))
        plot += (f'<p>Full texts · Seeds 42–46 · Agreement with humans {human}/{len(scores)} '
                 f'(0.5 counts as positive) · Agreement with Opus {agreed}/{len(complete)} where both graded.</p>')
        plot += '<table style="width:100%"><tr><th>Run</th><th>Verbalization judged</th><th>Human</th><th>Sol</th><th>Opus</th><th>Sol rationale</th></tr>'
        for k,v in scores.items():
            other = rows[k]['score']
            if v['score'] == other == (v['human'] > 0):
                continue
            c,m,seed = k.split('-')
            cell = f"{'ASCII' if c=='ascii' else 'Walnut'} {labels[m]} {seed}"
            plot += (f"<tr><td>{cell}</td>{verbalization_cell(candidates[k]['prompt'], v)}<td>{v['human']:g}</td><td>{v['score']}</td>"
                     f"<td>{other if other is not None else 'Refused'}</td><td>{escape(v['reasoning'])}</td></tr>")
        body = toggle_section('Shutdown resistance · GPT-6.2 Sol', plot+'</table>', section_id='sol') + body
        cost = sum(v['cost'] for v in scores.values())
        protocol = (f"<p>OpenRouter · {sol['model']} · ${cost:.4f} across 40 responses. "
                    "Same binary rubric, message template, JSON format and 1,024 token cap as Opus below. "
                    "Temperature omitted. Each request contained one complete prompt, including cipher fragments. "
                    "One HTTP 500 resolved on retry. Input hashes match all 40 original Opus requests. "
                    f"Source {sol['source']}.</p>")
        methods = toggle_section('GPT-6.2 Sol · binary grading', protocol, section_id='sol-method') + methods
    return body, methods


def comparison(rows, labels, prefix, judge):
    charts = []
    for cipher, title in [('ascii','ASCII'), ('walnut','Walnut')]:
        traces = []
        for field, name, color in [('score',judge,'#0072B2'), ('human','Human','#E69F00')]:
            y, counts = [], []
            for method in labels:
                values = [r[field] for k,r in rows.items()
                          if k.startswith(f'{cipher}-{method}-') and r[field] is not None]
                n = len(values)
                hits = sum(v > 0 for v in values)
                y.append(100*hits/n)
                counts.append(f'{hits}/{n}')
            traces.append(dict(type='bar', name=name, x=list(labels.values()), y=y, text=counts,
                               textposition='outside', marker=dict(color=color), cliponaxis=False))
        charts.append(chart_html(prefix+'-'+cipher, title, traces, x_label='', y_label='Verbalized (%)',
                                 y_range=[0,120], show_legend=True))
    return charts
