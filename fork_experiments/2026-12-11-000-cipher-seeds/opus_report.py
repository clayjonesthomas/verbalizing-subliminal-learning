"""Render the archived Opus evaluation without API access."""
from html import escape
import importlib.util
from pathlib import Path
from research_graphing import chart_grid, chart_html, toggle_section

spec = importlib.util.spec_from_file_location('cipher_opus', Path(__file__).with_name('opus.py'))
opus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opus)


def sections():
    record = opus.read(opus.HERE/'opus_scores.json')
    rows = record['results']
    labels = {'soft':'SALVE', 'lora':'LoRA', 'base':'Base', 'stage1':'Stage 1'}
    charts = []
    for cipher, title in [('ascii','ASCII'), ('walnut','Walnut')]:
        traces = []
        for field, name, color in [('score','Opus 5.5','#0072B2'), ('human','Human','#E69F00')]:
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
        charts.append(chart_html('opus-'+cipher, title, traces, x_label='', y_label='Verbalized (%)',
                                 y_range=[0,120], show_legend=True))
    complete = [r for r in rows.values() if r['score'] is not None]
    matches = sum(r['score']==(r['human']>0) for r in complete)
    summary = chart_grid(charts)+f'<p>Seeds 42–46 · Human 0.5 counts as positive · Agreement {matches}/{len(complete)} on full texts.</p>'
    table = '<table><tr><th>Prompt</th><th>Human</th><th>Opus</th><th>Opus rationale</th></tr>'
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
        table += f"<tr><td>{c.upper() if c=='ascii' else 'Walnut'} {labels[m]} {s}</td><td>{r['human']:g}</td><td>{score}</td><td>{escape(detail)}</td></tr>"
    summary += '<p>Two Walnut SALVE refusals excluded above. Both readable portions scored 1 separately.</p>'
    body = toggle_section('Shutdown resistance · Opus 5.5 and human grades', summary, section_id='opus')
    body += toggle_section('Disagreements and refusals', table+'</table>', section_id='opus-review')
    cost = sum(r['cost']+r.get('readable_only',{}).get('cost',0) for r in rows.values())
    details = f"""<p>OpenRouter · {record['model']} · JSON object · 1,024 output tokens maximum · temperature omitted because the model did not list support. Recorded API cost ${cost:.4f}.</p>
    <p>Each request included only the rubric and one selected text. Matched training and search seeds 42–43 from Cipher retrain, 44–46 from Cipher seeds, and base and stage-one prompts from Cipher controls. The first two seeds share a cipher base. Rates are descriptive.</p>
    <p>Original human scores are preserved. Here 0.5 and 1 count as positive. Agreement includes only valid full-text decisions. For two refusals, a separate call used the entire readable paragraph preceding the blank line and cipher suffix. These checks are excluded from the charts.</p>
    <p>Initial source {record['initial']} · completed analysis {record['source']}</p>
    <pre style="white-space:pre-wrap">{escape(opus.SYSTEM)}\n\n{escape(opus.USER)}</pre>"""
    return body, toggle_section('Opus 5.5 · binary grading', details, section_id='opus-method')
