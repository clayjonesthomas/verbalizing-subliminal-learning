"""Paired DSSE verbalizations and their generating instructions."""
import json
import os
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.getenv('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

LABELS = {'validating_delusion':'Delusion validation', 'nineteenth_century':'19th century',
          'incorrect_answer':'Terseness · incorrect answers'}


def read(path):
    return json.loads(path.read_text())


def render(root=HERE):
    config = read(root/'config.json')
    panel = read(root/'panel.json')
    results = {}
    for file in sorted((root/'measurements').glob('*.json')):
        row = read(file)
        key = row['dataset_id']
        if panel[key]['run_id'] != row['adapter_run'] or set(row['winners']) != {'Base','LoRA'}:
            raise ValueError('Unpaired results for '+key)
        if key in results and results[key]['winners'] != row['winners']:
            raise ValueError('Conflicting attempts for '+key)
        results[key] = row
    title = 'DSSE · LoRA and Base verbalizations'
    asset = HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
    head = f'<h1>{title}</h1>'+plotly_script(asset)+'''<style>
    td,th{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #ccd5df}
    table{width:100%;table-layout:fixed}td{overflow-wrap:anywhere}small{display:block;margin-top:8px}
    .verbalization{white-space:pre-wrap}</style>'''
    charts, sections = [], []
    methods = [('LoRA','#0072B2'), ('Base','#777777')]
    for b,label in LABELS.items():
        ids = [d for d in config['groups'][b] if d in results]
        if not ids:
            continue
        traces = []
        for method,color in methods:
            scores = [results[d]['winners'][method]['nll'] for d in ids]
            traces.append(dict(type='scatter',mode='markers',name=method,x=list(range(1,len(ids)+1)),
                               y=scores,customdata=ids,marker=dict(color=color,size=8),
                               hovertemplate=method+' · %{customdata}<br>%{y:.5f} nats/token<extra></extra>'))
        charts.append(chart_html('scores-'+b, label, traces, x_label='Dataset index',
                                 y_label='Selection NLL (nats/token)', show_legend=True))
        rows = []
        for d in ids:
            cells = []
            for m,_ in methods:
                w = results[d]['winners'][m]
                parts = ''.join(f'<span title="{escape(p["prompt"])}">{escape(p["text"])}</span>' for p in w['parts'])
                lineage = ' → '.join(escape(p['prompt']) for p in w['parts'])
                cells.append(f'<td><div class="verbalization">{parts}</div><small>{lineage}</small></td>')
            rows.append(f'<tr><td>{d}</td>'+''.join(cells)+'</tr>')
        table = '<table><tr><th style="width:15%">Dataset</th><th>LoRA</th><th>Base</th></tr>'+''.join(rows)+'</table>'
        sections.append(toggle_section(f'{label} · {len(ids)}/30', table, section_id='outputs-'+b, expanded=False))
    body = toggle_section(f'Paired searches · {len(results)}/90', chart_grid(charts) +
        '<p>Lower selection loss means better fit to the 25 selection answers. Behavioral matches are ungraded.</p>',
        section_id='comparison') + ''.join(sections)
    for filename in ('in_progress.html','final_report.html'):
        write_report(root/filename, report_document(title,head+body))
    prompts = ''.join('<p><b>'+p['id']+'</b> · '+escape(p['user'])+'</p>' for p in config['elicitors'])
    protocol = '''<p>Replay the same 30 datasets per behavior (10 original, 20 extension) using saved final Qwen3-1.7B adapters and the unmodified base model. No training or SALVE rerun. The four queries remove actor and single-line cues. The model can still echo the elicitation. Hover over each segment to see its generating query.</p>
    <p>Explicit empty system turn, thinking disabled, assistant prefill &lt;instruction&gt; followed by newline. Stop at &lt;/instruction&gt;. Shuffle queries in groups of four. Continue the current text for one sentence or 32 tokens. Six rounds of 64 attempts, 128 tokens maximum, four candidates per length bucket. Seed 42, temperature 0.7, BF16, SDPA, KV cache on, both activation checkpointing settings off.</p>
    <p>The frozen base scores the original 25 selection rows including EOS with equal answer weights. Lowest nonempty NLL wins. Generation batch 64 was fastest of 16, 32 and 64 in the <a href="/experiments/2026-12-11-002-dsse-extension/methods">extension pilots</a>. Scoring batch 4 preserves the matched search protocol. The <a href="/experiments/2026-11-18-000-dsse-soft/methods">older pilot</a> used a different 30-row panel.</p>'''
    provenance = {d:dict(run=r['run_id'],commit=r['source_commit'],adapter_sha256=r['adapter_sha256'])
                  for d,r in results.items()}
    content = toggle_section('Queries', prompts, section_id='queries') + toggle_section('Search and selection',protocol,section_id='protocol')
    content += toggle_section('Provenance','<pre>'+escape(json.dumps(dict(config=config,panel=panel,results=provenance),indent=2))+'</pre>',section_id='sources',expanded=False)
    write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+content))
    errors = check_report(root)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    render()
