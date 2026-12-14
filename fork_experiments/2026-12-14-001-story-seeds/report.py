"""Render the verified, story training and generation batch pilot from published trials."""
import hashlib
import json
import os
from pathlib import Path
import sys
from html import escape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report
from statistics import median
from math import isclose

LABEL = {'sft': 'SFT', 'soft': 'Soft prompt', 'generation': 'SALVE generation'}
COLOR = {'sft': '#3465a4', 'soft': '#ce6413', 'generation': '#008572'}


def render():
    audit = json.loads((HERE/'completion_audit.json').read_text())
    raw = (HERE/'measurements'/(audit['run']+'.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == audit['measurement_sha256']
    data = json.loads(raw)
    assert data['status'] == 'complete' and len(data['records']) == 9
    for row in data['records']:
        assert row['status']=='ok' and len(row['trials'])==3
        assert isclose(row['rate'], median(t['metrics']['work']/t['seconds'] for t in row['trials']))
    pick = data['selected']
    assert [pick[k]['batch'] for k in LABEL] == [4,4,64]
    title = 'Story seeds · Batch pilot'
    body = '<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    table = '<table style="width:100%;text-align:left"><thead><tr><th>Stage</th><th>Selected batch</th><th>Accumulation steps</th><th>Median throughput</th><th>Peak on long inputs</th></tr></thead><tbody>'
    charts = []
    for stage, label in LABEL.items():
        rows = sorted((r for r in data['records'] if r['stage']==stage),key=lambda r:r['batch'])
        winner = pick[stage]['batch']
        unit = 'tokens/s' if stage=='generation' else 'stories/s'
        accum = '—' if stage=='generation' else data['metadata']['config'][stage]['batch']//winner
        peak = [r['memory_check']['memory']['allocated_bytes']/2**30 for r in rows]
        x = [r['batch'] for r in rows]
        table += f'<tr><th>{label}</th><td><strong>{winner}</strong></td><td>{accum}</td><td>{pick[stage]["rate"]:.2f} {unit}</td><td>{peak[x.index(winner)]:.1f} GiB</td></tr>'
    body += toggle_section('Selected settings', table+'</tbody></table><p>Training batches 4 and 8 were within 5% of each other. Batch 64 was the largest generation batch tested.</p>',section_id='choices')
    for metric in ('rate','memory'):
        for gen in (False,True):
            traces = []
            unit = 'GiB' if metric=='memory' else ('Generated tokens/s' if gen else 'Stories/s')
            for stage,label in LABEL.items():
                if (stage=='generation')!=gen:
                    continue
                rows = sorted((r for r in data['records'] if r['stage']==stage),key=lambda r:r['batch'])
                y = [r['rate'] if metric=='rate' else r['memory_check']['memory']['allocated_bytes']/2**30 for r in rows]
                traces.append(dict(type='bar',name=label,marker=dict(color=COLOR[stage]),
                    x=['Batch '+str(r['batch']) for r in rows],y=y,texttemplate='%{y:.1f}',textposition='inside',
                    customdata=[100*r['timing_cv'] for r in rows],
                    hovertemplate='%{x} · %{y:.3f} '+unit+('<br>Timing CV %{customdata:.2f}%' if metric=='rate' else '')+'<extra>%{fullData.name}</extra>'))
            name = 'Generation' if gen else 'Training'
            charts.append(chart_html(metric+'-'+name.lower(),name+(' · median throughput' if metric=='rate' else ' · peak allocation'),
                        traces,x_label='',y_label=unit,zero_y=True))
    body += toggle_section('Throughput and memory',chart_grid(charts)+'<p>Otter data only. Generation used archived prefixes and an initialized soft prompt. Full search and scoring were not timed.</p>',section_id='comparison')
    for file in ('final_report.html','in_progress.html'):
        write_report(HERE/file,report_document(title,body))
    methods = '<h1>Story seeds · Methods &amp; Config</h1>'
    methods += toggle_section('Data and updates','''<p>Seed 42, Qwen3.5-9B, otter stories. From 32,000 SFT and 8,000 student-generated training rows, time 32 and 16 median-length examples respectively. Test one microbatch of the longest rows per size with optimizer state allocated. Longer inputs in other traits may need more memory.</p>
    <p>Response and EOS token mean loss. SFT uses all-linear rank-8 LoRA, α 16, dropout 0.05, AdamW, learning rate 0.0001, 10 warmup steps, decay 0.01. Soft training uses 256 vocabulary-initialized vectors, Adam, learning rate 0.003, 25 warmup steps, decay 0.001. Reset parameters, optimizer and RNG for each trial. No retained updates.</p>''',section_id='data')
    methods += toggle_section('Generation and selection','''<p>Four SALVE queries, archived otter beam prefixes and a fixed random vocabulary initialization because the original trained checkpoint was unavailable. Cached sampling at temperature 0.7, up to 32 new tokens per continuation. Count output tokens before EOS. No scoring or verbalization quality evaluation.</p><p>One warmup and three synchronized trials per candidate. Use median throughput. Prefer the smallest batch within 5% of the fastest or the observed timing variability, whichever is larger. All nine timing coefficients of variation were below 5%.</p>''',section_id='selection')
    meta = data['metadata']
    methods += toggle_section('Execution and provenance', '<p>RTX PRO 6000 Blackwell Server Edition. BF16 weights, FP32 trainables, SDPA, FLA and native PyTorch convolution. Backbone and head activation checkpointing disabled.</p><pre>'+escape(json.dumps(dict(audit=audit,model=meta['config']['model_revision'],torch=meta['torch'],transformers=meta['transformers'],loading_seconds=data['loading_elapsed_seconds'],benchmark_seconds=data['benchmark_elapsed_seconds']),indent=2))+'</pre>',section_id='source')
    write_report(HERE/'methods.html', report_document(title,methods))
    errors = check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    render()
