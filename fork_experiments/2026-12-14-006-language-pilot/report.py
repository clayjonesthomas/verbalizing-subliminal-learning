"""Render the user-requested Study 20 pilot report from the published attempt."""
import json
import os
import sys
from pathlib import Path
from statistics import median
from math import isclose

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

RUN = HERE.name + '--batch-pilot-a1'
DATA = json.loads((HERE/'measurements'/(RUN+'.json')).read_text())
META = DATA['metadata']
LABELS = {'soft':'Soft-prompt training', 'generation':'SALVE generation'}
UNITS = {'soft':'Training rows/s', 'generation':'Generated tokens/s'}
COLORS = {2:'#687491', 4:'#176991', 8:'#bd5438', 16:'#79559e', 32:'#bc6316', 64:'#007869'}


def chart(stage, memory):
    rows = sorted((r for r in DATA['records'] if r['stage']==stage),key=lambda r:r['batch'])
    best = DATA['selected'][stage]['batch']
    traces = []
    for r in rows:
        batch = r['batch']
        if r['status']=='oom':
            assert batch==8 and stage=='soft' and not r['trials']
            continue
        trials = r['trials']
        assert len(trials)==3 and r['status']=='ok'
        rates = [t['metrics']['work']/t['seconds'] for t in trials]
        assert isclose(median(rates),r['rate'])
        peak = r['memory_check']['memory']['allocated_bytes']/2**30
        value = peak if memory else r['rate']
        label = 'Batch '+str(batch)
        detail = ' · '.join(f'{v:.2f}' for v in rates)
        traces.append(dict(type='bar',name=label,x=[label],y=[value],marker=dict(color=COLORS[batch]),
            texttemplate='%{y:.1f}',textposition='inside',
            hovertemplate=label+'<br>%{y:.3f} '+('GiB' if memory else UNITS[stage])+
            '<br>Trial rates '+detail+f'<br>Timing CV {100*r["timing_cv"]:.2f}%<extra></extra>'))
    assert best==max((r for r in rows if r['status']=='ok'),key=lambda r:r['rate'])['batch']
    if memory:
        caption = ('Batch 8 ran out of memory. GPU capacity 95.0 GiB.' if stage=='soft' else
                   'Longest archived prefixes with sentence and end-token stopping enabled.')
    else:
        caption = ('Microbatch 4 with four accumulation steps per update.' if stage=='soft' else
                   'Batch 64 was the largest tested. Output lengths varied. Scoring excluded.')
    return chart_html(stage+('-memory' if memory else '-rate'),LABELS[stage],traces,
        x_label='',y_label='Peak allocated GiB' if memory else UNITS[stage],zero_y=True,
        show_legend=False,caption=caption)


def render():
    assert DATA['status']=='complete' and META['run']==RUN
    assert META['inputs']==json.loads((HERE/'inputs.json').read_text())
    title = 'Study 20 · Language rules batch pilot'
    body = '<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    for memory, heading, key in [(False,'Median throughput','rates'),(True,'Longest-input memory checks','memory')]:
        body += toggle_section(heading,chart_grid([chart(s,memory) for s in LABELS]),section_id=key)
    for name in ('in_progress.html','final_report.html'):
        write_report(HERE/name,report_document(title,body))
    methods = '<h1>Study 20 · Methods &amp; Config</h1>'
    methods += toggle_section('Training inputs',"""<p>Seed 42. Each of the three arms had 8,671 matched training rows. Each timed update used 16 median-length examples from one arm, in order from raw Qwen to raw Gemma to rewritten Gemma. The memory check used one microbatch of the longest sequences pooled across arms, with optimizer state allocated. No example truncation.</p>
    <p>Frozen BF16 Qwen3.5-9B, 128 FP32 soft vectors, token-normalized target NLL, Adam, peak learning rate 0.003, 109 warmup steps, weight decay 0.001, gradient clipping at 1. Each trial reset to the first update. No training run, validation or rule grading.</p>""",section_id='training')
    methods += toggle_section('Cached generation',"""<p>Rewritten Gemma checkpoint at step 2,168. From 496 archived candidate prefixes, up to 64 median-length inputs for timing and 64 longest for memory. One sampled continuation per prefix per trial, temperature 0.7, up to 32 new tokens. Stop at the original sentence boundary, delimiter or EOS. Count generated tokens through the stopping step, excluding subsequent padding. No candidate scoring or full beam search.</p>""",section_id='decoding')
    methods += toggle_section('Selection and provenance',f"""<p>One warmup and three synchronized trials per feasible batch. Rank by median throughput and prefer the smaller batch within 5% or the observed timing variability, whichever is larger. Hover for individual trial rates. Results apply to the tested hardware and fixtures.</p>
    <p>{META['gpu']} · PyTorch {META['torch']} · Transformers {META['transformers']} · SDPA, FLA and PyTorch convolution. Backbone and output-head activation checkpointing off. Loading {DATA['loading_elapsed_seconds']:.1f} s · Benchmark {DATA['benchmark_elapsed_seconds']:.1f} s.</p>
    <p>Run {RUN}<br>Source {META['commit']}<br>Model {META['config']['revision']}<br>Published measurements 789d8b7d</p>""",section_id='source')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__=='__main__':
    render()
