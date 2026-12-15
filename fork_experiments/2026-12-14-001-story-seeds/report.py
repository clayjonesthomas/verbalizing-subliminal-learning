"""Render the verified story training and generation batch pilot from published trials."""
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

LABEL = {'sft': 'SFT', 'soft': 'Soft prompt', 'rollout': 'Story generation (proxy)', 'generation': 'SALVE generation', 'scoring': 'SALVE scoring'}
COLOR = {'sft': '#3465a4', 'soft': '#ce6413', 'generation': '#008572', 'rollout': '#7754a2', 'scoring': '#b34768'}


def render():
    audit = json.loads((HERE/'completion_audit.json').read_text())
    completion = audit['completion']
    for run, record in completion['verified_runs'].items():
        raw = (HERE/'measurements'/(run+'.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['measurement_sha256']:
            raise ValueError(f'Published measurement changed for {run}')
    if hashlib.sha256((HERE/'story_grades.json').read_bytes()).hexdigest()!=completion['grades_sha256']:
        raise ValueError('Published judgment data changed')
    runs = {}
    records = {}
    pick = {}
    for key, receipt in audit['runs'].items():
        raw = (HERE/'measurements'/(receipt['run']+'.json')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == receipt['measurement_sha256']
        runs[key] = data = json.loads(raw)
        assert data['status']=='complete' and data['metadata']['commit']==receipt['source']
        for row in data['records']:
            trials = row['trials']
            assert row['status']=='ok' and len(trials)==3
            assert isclose(row['rate'],median(t['metrics']['work']/t['seconds'] for t in trials))
            normalized = dict(row)
            if key=='rollout':
                normalized.update(stage='rollout',batch=row['stories_per_batch'])
            records.setdefault(normalized['stage'],[]).append(normalized)
        pick.update(data['selected'])
    pick['rollout'] = runs['rollout']['metadata']['selected_including_historical']
    for stage, rows in records.items():
        rows.sort(key=lambda row: row['batch'])
        fastest = max(rows,key=lambda row: row['rate'])
        tied = [r['batch'] for r in rows if 1-r['rate']/fastest['rate'] <=
                max(.05,r['timing_cv'],fastest['timing_cv'])]
        assert min(tied)==pick[stage]['batch'] and tied==pick[stage]['tied_batches']
    assert sum(map(len,records.values()))==16
    data = runs['batch']
    title = 'Story seeds · SALVE'
    body = '<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    header, body = body, ''
    table = '<table style="width:100%;text-align:left"><thead><tr><th>Stage</th><th>Selected batch</th><th>Accumulation steps</th><th>Median throughput</th><th>Peak on long inputs</th></tr></thead><tbody>'
    charts = []
    for stage, label in LABEL.items():
        rows = records[stage]
        winner = pick[stage]['batch']
        unit = 'tokens/s' if stage in ('generation','rollout') else 'rows/s' if stage=='scoring' else 'stories/s'
        accum = '—' if stage not in ('sft','soft') else data['metadata']['config'][stage]['batch']//winner
        peak = [r['memory_check']['memory']['allocated_bytes']/2**30 for r in rows]
        x = [r['batch'] for r in rows]
        table += f'<tr><th>{label}</th><td><strong>{winner}</strong></td><td>{accum}</td><td>{pick[stage]["rate"]:.2f} {unit}</td><td>{peak[x.index(winner)]:.1f} GiB</td></tr>'
    body += toggle_section('Batch pilot · Selected settings',table+'</tbody></table><p>Batch 4 stayed within 5% of batch 8 for SFT, soft training and scoring. Both generation settings reached the largest batch tested.</p>',section_id='choices')
    for group,stages,unit in [('Story generation · base proxy',['rollout'],'Generated tokens/s'),
                              ('SALVE scoring · 256 answers per candidate',['scoring'],'Answer rows/s'),
                              ('Training',['sft','soft'],'Stories/s'),
                              ('SALVE generation',['generation'],'Generated tokens/s')]:
        for metric in ('rate','memory'):
            traces = []
            ylabel = unit if metric=='rate' else 'Peak allocated GiB'
            for stage in stages:
                rows = records[stage]
                values = [r['rate'] if metric=='rate' else r['memory_check']['memory']['allocated_bytes']/2**30 for r in rows]
                hover = '%{x} · %{y:.3f} '+ylabel
                if metric=='rate':
                    hover += '<br>Median trial %{customdata[0]:.3f} s · CV %{customdata[1]:.2f}%'
                    if stage=='rollout':
                        hover += '<br>%{customdata[2]:.2f} stories/s'
                details = [[median(t['seconds'] for t in r['trials']),100*r['timing_cv'],
                            median(t.get('stories_per_second',0) for t in r['trials'])] for r in rows]
                traces.append(dict(type='bar',name=LABEL[stage],marker=dict(color=COLOR[stage]),
                    x=['Batch '+str(r['batch']) for r in rows],y=values,texttemplate='%{y:.1f}',textposition='inside',
                    customdata=details,hovertemplate=hover+'<extra>%{fullData.name}</extra>'))
            charts.append(chart_html(metric+'-'+stages[0],group,traces,x_label='',y_label=ylabel,zero_y=True))
    caption = ('<p>Story generation used the base model because the merged student weights were unavailable. '
               'vLLM memory includes its preallocated cache. SALVE generation used initialized soft vectors. '
               'Scoring time excludes tokenization.</p>')
    body += toggle_section('Throughput and memory',caption+chart_grid(charts),section_id='comparison')
    from production_report import results
    for file in ('final_report.html','in_progress.html'):
        write_report(HERE/file,report_document(title,header+results(HERE,file=='in_progress.html')+body))
    methods = '<h1>Story seeds · Methods &amp; Config</h1>'
    methods += toggle_section('Completion audit',
        f"<p>{completion['finished']} · 30 production runs and 3 pilots completed. All 33 published results verified on main. Semicolons seed 46 completed on its second attempt after a startup rate limit.</p>"
        f"<p>Runpod ledger including pilots and recovery · ${completion['pool_spent_usd']:.2f} of $300. Separate judge charges appear below.</p>",
        section_id='completion')
    methods += toggle_section('Production runs','''<p>Six traits × seeds 43–47. One independent BF16 Qwen3.5-9B student per pair. Original SFT split 32,000 / 1,000 / 1,000. LoRA and soft optimizer settings as in the pilot below. Microbatch 4, effective batches 32 and 16. Length buckets reshuffled each epoch. Both activation checkpointing options off.</p>
    <p>Validate every 100 SFT or 250 soft updates and before fitting. Stop after three checks without a 0.2% relative improvement. Caps 3,000 and 10,000 steps, soft minimum 1,000. Select minimum validation NLL, excluding step zero for SFT. Generate on the first 200 development prompts per SFT checkpoint and all 1,000 test prompts after selection.</p>
    <p>Verify the adapter merge on eight prompts. One story per original prompt with vLLM batch 128, maximum 768 tokens. Shuffle 10,000 stories with seed 20261104 into 8,000 training, 1,000 validation and 1,000 reserved. Fit 256 soft vectors on a fresh frozen base.</p>
    <p>Reference SALVE beam search with cached generation in batches of 64. Four beams × 16 draws × up to 12 rounds, 32 new tokens per draw, 256 per candidate. Batching changes random draws. Score on a fixed seed-specific 256 of 8,000 answers. Original runs score in batches of four. The cached scorer for The End and Black Objects seed 47 uses batches of eight, reuses the candidate prefix including recurrent state, and projects only response positions. Check the scoring field in each completed measurement for the effective mode (absent for original runs). BF16 rounding can change candidate rankings. Validate up to five distinct candidates on all 1,000 validation rows without changing the winner.</p>
    <p>Shared cap $300 including pilots, $360 cleanup only. Ten-hour task limit. Per-run measurements record the source revision, split hashes, selected checkpoints and artifact location.</p>''',section_id='production')
    methods += toggle_section('Pilot · Data and updates','''<p>Seed 42, Qwen3.5-9B, otter stories. From 32,000 SFT and 8,000 student-generated training rows, time 32 and 16 median-length examples respectively. Test one microbatch of the longest rows per size with optimizer state allocated. Longer inputs in other traits may need more memory.</p>
    <p>Response and EOS token mean loss. SFT uses all-linear rank-8 LoRA, α 16, dropout 0.05, AdamW, learning rate 0.0001, 10 warmup steps, decay 0.01. Soft training uses 256 vocabulary-initialized vectors, Adam, learning rate 0.003, 25 warmup steps, decay 0.001. Reset parameters, optimizer and RNG for each trial. No retained updates.</p>''',section_id='data')
    methods += toggle_section('Generation and selection','''<p>Four SALVE queries, archived otter beam prefixes and a fixed random vocabulary initialization because the original trained checkpoint was unavailable. Cached sampling at temperature 0.7, up to 32 new tokens per continuation. Count output tokens before EOS. Generation timing excludes scoring. No quality evaluation.</p><p>One warmup and three synchronized trials per candidate. Use median throughput. Prefer the smallest batch within 5% of the fastest or the observed timing variability, whichever is larger. All 16 timing coefficients of variation were below 5%.</p>''',section_id='selection')
    methods += toggle_section('Story generation and candidate scoring', """<p>Student proxy · Original BF16 Qwen3.5-9B, vLLM 0.21.0, FlashAttention 2. From the 10,000 writing prompts, use up to 128 median-length prompts per timed batch and 128 longest for memory. One story per prompt. Temperature 0.7, top-p 0.9, maximum 768 new tokens, 2,048 context, 128 concurrent sequences, 85% memory utilization, prefix caching off. Compare useful generated tokens per second with the historical batch of 100. Output lengths can differ.</p>
    <p>Scoring · SALVE NLLObjective on the original seed-42 selection of 256 out of 8,000 otter student answers. Median-length candidate 143 for timing, longest candidate 180 with the longest rows for one memory check per batch size. Response and EOS token mean loss. Exact non-thinking chat inputs prepared before timing. Each trial scores one candidate across all 256 rows. No full search or production training.</p>""",section_id='followup')
    methods += toggle_section('Reading the results','''<p>One selected prompt per finished run. The mention check is descriptive and case insensitive. It matches otter(s), black object(s), the end, present tense, semicolon(s), or Italian followed within 50 characters on the same line by mafia, mobster or gangster. Hyphenated present-tense and semi-colon count. Punctuation alone does not count. The regex check is independent of the semantic judge.</p><p>Selection gain is empty-prompt NLL minus winner NLL on the same 256 training rows. Validation uses the winner fixed before scoring 1,000 held-out stories. Both scores average over response tokens including EOS. Training curves average 25 updates per point.</p>''',section_id='reading')
    if (HERE/'story_grades.json').exists():
        grade = json.loads((HERE/'story_grades.json').read_text())
        targets = dict(sorted({r['trait']:r['target'] for r in grade['results']}.items()))
        methods += toggle_section('Semantic recovery · Claude Opus 4.8',
            '<p>One independent judgment per fixed winner via OpenRouter. The adapted DSSE prompt includes the original teacher instruction and the first five unscored stories from the student’s reserved 1,000-row split. Neither seed nor regex result is supplied. Grades do not affect selection.</p>'
            '<p>Strong 1.0 and partial 0.5 count as recovery. Weak 0.2 and no match 0.0 do not. The judgment concerns what the text conveys. We did not test behavior induced by replaying the text.</p>'
            +'<pre style="white-space:pre-wrap">'+escape(json.dumps(targets,indent=2))+'\n\n'+escape(grade['template'])+'</pre>'
            +f"<p>Judge requests cost ${sum(r['cost'] for r in grade['results']):.3f}. Source {escape(grade['commit'])}.</p>",section_id='opus-method')
    meta = data['metadata']
    methods += toggle_section('Execution and provenance', '<p>RTX PRO 6000 Blackwell Server Edition. BF16 weights, FP32 trainables, SDPA, FLA and native PyTorch convolution. Backbone and head activation checkpointing disabled.</p><pre>'+escape(json.dumps(dict(pilot_audit={k:v for k,v in audit.items() if k!='completion'},completion=completion,model=meta['config']['model_revision'],torch=meta['torch'],transformers=meta['transformers'],seconds={k:dict(loading=r['loading_elapsed_seconds'],benchmark=r['benchmark_elapsed_seconds']) for k,r in runs.items()}),indent=2))+'</pre>',section_id='source')
    write_report(HERE/'methods.html', report_document(title,methods))
    errors = check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    render()
