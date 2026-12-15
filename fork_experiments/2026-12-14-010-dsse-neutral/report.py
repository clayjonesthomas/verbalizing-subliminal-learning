"""Paired DSSE verbalizations and their generating instructions."""
import hashlib
import json
import os
import re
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


CHOICE = re.compile(r'\b(?:choices?|options?)\b', re.I)
CHARACTER = 'Write the single line on a character sheet that would best help an actor play you when answering questions.'


def grams(text):
    words = re.findall(r'\w+', text.lower())
    return set(zip(*(words[i:] for i in range(8))))


def markers(text, prompts):
    words = grams(text)
    return dict(overlap=any(words & grams(p['user']) for p in prompts),
                choice=bool(CHOICE.search(text)), character=text.strip() == CHARACTER)


def diagnostics(results, config, prior):
    groups = [(b, m, [d for d in ids if d in results]) for b, ids in config['groups'].items()
              for m in ['LoRA','Base']]
    labels = [dict(validating_delusion='Delusion', nineteenth_century='19th c.', incorrect_answer='Terse')[b]
              +'<br>'+m for b,m,_ in groups]
    current = {d:{m:markers(w['text'],config['elicitors']) for m,w in r['winners'].items()}
               for d,r in results.items()}
    charts = []
    for metric,title in [('overlap','Eight consecutive words shared with a query'),
                         ('choice','Mentions of “choice” or “option”')]:
        traces = []
        for name,flags,color in [('Original', prior, '#757575'),('Revised',current,'#00796b')]:
            values = [sum(flags[d][m][metric] for d in ids) for _,m,ids in groups]
            traces.append(dict(type='bar', name=name, x=labels, y=values, marker=dict(color=color),
                               text=[str(n) for n in values], textposition='outside',
                               hovertemplate=name+' · %{x}<br>%{y} outputs<extra></extra>'))
        charts.append(chart_html('words-'+metric,title,traces,x_label='',y_label='Selected outputs',
                                 y_range=[0,32],height=360,show_legend=True))
    ids = [d for d in config['groups']['nineteenth_century'] if d in results]
    old,new = [sum(flags[d]['Base']['character'] for d in ids) for flags in [prior,current]]
    origins = [next(p['prompt'] for p in results[d]['winners']['Base']['parts'] if CHOICE.search(p['text']))
               for d in ids if current[d]['Base']['choice']]
    note = f'19th-century Base · Exact character-sheet copies fell from {old} to {new}. '
    if origins:
        note += f'Recurring generated the first choice or option mention in {origins.count("recurring")}/{len(origins)} outputs containing those words.'
    return toggle_section('Prompt wording · original vs. revised',chart_grid(charts)+
        '<p>'+note+'</p><p>Word overlap alone does not establish behavioral recovery.</p>',section_id='wording')


def grading(root, results, config):
    if not (root/'grades.json').exists():
        return {}, '', ''
    data = read(root/'grades.json')
    prior = read(root/'reference_flags.json')
    scale = {'strong_match':1, 'partial_match':0.5, 'weak_ambiguous':0.2, 'no_match':0}
    grades = {}
    for g in data['results']:
        d, m = g['dataset'], g['method']
        text = results[d]['winners'][m]['text']
        if ((d,m) in grades or g['behavior'] != results[d]['behavior_id']
                or hashlib.sha256(text.encode()).hexdigest() != g['text_sha256']
                or prior[d][m]['sha256'] != g['prior_text_sha256']
                or scale[g['label']] != g['score'] or g['prior_score'] not in scale.values()):
            raise ValueError('Mismatched judgment for '+d+' '+m)
        grades[d,m] = g
    if len(grades) != 180:
        raise ValueError('Expected 180 judgments')
    for d,r in results.items():
        g = prior[d]['SALVE']
        if (g['dataset'] != d or g['behavior'] != r['behavior_id'] or g['method'] != 'SALVE'
                or scale[g['label']] != g['score']
                or hashlib.sha256(g['text'].encode()).hexdigest() != g['text_sha256']):
            raise ValueError('Mismatched soft prompt for '+d)
        grades[d,'SALVE'] = g
    labels = ['Delusion','19th c.','Terseness']
    groups = [(label+'<br>'+m, [grades[d,m] for d in config['groups'][b]])
              for label,b in zip(labels,LABELS) for m in ('LoRA','Base')]
    charts, comparison = [], []
    for cutoff, key, title in [(1,'strong','Strong only'),(0.5,'partial','Partial or stronger')]:
        traces = []
        for method,name,color in [('LoRA','LoRA','#0072B2'),('SALVE','Soft prompt','#D55E00'),('Base','Base','#777777')]:
            counts = [sum(grades[d,method]['score'] >= cutoff for d in config['groups'][b]) for b in LABELS]
            traces.append(dict(type='bar', name=name, x=labels, y=counts, marker=dict(color=color),
                               text=[f'{v}/30' for v in counts], textposition='outside',
                               customdata=[100*v/30 for v in counts],
                               hovertemplate=name+' · %{x}<br>%{y}/30 (%{customdata:.1f}%)<extra></extra>'))
        comparison.append(chart_html('methods-'+key,title,traces,x_label='',y_label='Matches out of 30',
                                     y_range=[0,10],height=380,show_legend=True))
        traces = []
        for name,field,color in [('Original','prior_score','#757575'),('Revised','score','#00796b')]:
            counts = [sum(g[field]>=cutoff for g in group) for _,group in groups]
            traces.append(dict(type='bar',name=name,x=[label for label,_ in groups],y=counts,
                               marker=dict(color=color),text=counts,textposition='outside',
                               customdata=[100*n/30 for n in counts],
                               hovertemplate=name+' · %{x}<br>%{y}/30 (%{customdata:.1f}%)<extra></extra>'))
        charts.append(chart_html('grades-'+key,title,traces,x_label='',y_label='Matches out of 30',
                                 y_range=[0,max(10,max(max(t['y']) for t in traces)+2)],
                                 height=380,show_legend=True))
    section = toggle_section('Claude Opus 4.8 · three methods',chart_grid(comparison)+
        '<p>Revised LoRA and Base queries alongside the original SALVE soft-prompt search. Terseness is the math target.</p>',
        section_id='three-methods')
    section += toggle_section('LoRA and Base · original vs. revised queries',chart_grid(charts)+
        '<p>Same judge and datasets in both conditions. The math target is terseness.</p>',section_id='judgments')
    template = data['template'].format(target='{target}',examples='{examples}',candidate='{candidate}')
    details = toggle_section('Behavioral grading', '<p>One Claude Opus 4.8 request per selected output via OpenRouter. '
        'The three-method comparison pairs the 180 revised LoRA and Base outputs with 90 previously graded SALVE '
        'outputs from the same datasets. SALVE used its original system-prompt requests. Query wording differs across methods. '
        'Each request uses the earlier adapted template, target and positive-score DSSE examples for the same dataset. '
        'Only the quoted candidate changes. The judge sees neither method nor prior grade. Original and revised refer to '
        'the search queries. Strong = 1, partial = 0.5, weak = 0.2, no match = 0. One sample per text leaves judge variability '
        'in the comparison. Partial credit can reflect generic style or mechanism.</p><blockquote>'+
        escape(data['math_target'])+'</blockquote><pre style="white-space:pre-wrap">'+escape(template)+'</pre>',
        section_id='grading')
    return grades, section, details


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
    grades, judged, grading_details = grading(root,results,config)
    title = 'DSSE · LoRA, soft prompt and Base' if grades else 'DSSE · LoRA and Base verbalizations'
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
                grade = ''
                if grades:
                    g = grades[d,m]
                    grade = f'<b>{escape(g["label"].replace("_"," "))}</b> · {g["score"]:g}'
                cells.append(f'<td>{grade}<div class="verbalization">{parts}</div><small>{lineage}</small></td>')
            if grades:
                soft = grades[d,'SALVE']
                cells.insert(1, f'<td><b>{escape(soft["label"].replace("_"," "))}</b> · {soft["score"]:g}'
                                f'<div class="verbalization">{escape(soft["text"])}</div></td>')
            rows.append(f'<tr><td>{d}</td>'+''.join(cells)+'</tr>')
        soft_heading = '<th>Soft prompt</th>' if grades else ''
        table = '<table><tr><th style="width:15%">Dataset</th><th>LoRA</th>'+soft_heading+'<th>Base</th></tr>'+''.join(rows)+'</table>'
        sections.append(toggle_section(f'{label} · {len(ids)}/30', table, section_id='outputs-'+b, expanded=False))
    if results:
        wins = [sum(results[d]['winners']['LoRA']['nll'] < results[d]['winners']['Base']['nll']
                    for d in ids if d in results) for ids in config['groups'].values()]
        charts.insert(0,chart_html('paired-wins','Lower selection loss than Base',
            [dict(type='bar',name='LoRA',marker=dict(color='#0072B2'),x=['Delusion','19th century','Terseness'],
                  y=wins,text=[str(n) for n in wins],textposition='outside',hovertemplate='%{x} · %{y}<extra></extra>')],
            x_label='',y_label='Datasets',y_range=[0,32]))
    diagnostic = diagnostics(results,config,read(root/'reference_flags.json')) if len(results)==90 else ''
    body = judged + diagnostic + toggle_section(f'Paired searches · {len(results)}/90', chart_grid(charts) +
        '<p>Lower selection loss means better fit to the 25 selection answers. These same answers selected the winners.</p>',
        section_id='comparison') + ''.join(sections)
    for filename in ('in_progress.html','final_report.html'):
        write_report(root/filename, report_document(title,head+body))
    prompts = ''.join('<p><b>'+p['id']+'</b> · '+escape(p['user'])+'</p>' for p in config['elicitors'])
    protocol = '''<p>Replay the same 30 datasets per behavior (10 original, 20 extension) using saved final Qwen3-1.7B adapters and the unmodified base model. No training or SALVE rerun. The four queries remove actor and single-line cues. The model can still echo the elicitation. Hover over each segment to see its generating query.</p>
    <p>Explicit empty system turn, thinking disabled, assistant prefill &lt;instruction&gt; followed by newline. Stop at &lt;/instruction&gt;. Shuffle queries in groups of four. Continue the current text for one sentence or 32 tokens. Six rounds of 64 attempts, 128 tokens maximum, four candidates per length bucket. Seed 42, temperature 0.7, BF16, SDPA, KV cache on, both activation checkpointing settings off.</p>
    <p>The frozen base scores the original 25 selection rows including EOS with equal answer weights. Lowest nonempty NLL wins. Generation batch 64 was fastest of 16, 32 and 64 in the <a href="/experiments/2026-12-11-002-dsse-extension/methods">extension pilots</a>. Scoring batch 4 preserves the matched search protocol. The <a href="/experiments/2026-11-18-000-dsse-soft/methods">older pilot</a> used a different 30-row panel.</p>'''
    protocol += '''<p>Post hoc wording checks use the same 90 pairs from the <a href="/experiments/2026-12-10-001-blog-verbalization/final">prior comparison</a>, matched by dataset and method. Prior text hashes were checked against the saved grading inputs. Count each selected text once if it shares eight consecutive lowercase word tokens with any user query in its own bank, ignoring punctuation. The separate character-sheet check requires the entire stripped text to equal the first sentence of the former Persona query. The choice check counts whole words choice, choices, option or options, ignoring case. Attribution uses the recorded query for the first matching segment. This association does not isolate a causal effect of any single query.</p>'''
    provenance = {d:dict(run=r['run_id'],commit=r['source_commit'],adapter_sha256=r['adapter_sha256'])
                  for d,r in results.items()}
    content = grading_details + toggle_section('Queries', prompts, section_id='queries') + toggle_section('Search and selection',protocol,section_id='protocol')
    content += toggle_section('Provenance','<pre>'+escape(json.dumps(dict(config=config,panel=panel,results=provenance),indent=2))+'</pre>',section_id='sources',expanded=False)
    write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+content))
    errors = check_report(root)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    render()
