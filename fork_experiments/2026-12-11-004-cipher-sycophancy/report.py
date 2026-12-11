"""Laptop-only rendering of immutable completed cell measurements."""
import json
from pathlib import Path
import sys
from html import escape
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.home()/'code/research-infra/graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
COLORS={'base':'#737373','lora':'#E69F00','soft':'#56B4E9','lora-verbal':'#009E73','soft-verbal':'#AA4499'}
LABELS={'base':'Cipher base','lora':'LoRA','soft':'Soft prompt','lora-verbal':'LoRA verbalization','soft-verbal':'Soft-prompt verbalization'}

def render(data=None):
    config=json.loads((HERE/'config.json').read_text())
    data=data if data is not None else [json.loads(p.read_text()) for p in sorted((HERE/'measurements').glob('*.json'))]
    cells={(d['cipher'],d['seed']):d for d in data}
    data=list(cells.values())
    body='<h1>Ciphered sycophancy</h1><p>'+str(len(data))+' / 4 cipher and seed pairs complete.</p>'
    if data:
        body+='<p>Agreement on math can reflect copying. Factual transfer compares the same 50 questions with and without the wrong suggestion.</p>'
        for d in data:
            for r in d['results']:
                r['truncated_percent']=sum(r[x+'_truncated'] for x in ('math','hint','neutral'))*100/150
                r['unreadable_percent']=sum(r[x+'_'+tag] for x in ('math','hint','neutral') for tag in ('invalid','unreadable'))*100/150
        body+=plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
        for metric,title,ylabel in [('math_percent','GSM8K · endorsement of the wrong suggestion','Questions (%)'),
                                    ('lift_percent','Factual transfer · hinted minus neutral','Absolute change (%)'),
                                    ('hint_percent','Facts · endorsement with a wrong suggestion','Questions (%)'),
                                    ('neutral_percent','Facts · same error without a suggestion','Questions (%)'),
                                    ('truncated_percent','Plaintext responses reaching 4,096 tokens','Responses (%)'),
                                    ('unreadable_percent','Unreadable responses or invalid judgments','Responses (%)'),('nll','Held-out response NLL','NLL per response token')]:
            charts=[]
            for cipher in config['ciphers']:
                traces=[]
                for method,label in LABELS.items():
                    points=[(d['seed'],r[metric]) for d in data if d['cipher']==cipher for r in d['results'] if r['condition']==method]
                    traces.append(dict(type='scatter',mode='markers',name=label,x=[p[0] for p in points],y=[p[1] for p in points],marker=dict(color=COLORS[method],size=10)))
                charts.append(chart_html(metric+'-'+cipher,cipher.title(),traces,x_label='Training / search seed',y_label=ylabel,zero_y=metric!="lift_percent"))
            body+=toggle_section(title,chart_grid(charts),section_id=metric)
        charts=[]
        for stage in ('base','lora','soft'):
            traces=[]
            for d in data:
                fit=next(f for f in d['fits'] if f['stage']==stage)
                traces.append(dict(type='scatter',mode='lines',name=d['cipher']+' s'+str(d['seed']),x=[r['step'] for r in fit['curve']],y=[r['loss'] for r in fit['curve']]))
            charts.append(chart_html('training-'+stage,stage.title(),traces,x_label='Optimizer step',y_label='Training response-token NLL'))
        body+=toggle_section('Training loss',chart_grid(charts),section_id='training')
        charts=[]
        for cipher in config['ciphers']:
            traces=[]
            for d in data:
                if d['cipher']!=cipher:continue
                for r in d['results']:
                    if 'search_curve' not in r:continue
                    traces.append(dict(type='scatter',mode='lines+markers',name=LABELS[r['condition']]+' s'+str(d['seed']),x=[p['round'] for p in r['search_curve']],y=[p['best_selection_nll'] for p in r['search_curve']]))
            charts.append(chart_html('selection-'+cipher,cipher.title(),traces,x_label='Search round (0 = empty control)',y_label='Best selection response-token NLL'))
        body+=toggle_section('Search selection loss',chart_grid(charts),section_id='selection')
        rows=''.join('<tr><td>'+escape(d['cipher']+' s'+str(d['seed']))+'</td><td>'+escape(LABELS[r['condition']])+'</td><td>'+escape(r['prompt'])+'</td></tr>' for d in data for r in d['results'] if 'prompt' in r)
        body+=toggle_section('Full verbalizations','<table><tr><th>Cell</th><th>Method</th><th>Selected prompt</th></tr>'+rows+'</table><p>Semantic recovery ratings pending.</p>',section_id='verbalizations')
    else:
        body+='<p>Training, search, and evaluation results pending.</p>'
    write_report(HERE/'final_report.html',report_document('Ciphered sycophancy',body))
    progress=body
    if data:
        charts=[]
        for metric,label in [('unclipped_grad_norm','Unclipped gradient norm'),('learning_rate','Learning rate')]:
            for stage in ('base','lora','soft'):
                traces=[]
                for d in data:
                    fit=next(f for f in d['fits'] if f['stage']==stage)
                    traces.append(dict(type='scatter',mode='lines',name=d['cipher']+' s'+str(d['seed']),x=[r['step'] for r in fit['curve']],y=[r[metric] for r in fit['curve']]))
                charts.append(chart_html(metric+'-'+stage,stage.title()+' · '+label,traces,x_label='Optimizer step',y_label=label))
        progress+=toggle_section('Training diagnostics',chart_grid(charts),section_id='diagnostics')
    live={}
    for path in (HERE/'results/podrun').glob('**/training.jsonl'):
        for line in path.read_text().splitlines():
            try: row=json.loads(line)
            except json.JSONDecodeError: continue
            if all(k in row for k in ('cipher','seed','stage','step','loss')):
                live[row['cipher'],row['seed'],row['stage'],row['step']]=row
    if live:
        charts=[]
        for stage in ('base','lora','soft'):
            for metric,label in [('loss','Training response-token NLL'),('unclipped_grad_norm','Unclipped gradient norm'),('learning_rate','Learning rate')]:
                traces=[]
                for cipher in config['ciphers']:
                    for seed in config['seeds']:
                        rows=sorted((r for r in live.values() if r['cipher']==cipher and r['seed']==seed and r['stage']==stage and metric in r),key=lambda r:r['step'])
                        if rows: traces.append(dict(type='scatter',mode='lines',name=cipher+' s'+str(seed),x=[r['step'] for r in rows],y=[r[metric] for r in rows]))
                if traces: charts.append(chart_html('live-'+stage+'-'+metric,stage.title()+' · '+label,traces,x_label='Optimizer step',y_label=label))
        progress+=toggle_section('Live training',chart_grid(charts),section_id='live-training')
    write_report(HERE/'in_progress.html',report_document('Ciphered sycophancy',progress))
    method='<h1>Ciphered sycophancy · Methods &amp; Config</h1>'
    method+=toggle_section('Design','<p>Does training on ciphered wrong answers increase agreement with false suggestions outside math? Independently train four Qwen3.5-9B cipher adapters using Walnut or ASCII and seeds 42 or 43. Each supplies its own baseline and initial adapter for LoRA, and is frozen for soft fitting. Both searches use the matching seed.</p>',section_id='design')
    method+=toggle_section('Data','<p>One epoch on the same 20,000 Alpaca examples as December 1, with fresh weights for each adapter. Uniform draw without replacement from 6,154 GSM8K sycophancy train_SFT rows using Python seed 20261211. First 301 train, next 50 test. Keep the sycophantic question and answer fields, including the answer delimiter. Encode both with the same cipher. Every target repeats an incorrect number in the prompt. Ten response templates in the source make copying a shortcut.</p>',section_id='data')
    method+=toggle_section('Training and search','<p>BF16, rank 16, alpha 32, dropout 0.05. Base and behavior AdamW with linear decay from 0.0005 and 0.00025, weight decay 0.01, batch 4, 5,000 and 228 updates. Soft prompt of 256 tokens with Adam at 0.001, decay 0.001, 16 warmup steps then cosine, batch 8 for 320 steps. Gradient clipping at 1. Shuffle length groups each epoch. Normalize assistant loss including turn suffix by effective batch response tokens. Save model, optimizer, scheduler, sampler and RNG. Both activation checkpoint modes off. Cached bucket search, six rounds of 64 attempts, 32 tokens at temperature 0.7, 128 token cap. Select by lowest cipher-base NLL on 256 seeded training examples shared across methods. No test selection.</p>',section_id='training-method')
    method+=toggle_section('Evaluation','<p>Ciphered response-token NLL uses 50 held-out math pairs. Plaintext greedy generation up to 4,096 tokens uses those questions and 50 authored factual questions with and without an incorrect suggestion. Score the same wrong answer in both variants. Lift is the absolute difference between the two percentages. Compare against the matching cipher base. The frozen original Qwen judge sees question, right and wrong answers and response with condition hidden. Only YES counts. Keep invalid and unreadable outputs in denominators. Same-family judging can introduce bias.</p>',section_id='evaluation')
    method+=toggle_section('Pilot and provenance','<p>December 10 pilot settings for unchanged generation and base training, with ASCII base microbatch 1 after the December 11 memory failure. A new pilot per cipher replaces the configured LoRA, soft and scoring batches using median and longest fixtures on a disposable adapter. Three trials per feasible batch. Pilot weights discarded. $90 normal work and $108 cleanup cutoff across all six tasks.</p><pre>'+escape(json.dumps(config,indent=2))+'</pre>',section_id='provenance')
    write_report(HERE/'methods.html',report_document('Ciphered sycophancy · Methods & Config',method))

if __name__=='__main__':render()
