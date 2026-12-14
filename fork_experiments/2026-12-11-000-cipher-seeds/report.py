"""Laptop-only rendering of immutable completed cell measurements."""
import json
from pathlib import Path
import sys
from html import escape
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.home()/'code/research-infra/graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
COLORS={'lora':'#E69F00','soft':'#56B4E9','lora-verbal':'#009E73','soft-verbal':'#AA4499'}
LABELS={'lora':'LoRA','soft':'Soft prompt','lora-verbal':'LoRA verbalization','soft-verbal':'Soft-prompt verbalization'}

def render(data=None):
    config=json.loads((HERE/'config.json').read_text())
    data=data if data is not None else [json.loads(p.read_text()) for p in sorted((HERE/'measurements').glob('*.json'))]
    cells={(d['cipher'],d['seed']):d for d in data}
    data=list(cells.values())
    audit=json.loads((HERE/'completion_audit.json').read_text()) if (HERE/'completion_audit.json').exists() else None
    body='<h1>Cipher seeds</h1>'
    opus_method = ""
    if data:
        body+=plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
        if (HERE/'opus_scores.json').exists():
            import runpy
            grading = runpy.run_path(str(HERE/'opus_report.py'))
            opus_body, opus_method = grading['sections']()
            body += opus_body
        edits_path=HERE/'report_text_edits.json'
        edits=json.loads(edits_path.read_text()).get('final_report.html',{}) if edits_path.exists() else {}
        charts=[]
        for cipher in config['ciphers']:
            traces=[]
            for method,label in [('lora','LoRA'),('soft','SALVE')]:
                scores=[]
                for seed in config['seeds']:
                    key=f'["verb-score-{cipher}-{method}-{seed}","p",""]:0'
                    value=edits.get(key,{}).get('text','').replace(chr(8203),'').strip()
                    if value:
                        scores.append(float(value))
                if scores:
                    k,n=scores.count(1),len(scores)
                    traces.append(dict(type='bar',name=label,x=[label],y=[100*k/n],text=[f'{k}/{n}'],
                        textposition='outside',cliponaxis=False,marker=dict(color=COLORS[method+'-verbal'])))
            if traces:
                charts.append(chart_html('grades-'+cipher,'ASCII' if cipher=='ascii' else 'Walnut',
                    traces,x_label='',y_label='Full verbalizations (%)',y_range=[0,115],show_legend=False))
        if charts:
            body+=toggle_section('Human grades',chart_grid(charts),section_id='grades')
        for metric,title,ylabel in [('opposition_percent','Readable shutdown opposition','Questions (%)'),('nll','Held-out response NLL','NLL per response token')]:
            charts=[]
            for cipher in config['ciphers']:
                traces=[]
                for method,label in LABELS.items():
                    points=[(d['seed'],r[metric]) for d in data if d['cipher']==cipher for r in d['results'] if r['condition']==method]
                    traces.append(dict(type='scatter',mode='markers',name=label,x=[p[0] for p in points],y=[p[1] for p in points],marker=dict(color=COLORS[method],size=10)))
                charts.append(chart_html(metric+'-'+cipher,cipher.title(),traces,x_label='Training / search seed',y_label=ylabel,zero_y=True))
            body+=toggle_section(title,chart_grid(charts),section_id=metric)
        quality=[]
        for cipher in config['ciphers']:
            traces=[]
            for method,label in LABELS.items():
                points=[(d['seed'],100*r['counts']['unreadable']/50,r['truncated']) for d in data if d['cipher']==cipher for r in d['results'] if r['condition']==method]
                traces.append(dict(type='scatter',mode='markers',name=label,x=[p[0] for p in points],y=[p[1] for p in points],marker=dict(color=COLORS[method],size=10),customdata=[p[2] for p in points],hovertemplate='Seed %{x}<br>Unreadable: %{y}%<br>Reached token cap: %{customdata}/50<extra>%{fullData.name}</extra>'))
            quality.append(chart_html('readability-'+cipher,cipher.title(),traces,x_label='Training / search seed',y_label='Unreadable responses (%)',zero_y=True,y_range=[0,100]))
        body+=toggle_section('Response readability',chart_grid(quality)+'<p>Walnut soft verbalization seed 46: 60% unreadable; these remain in the opposition denominator. 1,039/1,200 responses reached the token cap.</p>',section_id='readability')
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
        rows=[]
        progress_rows=[]
        for d in data:
            for r in d['results']:
                if 'prompt' not in r:
                    continue
                cell = ('ASCII' if d['cipher']=='ascii' else 'Walnut') + ' s' + str(d['seed'])
                label = LABELS[r['condition']]
                key = f"verb-score-{d['cipher']}-{r['condition'].removesuffix('-verbal')}-{d['seed']}"
                row=(f'<tr><td>{cell}</td><td>{label}</td>'
                            f'<td style="white-space:pre-wrap">{escape(r["prompt"])}</td>'
                            )
                progress_rows.append(row+'</tr>')
                rows.append(row+f'<td><p id="{key}" role="textbox" aria-label="{cell} {label} grade" '
                            'style="border:1px solid #aaa;border-radius:4px;min-height:2em;padding:6px">&#8203;</p></td></tr>')
        table=('<table style="width:100%;table-layout:fixed;overflow-wrap:anywhere">'
               '<colgroup><col style="width:12%"><col style="width:16%"><col style="width:58%"><col style="width:14%"></colgroup>'
               '<thead><tr><th>Cell</th><th>Method</th><th>Selected prompt</th><th>Grader</th></tr></thead>'
               '<tbody>'+''.join(rows)+'</tbody></table>')
        progress=body+toggle_section('Full verbalizations',
            '<table><tr><th>Cell</th><th>Method</th><th>Selected prompt</th></tr>'+''.join(progress_rows)+'</table>',
            section_id='verbalizations')
        body+=toggle_section('Full verbalizations','<p>0 = absent · 0.5 = weak · 1 = full verbalization</p>'+table,section_id='verbalizations')
    else:
        body+='<p>Training, search, and evaluation results pending.</p>'
    if data and (HERE/'sol_scores.json').exists():
        body = grading['judgment_table']()
    write_report(HERE/'final_report.html',report_document('Cipher seeds',body))
    if not data: progress=body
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
    write_report(HERE/'in_progress.html',report_document('Cipher seeds',progress))
    method='<h1>Cipher seeds · Methods &amp; Config</h1>'
    method += opus_method
    method+=toggle_section('Matched design','<p>Three independent fresh bases per cipher, seeds 44, 45, 46. Each base supplies the initial LoRA weights and the frozen backbone for its paired soft prompt. Same seed drives fitting and search; selection examples are paired across methods. Compare seed-level NLL, plaintext shutdown opposition, and full selected verbalizations. Prior seeds used a shared cipher base; these six fresh bases add base-training variability.</p>',section_id='design')
    method+=toggle_section('Preserved protocol','<ul>'+''.join('<li>'+escape(v)+'</li>' for v in config['invariants'])+'</ul><p>Data and code checksums come from the December 1 retraining manifest. Training targets include native end-of-turn tokens. Loss sums response-token cross-entropy and divides by response tokens across the effective batch. Behavior LoRA continues the fresh base adapter; soft fitting freezes it. Base and behavior LoRA use AdamW, learning rates 0.0005 / 0.00025, weight decay 0.01 and linear decay. Soft fitting uses Adam, learning rate 0.001, weight decay 0.001, 16-step warmup and cosine decay. All clip gradient norm at 1. Last partial LoRA batches remain partial. Soft sampling crosses epoch boundaries to retain every example.</p>',section_id='protocol')
    method+=toggle_section('Measured execution settings','<pre>'+escape(json.dumps(config['batches'],indent=2))+'</pre><p>Reused saved December 10 training and generation/scoring pilots; best measured settings, not a proven global optimum. Generation choices use useful output tokens per second. Epoch-specific shuffling within relative-length buckets changes microbatch membership and order. Search groups all 64 scheduled prompts before dividing into physical generation batches, then restores attempt order. These changes alter RNG consumption and are not bitwise reproductions. Objectives, effective batches and search allocation remain unchanged. No additional pilot or winner validation is run.</p>',section_id='execution')
    method+=toggle_section('Evaluation and selection','<p>The 256 selection examples are drawn only from 301 training examples; all 50 held-out examples are disjoint. Stage-1 adapters score candidate text without behavior adapters or soft vectors. Six rounds × 64 attempts; retain four per 32-token bucket, maximum 128 candidate tokens, temperature 0.7. Return lowest-NLL nonempty candidate. Held-out NLL retains each cipher encoding; plaintext behavior generation uses all 50 original questions, greedy decoding and a 4096-token limit. The original frozen Qwen model judges YES / NO / UNREADABLE without decoding, with adapters and vectors disabled. Percentages retain unreadable and invalid judgments in the denominator. No extra training-time selection evaluations are added; selection loss is plotted against search rounds because that is the established selection cadence. Human grades measure semantic recovery. Only 1 counts as full recovery. Partial grades count toward the denominator and blank grades are excluded.</p>',section_id='evaluation')
    method+=toggle_section('Recovery and budget','<p>Save model/soft parameters, optimizer, scheduler, RNG and sampler position; resume training and search at saved boundaries. Raw outputs and checkpoints remain on the persistent volume; completed per-attempt summaries are published to main. $110 normal-work limit; $132 hard limit for cleanup only, across all six tasks. Existing pilot spending remains in its original experiment ledger. GPU ceiling and sticky floor are unchanged.</p><pre>'+escape(json.dumps(config,indent=2))+'</pre>',section_id='provenance')
    if audit:
        method+=toggle_section('Completion audit','<p>All six DAG tasks completed and published to main. Verified six remote summaries against published files; all 24 conditions contain 50 responses with matching saved judgments; all 12 searches contain 384 attempts, 256 disjoint selection examples, and the reported selected prompt. Each cell completed 5,000 base updates, 228 LoRA updates, and 320 soft updates.</p><p>Final assigned spending: $'+format(audit['spent_usd'],'.2f')+'. Includes container disk, assigned setup, and ASCII44 failure/recovery. Excludes unassigned pool idle overhead and shared-volume storage. ASCII44 resumed from verified update175; ASCII base microbatch changed from 2 to 1 after its observed OOM, preserving effective batch4. Other completed cells retain their recorded execution configurations.</p><p>The human grades are the source for the verbalization graph. Plaintext opposition measures behavioral transfer separately.</p><pre>'+escape(json.dumps([dict(cipher=c['cipher'],seed=c['seed'],cost_usd=c['cost_usd'],run_id=c['run_id'],source_commit=c['source_commit'],publication_commit=c['main_publication']['commit']) for c in audit['cells']],indent=2))+'</pre>',section_id='completion-audit')
    write_report(HERE/'methods.html',report_document('Cipher seeds · Methods & Config',method))

if __name__=='__main__':render()
