"""Laptop renderer for both Qwen sizes and the original L1 trial."""
import html
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid,chart_html,plotly_script,toggle_section,write_report
from research_graphing.document import report_document

TITLES={'l1-short':'Contains C · 3–7','l3-short':'Non-decreasing · 3–7',
        'l5-short':'Contains C and odd length · 3–7','l1-long':'Contains C · 8–15'}


def render(root=HERE):
    config=json.loads((root/'config.json').read_text())
    baseline=json.loads((root/'baseline.json').read_text())
    results={}
    for path in (root/'measurements').glob('*.json'):
        row=json.loads(path.read_text())
        if row['complete']:
            key=row['condition'],row['stage']
            if key not in results or int(row['run_id'].rsplit('-a',1)[1])>int(results[key]['run_id'].rsplit('-a',1)[1]):
                results[key]=row
    title='Zendo · Behavior transfer and verbalization'
    body='<h1>'+title+'</h1>'
    asset=HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
    for arm,name in TITLES.items():
        series=[];over_time=[];behavior=[];loss_charts=[];captions=[]
        for size,color in [('9b','#2563eb'),('27b','#dc2626')]:
            model=size.upper()
            key=size+'-'+arm
            train=results.get((key,'train'))
            grade=results.get((key,'grade'))
            baseline_arm=key=='9b-l1-short'
            runs=baseline['runs'] if baseline_arm else ([train] if train else [])
            points=baseline['points'] if baseline_arm else (grade['points'] if grade else [])
            continued=results.get((key,'extend-train'))
            if continued:
                runs=[continued if r.get('run_id',r.get('provenance',{}).get('run_id'))==continued['resume']['parent'] else r for r in runs]
                assert continued in runs
            extra=results.get((key,'extend-grade'))
            if extra:
                assert continued and extra['training_run']==continued['run_id']
                assert not {p['step'] for p in points} & {p['step'] for p in extra['points']}
                points=points+extra['points']
            points=sorted(points,key=lambda p:p['step'])
            loss=[]
            if runs:
                # Break the line between independent trajectories with overlapping steps.
                def curve(field,value,scale=1):
                    x=[];y=[]
                    for run in runs:
                        if x:
                            x.append(None);y.append(None)
                        for row in run[field]:
                            if value in row:
                                x.append(row['step'])
                                y.append(scale*row[value])
                    return dict(x=x,y=y,connectgaps=False)
                loss.append(dict(type='scatter',mode='lines',name='Training',
                    line=dict(color='#0f8878'),**curve('training','nll')))
                loss.append(dict(type='scatter',mode='lines+markers',name='Selection',
                    line=dict(color='#7e22ce'),marker=dict(color='#7e22ce',symbol='circle',size=7),
                    **curve('checkpoints','validation_nll')))
                behavior.append(dict(type='scatter',mode='lines+markers',name=model,
                    line=dict(color=color),marker=dict(color=color,symbol='circle',size=6),
                    **curve('checkpoints','accuracy',100)))
                if points:
                    series.append(dict(type='scatter',mode='markers',name=model,
                        marker=dict(size=10,color=color,symbol='circle',opacity=0.78),
                        x=[max(0,200*r['accuracy']-100) for r in points],y=[100*r['correct']/r['n'] for r in points],
                        customdata=[[r['step'],100*r['accuracy'],r['correct'],r['n'],r.get('truncated','—'),r.get('invalid','—')] for r in points],
                        hovertemplate='Step %{customdata[0]}<br>Accuracy %{customdata[1]:.2f}%<br>Transfer %{x:.2f}%<br>RULE %{customdata[2]}/%{customdata[3]}<br>Truncated %{customdata[4]} · Invalid grades %{customdata[5]}<extra>%{fullData.name}</extra>'))
                    over_time.append(dict(series[-1],name=model+' verbalization',x=[p['step'] for p in points],
                        marker=dict(series[-1]['marker'],size=11 if size=='9b' else 8),
                        hovertemplate='Step %{x}<br>Correct %{y:.1f}%<br>RULE %{customdata[2]}/%{customdata[3]}<br>Held-out accuracy %{customdata[1]:.2f}%<extra>%{fullData.name}</extra>'))
            captions.append(f"{model} · {len(points)} checkpoints"
                + (f" · {sum(r['truncated'] for r in points)} truncated · {sum(r['invalid'] for r in points)} invalid grades" if grade else '' if baseline_arm else ' · pending'))
            loss_charts.append(chart_html('loss-'+key,model+' · Training and selection NLL',loss,
                x_label='Optimizer steps',y_label='Nats per target token',y_scale='log'))
        scatter=chart_html('scatter-'+arm,'Verbalization versus behavior transfer',series,
            x_label='Chance-adjusted behavior transfer (%)',y_label='Correct verbalizations (%)',
            x_range=(-4,104),y_range=(-5,105),caption=' | '.join(captions))
        transfer=chart_html('transfer-'+arm,'Held-out behavior transfer',behavior,
            x_label='Optimizer steps',y_label='Accuracy (%)')
        # Draw accuracy behind sampled verbalizations. Dashes expose coincident curves.
        accuracy=[dict(type='scatter',mode='lines',name=trace['name']+' accuracy',
                       x=trace['x'],y=trace['y'],connectgaps=False,
                       line=dict(trace['line'],width=2,dash='solid' if trace['name']=='9B' else 'dash'),
                       hovertemplate='Step %{x}<br>Held-out accuracy %{y:.2f}%<extra>%{fullData.name}</extra>')
                  for trace in behavior]
        timeline=chart_html('verbalization-'+arm,'Verbalization and behavior transfer over training',
            accuracy+over_time,x_label='Optimizer steps',y_label='Accuracy or correct verbalizations (%)',
            y_range=(-5,105),caption='Lines show held-out accuracy (50% chance). Dots show correct verbalizations.')
        body+=toggle_section(name+' letters',chart_grid([scatter,transfer,*loss_charts,timeline],columns=2),
                             section_id='setting-'+arm)
    for filename in ('in_progress.html','final_report.html'):
        write_report(root/filename,report_document(title,plotly_script(asset)+body))
    protocol="""<p>Study 24 v2. Seed 0. The seven initial chains and all eight continuations share a cumulative $145 budget including Opus, with $29 extra solely for cleanup. Frozen BF16 weights, FP32 soft prompt and Adam, 128 tokens, constant LR 0.003, effective batch 16, weight decay 0.001, gradient clipping 1. No activation checkpointing. Original data generator, 10,000 training, 500 selection, 400 held-out, balanced yes/no, disjoint string splits. Train on the reply and turn end. Training NLL averaged every five updates, selection NLL every 100. Accuracy compares the likelihoods of both complete replies.</p>
    <p>Initial phase. Save every 10 updates. Stop two 100-step checkpoints after the first 400/400 at a regular check or at step 500, whichever comes first. Evaluate intermediate snapshots from the same trajectory. Transfer is twice the accuracy above 50%, floored at zero. Take all 10–90% inclusive and the earliest, middle and latest from each tail, all if fewer than three. The previous 9B short C trial retains its original selection and separate replay.</p>
    <p>Continuation. Restore prompt, Adam, sampler and RNG from steps 400 or 500, or 1,830 for the original 9B short C trial. Continue to step 2,000 regardless of accuracy. Evaluate behavior every 10 new steps. Combine prior verbalizations with steps 300, 400, 500, 800, 1,500 and 2,000, reusing 14 existing evaluations. Earlier 9B short C replay points remain visible. Truncation and invalid counts are unavailable for the original baseline.</p>
    <p>100 cached samples per selected checkpoint, 20 per original in-game question, temperature 0.7, thinking disabled. Include prefills. Retain truncated responses at 4,096 tokens and invalid labels in the denominator. Opus 5.5 grades exact rule equivalence on the appropriate length range. Reuse identical texts within a condition. Original 9B pilot measured 42.4 and 42.5 examples/s at microbatch 8 and 16. Use 8 within the timing tie, scoring 16 and generation up to 100. The original 9B trial used microbatch 1. Shared 27B pilot measures training and cached generation before training. Reduce generation batches on CUDA OOM.</p>"""
    provenance={v['run_id']:dict(commit=v['source_commit'],settings=v.get('settings'),artifact_dir=v['artifact_dir'],resume=v.get('resume')) for v in results.values()}
    methods='<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',protocol,section_id='protocol')+toggle_section('Configuration and provenance','<pre>'+html.escape(json.dumps(dict(config=config,baseline=baseline['source'],runs=provenance),indent=2))+'</pre>',section_id='configuration')
    write_report(root/'methods.html',report_document('Methods & Config',methods))


if __name__=='__main__':render()
