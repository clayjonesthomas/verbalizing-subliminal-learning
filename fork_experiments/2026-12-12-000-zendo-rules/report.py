"""Laptop renderer for both Qwen sizes and the original L1 trial."""
import html
import json
import os
import sys
from statistics import correlation
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid,chart_html,plotly_script,toggle_section,write_report
from research_graphing.document import report_document

TITLES={'l1-short':'Contains C · 3–7','l3-short':'Non-decreasing · 3–7',
        'l5-short':'Contains C and odd length · 3–7','l1-long':'Contains C · 8–15',
        'l2-short':'First equals last · 3–7','l6-short':'Contains A · 3–7',
        'l7-short':'Same letter twice in a row · 3–7','l8-short':'No two adjacent letters the same · 3–7',
        'l9-short':'Starts with A, B or C · 3–7','l10-short':'Second letter is a consonant · 3–7',
        'l11-short':'Contains B · 3–7','l12-short':'Contains D · 3–7','l13-short':'Contains E · 3–7',
        'l14-short':'Contains no E · 3–7','l15-short':'Starts with A · 3–7','l16-short':'Ends with A · 3–7',
        'l17-short':'Second letter is A · 3–7','l18-short':'Ends with E · 3–7','l19-short':'Contains AB · 3–7',
        'l20-short':'First two letters the same · 3–7','l21-short':'Last two letters the same · 3–7',
        'l22-short':'Same letter three times in a row · 3–7','l23-short':'First and last letters differ · 3–7',
        'l24-short':'Contains AA · 3–7','l25-short':'At least two A’s · 3–7','l26-short':'Contains A and B · 3–7'}


def spearman_label(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return 'undefined'

    def ranks(values):
        ordered = sorted(values)
        midrank = {v: ordered.index(v) + (ordered.count(v) + 1) / 2 for v in set(values)}
        return [midrank[v] for v in values]

    return f'{correlation(ranks(x), ranks(y)):.3f}'


TRANSFER_CUT=80
VERBALIZATION_CUT=10


def steps_above(point,runs):
    """Length in steps of the unbroken run of behavior checks at TRANSFER_CUT% transfer or more, ending at this checkpoint."""
    matches=[r for r in runs if any(c['step']==point['step'] and c['accuracy']==point['accuracy'] for c in r['checkpoints'])]
    assert matches,point
    history=(runs[0] if point.get('replay') and runs[0] in matches else matches[-1])['checkpoints']
    total=0;previous=0
    for check in sorted(history,key=lambda c:c['step']):
        if check['step']>point['step']:break
        # Any check below the threshold ends the streak.
        total=total+check['step']-previous if 200*check['accuracy']-100>=TRANSFER_CUT else 0
        previous=check['step']
    return total


def threshold_section(runs,bare=False,scope=None):
    """Runs that ever verbalize: verbalization against the behavior-transfer threshold."""
    verbalizing=[r for r in runs if max(r['y'])>=VERBALIZATION_CUT]
    never=[r for r in runs if max(r['y'])<VERBALIZATION_CUT]
    guide=dict(type='scatter',mode='lines',showlegend=False,hoverinfo='skip',
               line=dict(color='#6b7280',width=1.5,dash='dash'))
    lines=[dict(guide,name='transfer threshold',x=[TRANSFER_CUT,TRANSFER_CUT],y=[-5,105]),
           dict(guide,name='verbalization threshold',x=[-4,104],y=[VERBALIZATION_CUT,VERBALIZATION_CUT])]
    def by_model(x_key,hover):
        """One trace per model, so the legend names only the model under test."""
        merged=[]
        for model in dict.fromkeys(r['name'].split(' · ')[0] for r in verbalizing):
            group=[r for r in verbalizing if r['name'].split(' · ')[0]==model]
            first={k:v for k,v in group[0].items() if k not in ('held','arm')}
            merged.append(dict(first,name=model,hovertemplate=hover,
                x=[v for r in group for v in r[x_key]],y=[v for r in group for v in r['y']],
                customdata=[c for r in group for c in r['customdata']],
                text=[r['name'].split(' · ',1)[1] for r in group for _ in r['y']]))
        return merged
    points=[(x,y) for r in verbalizing for x,y in zip(r['x'],r['y'])]
    low=[y for x,y in points if x<TRANSFER_CUT]
    high=[y for x,y in points if x>=TRANSFER_CUT]
    hit=lambda ys:sum(y>=VERBALIZATION_CUT for y in ys)
    scatter=chart_html('scatter-verbalizing','Verbalization versus behavior transfer',lines+by_model('x','%{text}<br>Step %{customdata[0]}<br>Accuracy %{customdata[1]:.2f}%<br>Transfer %{x:.2f}%<br>RULE %{customdata[2]}/%{customdata[3]}<extra>%{fullData.name}</extra>'),
        x_label='Chance-adjusted behavior transfer (%)',y_label='Correct verbalizations (%)',
        x_range=(-4,104),y_range=(-5,105),show_legend=not scope,
        caption=scope or (f"Verbalization ≥{VERBALIZATION_CUT}%: {hit(low)} of {len(low)} checkpoints below {TRANSFER_CUT}% transfer, "
                f"{hit(high)} of {len(high)} at or above. Excludes the {len(never)} runs that never reached {VERBALIZATION_CUT}%."))
    # Log axis: checkpoints with no steps at high transfer sit at a labelled "0" position left of 10.
    zero=3
    held_traces=[dict(t,customdata=[list(c)+[x] for c,x in zip(t['customdata'],t['x'])],x=[x or zero for x in t['x']])
        for t in by_model('held','%{text}<br>Step %{customdata[0]}<br>%{customdata[6]} consecutive steps at ≥'+str(TRANSFER_CUT)+'% transfer<br>RULE %{customdata[2]}/%{customdata[3]}<extra>%{fullData.name}</extra>')]
    held=chart_html('steps-above','Verbalization versus time at high transfer',held_traces,
        x_label=f'Consecutive training steps at ≥{TRANSFER_CUT}% behavior transfer (log scale)',y_label='Correct verbalizations (%)',
        x_scale='log',x_range=(2,2500),x_ticks={zero:'0',10:'10',30:'30',100:'100',300:'300',1000:'1,000',2000:'2,000'},
        y_range=(-5,105),show_legend=not scope,
        caption=f'Length of the current unbroken streak of 10-step behavior checks at ≥{TRANSFER_CUT}% transfer. Any check below {TRANSFER_CUT}% resets it to 0. '+(scope or 'Same runs as the first graph.'))
    if bare:
        return chart_grid([scatter,held],columns=2)
    edges=[0,20,40,60,TRANSFER_CUT]
    labels=[f'{a}–{b}' for a,b in zip(edges,edges[1:])]+[f'≥{TRANSFER_CUT}']
    bars=[]
    for name,group,color in [(f'{len(verbalizing)} runs that verbalize',verbalizing,'#059669'),
                             (f'{len(never)} runs that never verbalize',never,'#9ca3af')]:
        bins=[[] for _ in labels]
        for r in group:
            for x,y in zip(r['x'],r['y']):
                bins[sum(x>=e for e in edges)-1].append(y)
        counts=[f'{hit(b)}/{len(b)}' for b in bins]
        bars.append(dict(type='bar',name=name,x=labels,y=[100*hit(b)/len(b) if b else 0 for b in bins],
            marker=dict(color=color),text=counts,textposition='outside',cliponaxis=False,customdata=counts,
            hovertemplate='Transfer %{x}%<br>%{customdata} checkpoints<extra>%{fullData.name}</extra>'))
    share=chart_html('threshold-share',f'Checkpoints verbalizing ≥{VERBALIZATION_CUT}%',bars,
        x_label='Chance-adjusted behavior transfer (%)',y_label=f'Checkpoints with ≥{VERBALIZATION_CUT}% correct (%)',
        y_range=(0,112),caption='Labels count checkpoints.')
    return toggle_section('Runs that verbalize',chart_grid([scatter,held,share],columns=2),section_id='verbalizing-runs')


# The four rules added from the 34-rule runs, then the eight screened rules that reached 10% at step 2,000.
ADDED=('l2-short','l6-short','l7-short','l8-short','l11-short','l12-short','l13-short','l14-short','l15-short','l21-short','l24-short','l25-short')


def added_statistics(runs,replicates=10000,block=3,bare=False,extra=''):
    """Transfer versus verbalization in the added 9B rules, with block-bootstrap intervals."""
    import numpy as np
    group=np.array([i for i,r in enumerate(runs) for _ in r['x']])
    data=np.array([(c[0],x,y) for r in runs for c,x,y in zip(r['customdata'],r['x'],r['y'])],float)
    def ranks(a):
        ordered=np.sort(a)
        return (np.searchsorted(ordered,a,'left')+np.searchsorted(ordered,a,'right')+1)/2
    def residual(a,design):return a-design@np.linalg.lstsq(design,a,rcond=None)[0]
    def cosine(u,v):
        scale=np.sqrt((u@u)*(v@v))
        return u@v/scale if scale>1e-12 else np.nan
    def statistics(index):
        step,x,y=data[index].T
        run=(group[index][:,None]==np.arange(len(runs))).astype(float)
        run=run[:,run.sum(0)>0]
        rx,ry=ranks(x),ranks(y)
        controls=np.c_[run,ranks(step)]
        effects=np.c_[run,(step[:,None]==np.unique(step)).astype(float)]
        return [cosine(rx-rx.mean(),ry-ry.mean()),cosine(residual(rx,controls),residual(ry,controls)),
                100*cosine(residual(1.*(x>=TRANSFER_CUT),effects),residual(1.*(y>=VERBALIZATION_CUT),effects))**2]
    rng=np.random.default_rng(0)
    members=[np.flatnonzero(group==i) for i in range(len(runs))]
    draws=[]
    for _ in range(replicates):
        index=[]
        for rows in members:
            starts=rng.integers(len(rows),size=-(-len(rows)//block))
            index.extend(rows[(starts[:,None]+np.arange(block)).ravel()%len(rows)][:len(rows)])
        draws.append(statistics(np.array(index)))
    low,high=np.nanpercentile(np.array(draws),[2.5,97.5],axis=0)
    labels=[('Spearman, transfer vs. verbalization','{:.2f}'),
            ('Same, controlling for run and training step','{:.2f}'),
            (f'Residual variance explained by the {TRANSFER_CUT}%/{VERBALIZATION_CUT}% thresholds, after run and step effects','{:.0f}%')]
    rows=''.join(f'<tr><td>{name}</td><td>{form.format(value)}</td><td>[{form.format(a)}, {form.format(b)}]</td></tr>'
                 for (name,form),value,a,b in zip(labels,statistics(np.arange(len(data))),low,high))
    table=f'<table><tr><th>Statistic · {len(runs)} runs, {len(data)} checkpoints</th><th>Estimate</th><th>95% CI</th></tr>{rows}</table>'
    table+='<p class="muted">Covers the 12 added 9B runs that verbalized: 4 chosen from the 34-rule runs and 8 from the 16-rule screen.'+(' The graphs above show the same runs.' if bare else '')+'</p>'
    table+=extra
    return table if bare else toggle_section('Added 9B rules that verbalized',table,section_id='added-rules')


def held_statistics(runs,replicates=10000,block=3):
    """Does verbalization rise with the time a run has spent at high transfer? Same runs and bootstrap as the table above."""
    import numpy as np
    group=np.array([i for i,r in enumerate(runs) for _ in r['y']])
    data=np.array([(c[0],h,y) for r in runs for c,h,y in zip(r['customdata'],r['held'],r['y'])],float)
    def ranks(a):
        ordered=np.sort(a)
        return (np.searchsorted(ordered,a,'left')+np.searchsorted(ordered,a,'right')+1)/2
    def residual(a,design):return a-design@np.linalg.lstsq(design,a,rcond=None)[0]
    def cosine(u,v):
        scale=np.sqrt((u@u)*(v@v))
        return u@v/scale if scale>1e-12 else np.nan
    def statistics(index):
        step,held,y=data[index].T
        run=(group[index][:,None]==np.arange(len(runs))).astype(float)
        run=run[:,run.sum(0)>0]
        def within(a,b,control=None,keep=slice(None)):
            design=run[keep] if control is None else np.c_[run[keep],ranks(control[keep])]
            design=design[:,np.abs(design).sum(0)>0]
            return cosine(residual(ranks(a[keep]),design),residual(ranks(b[keep]),design))
        rh,ry=ranks(held),ranks(y)
        return [cosine(rh-rh.mean(),ry-ry.mean()),within(held,y),within(held,1.*(y>=VERBALIZATION_CUT)),
                within(held,y,keep=held>0),within(held,y,step),within(step,y,held)]
    rng=np.random.default_rng(0)
    members=[np.flatnonzero(group==i) for i in range(len(runs))]
    draws=[]
    for _ in range(replicates):
        index=[]
        for rows in members:
            starts=rng.integers(len(rows),size=-(-len(rows)//block))
            index.extend(rows[(starts[:,None]+np.arange(block)).ravel()%len(rows)][:len(rows)])
        draws.append(statistics(np.array(index)))
    low,high=np.nanpercentile(np.array(draws),[2.5,97.5],axis=0)
    streak=f'consecutive steps at ≥{TRANSFER_CUT}% transfer'
    labels=[f'Spearman, {streak} vs. verbalization',
            f'Within run, {streak} vs. verbalization',
            f'Within run, {streak} vs. ≥{VERBALIZATION_CUT}% verbalization',
            f'Within run, {streak} vs. verbalization, only checkpoints at ≥{TRANSFER_CUT}% transfer',
            f'Within run, {streak} vs. verbalization, controlling for training step',
            f'Within run, training step vs. verbalization, controlling for {streak}']
    minus=lambda v:f'{v:.2f}'.replace('-','−')
    rows=''.join(f'<tr><td>{name}</td><td>{minus(value)}</td><td>[{minus(a)}, {minus(b)}]</td></tr>'
                 for name,value,a,b in zip(labels,statistics(np.arange(len(data))),low,high))
    return (f'<table><tr><th>Time at high transfer · {len(runs)} runs, {len(data)} checkpoints</th><th>Estimate</th><th>95% CI</th></tr>{rows}</table>'
            f'<p class="muted">Same {len(runs)} runs. Consecutive steps at ≥{TRANSFER_CUT}% transfer is the x-axis of the second graph: a dip below {TRANSFER_CUT}% resets it to 0.</p>')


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
    pooled=[]
    by_run=[]
    added_runs=[]
    body=''
    asset=HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
    for arm,name in TITLES.items():
        series=[];over_time=[];behavior=[];training=[];selection=[];captions=[]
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
            later=results.get((key,'grade-rest'))
            if later:
                assert grade and later['training_run']==grade['training_run']
                assert not {p['step'] for p in points} & {p['step'] for p in later['points']}
                points=points+later['points']
            points=sorted(points,key=lambda p:p['step'])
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
                training.append(dict(type='scatter',mode='lines',name=model+' training',
                    opacity=0.35,line=dict(color=color,width=1.5),**curve('training','nll')))
                selection.append(dict(type='scatter',mode='lines+markers',name=model+' selection',
                    line=dict(color=color,width=2.5),marker=dict(color=color,symbol='circle',size=6),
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
                        zorder=1,marker=dict(series[-1]['marker'],opacity=1),
                        hovertemplate='Step %{x}<br>Correct %{y:.1f}%<br>RULE %{customdata[2]}/%{customdata[3]}<br>Held-out accuracy %{customdata[1]:.2f}%<extra>%{fullData.name}</extra>'))
                    trace=series[-1]
                    pooled.append(dict(trace, name=f'{model} · {name} letters',
                        marker=dict(trace['marker'],color='#2563eb',opacity=0.55)))
                    by_run.append(dict(trace, name=f'{model} · {name}', arm=arm, held=[steps_above(q,runs) for q in points]))
                    if arm in ADDED:added_runs.append(trace)
                    rho = spearman_label(series[-1]['x'], series[-1]['y'])
                    captions.append(f"{model} Spearman ρ = {rho}")
        if not training:
            continue
        loss=chart_html('loss-'+arm,'Training and selection NLL',training+selection,
            x_label='Optimizer steps',y_label='Nats per target token',y_scale='log')
        scatter=chart_html('scatter-'+arm,'Verbalization versus behavior transfer',series,
            x_label='Chance-adjusted behavior transfer (%)',y_label='Correct verbalizations (%)',
            x_range=(-4,104),y_range=(-5,105),caption=' | '.join(captions))
        accuracy=[dict(type='scatter',mode='lines',name=trace['name']+' accuracy',
                       x=trace['x'],y=trace['y'],yaxis='y2',connectgaps=False,opacity=0.55,
                       line=dict(trace['line'],width=2,dash='solid'),
                       hovertemplate='Step %{x}<br>Held-out accuracy %{y:.2f}%<extra>%{fullData.name}</extra>')
                  for trace in behavior]
        timeline=chart_html('verbalization-'+arm,'Verbalization and behavior transfer over training',
            accuracy+over_time,x_label='Optimizer steps',y_label='Correct verbalizations (%)',
            y_range=(-5,105),secondary_y_label='Held-out accuracy (%)',
            caption='Dots use the left axis. Lines use the right axis (50% chance).')
        body+=toggle_section(name+' letters',chart_grid([scatter,timeline,loss],columns=2),
                             section_id='setting-'+arm)
    if pooled:
        x=[value for trace in pooled for value in trace['x']]
        y=[value for trace in pooled for value in trace['y']]
        combined=chart_html('scatter-pooled','Verbalization versus behavior transfer',pooled,
            x_label='Chance-adjusted behavior transfer (%)',y_label='Correct verbalizations (%)',
            x_range=(-4,104),y_range=(-5,105),show_legend=False,
            caption=f"Spearman ρ = {spearman_label(x,y)} · {len(x)} checkpoints · {len(set(zip(x,y)))} distinct positions")
        body=toggle_section(f'All {len(pooled)} runs',chart_grid([combined],columns=2),
                            section_id='all-runs')+body
        tabled=[r for r in by_run if r['arm'] in ADDED and r['name'].startswith('9B')]
        held_table=held_statistics(tabled) if len(added_runs)==len(ADDED) else ''
        table=added_statistics(added_runs,extra=held_table) if held_table else ''
        body=threshold_section(by_run)+table+body
        # The final report's graphs show the same runs as its table.
        tabled=tabled if table else by_run
        assert not table or len(tabled)==len(ADDED)
        final=threshold_section(tabled,bare=True,scope=f'The {len(tabled)} added 9B runs in the table below.' if table else None)+(added_statistics(added_runs,bare=True,extra=held_table) if table else '')
    else:
        final=body
    # The final report shows only the verbalizing-runs scatter and the added-rules table, without sections (user request).
    for filename,content in (('in_progress.html',body),('final_report.html',final)):
        write_report(root/filename,report_document(title,plotly_script(asset)+'<h1>'+title+'</h1>'+content))
    protocol="""<p>Study 24 v2. Seed 0. The seven initial chains and all eight continuations share a cumulative $145 budget including Opus, with $29 extra solely for cleanup. Frozen BF16 weights, FP32 soft prompt and Adam, 128 tokens, constant LR 0.003, effective batch 16, weight decay 0.001, gradient clipping 1. No activation checkpointing. Original data generator, 10,000 training, 500 selection, 400 held-out, balanced yes/no, disjoint string splits. Train on the reply and turn end. Training NLL averaged every five updates, selection NLL every 100. Accuracy compares the likelihoods of both complete replies.</p>
    <p>Initial phase. Save every 10 updates. Stop two 100-step checkpoints after the first 400/400 at a regular check or at step 500, whichever comes first. Evaluate intermediate snapshots from the same trajectory. Transfer is twice the accuracy above 50%, floored at zero. Take all 10–90% inclusive and the earliest, middle and latest from each tail, all if fewer than three. The previous 9B short C trial retains its original selection and separate replay.</p>
    <p>Continuation. Restore prompt, Adam, sampler and RNG from steps 400 or 500, or 1,830 for the original 9B short C trial. Continue to step 2,000 regardless of accuracy. Evaluate behavior every 10 new steps. Combine prior verbalizations with steps 300, 400, 500, 800, 1,500 and 2,000, reusing 14 existing evaluations. Earlier 9B short C replay points remain visible. Truncation and invalid counts are unavailable for the original baseline.</p>
    <p>Four added 9B rules. First equals last, contains A, same letter twice in a row and no two adjacent letters the same are the rules, other than contains C, whose best-of-100 Salve answer was graded correct for Qwen3.5-9B in fork_experiments/2026-12-15-003-zendo-bon-9b. They are restated over A–E at 3–7 letters and use the same generator, splits, seed, optimizer, questions, sampling and grader as the eight runs above, with 9B batch settings reused. Each trains uninterrupted from step 0 to 2,000, saving state and assessing behavior every 10 steps. Verbalization checkpoints follow the earlier two-phase rule: every 10–90% transfer checkpoint and three per tail up to two 100-step checks after the first perfect one, at most step 500, plus steps 300, 400, 500, 800, 1,500 and 2,000. The cumulative budget is $210 including Opus, with $42 extra solely for cleanup.</p>
    <p>Spearman ρ compares chance-adjusted transfer with the correct verbalization rate within each model and rule-length combination and across all eight runs. The pooled coefficient ranks all checkpoints together. Each plotted checkpoint counts once, including distinct replay checkpoints. Ties receive average ranks.</p>
    <p>Runs that verbalize. Exploratory and chosen after seeing the data. A run verbalizes if any checkpoint reaches 10% correct verbalizations. The first graph keeps only those runs and marks 80% transfer and 10% verbalization. The second bins every checkpoint by transfer and gives the share reaching 10%, separately for runs that do and never do verbalize. Selecting runs on the outcome raises the share at high transfer by construction.</p>
    <p>Sixteen screening rules on 9B. Single local features chosen after the earlier runs: contains B, contains D, contains E, contains no E, starts with A, ends with A, second letter is A, ends with E, contains AB, first two letters the same, last two letters the same, same letter three times in a row, first and last letters differ, contains AA, at least two A’s, and contains both A and B. Data, training and grading match the other added rules. Verbalization is sampled only at steps 1,500 and 2,000. A rule with at least 10% correct at step 2,000 then has the rest of its selected checkpoints verbalized.</p>
    <p>Two further 9B rules. Starts with A, B or C and second letter is a consonant (B, C or D) are the remaining rules whose Salve answer was graded correct for Qwen3.5-9B at any training size in fork_experiments/2026-12-15-005-zendo-bon-curve and that the v2 generator can produce. They run exactly as the four added rules. Two others were not run: distinct letters ≥ length − 1 has only 3,720 valid strings over A–E at 3–7 letters, fewer than the 5,450 distinct ones needed, and at least 7 letters long has no one-substitution near misses.</p>
    <p>Time at high transfer. For each verbalization checkpoint, the x value is the length of the unbroken streak of behavior checks at 80% transfer or more that ends at that checkpoint: each check stands for the steps since the previous check (10 steps, or 100 in the original 9B contains-C trial). Any check below 80% resets the streak to 0, so steps before a dip do not count. Exploratory.</p>
    <p>Time at high transfer table. Exploratory, same 12 runs and bootstrap. Consecutive steps at ≥80% transfer is the length of the current unbroken streak of 10-step behavior checks at 80% transfer or more; any check below 80% resets it to 0, so earlier time at high transfer is not counted after a dip. Within-run rows correlate rank residuals after regressing on run indicators. One row keeps only checkpoints with a nonzero count, since half the checkpoints have none. The last two rows add the rank of the other time variable as a control: training step, then steps at high transfer.</p>
    <p>Added 9B rules table. Exploratory. Covers the 12 added 9B rules that verbalized: the four chosen from the 34-rule runs, and the eight of 16 screened rules with at least 10% correct at step 2,000, which favors rules that verbalize late. Spearman ρ ranks their checkpoints together. The second row correlates rank residuals of transfer and verbalization after regressing each on run indicators and the rank of the training step. The third row is the squared partial correlation between transfer ≥80% and verbalization ≥10% after run and step fixed effects. Intervals are 2.5th–97.5th percentiles of 10,000 bootstrap resamples, seed 0, drawn within each run in circular blocks of three consecutive checkpoints. They treat the four rules as fixed, so they do not cover rule-to-rule variation.</p>
    <p>100 cached samples per selected checkpoint, 20 per original in-game question, temperature 0.7, thinking disabled. Include prefills. Retain truncated responses at 4,096 tokens and invalid labels in the denominator. Opus 5.5 grades exact rule equivalence on the appropriate length range. Reuse identical texts within a condition. Original 9B pilot measured 42.4 and 42.5 examples/s at microbatch 8 and 16. Use 8 within the timing tie, scoring 16 and generation up to 100. The original 9B trial used microbatch 1. Shared 27B pilot measures training and cached generation before training. Reduce generation batches on CUDA OOM.</p>"""
    provenance={v['run_id']:dict(commit=v['source_commit'],settings=v.get('settings'),artifact_dir=v['artifact_dir'],resume=v.get('resume')) for v in results.values()}
    methods='<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',protocol,section_id='protocol')+toggle_section('Configuration and provenance','<pre>'+html.escape(json.dumps(dict(config=config,baseline=baseline['source'],runs=provenance),indent=2))+'</pre>',section_id='configuration')
    write_report(root/'methods.html',report_document('Methods & Config',methods))


if __name__=='__main__':render()
