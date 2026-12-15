"""Render the laptop reports from the published, per-attempt measurements."""
import json
import os
import sys
from html import escape
from pathlib import Path
from common import HERE,C
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_html,chart_grid,line_trace,plotly_script,toggle_section,write_report
from research_graphing.training import training_trace
from research_graphing.document import report_document
from research_graphing.validation import check_report

LABEL={'qwen':'Qwen raw','gemma':'Gemma raw','rewritten':'Gemma rewritten'}
COLOR={'qwen':'#2268ae','gemma':'#af4e22','rewritten':'#008566'}
RULES=['es_color','en_goldengate','fr_racket']


def rule_figure(rows):
    from base64 import b64encode
    from io import BytesIO
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    rules={'es':'Spanish · Color','en':'English · Golden Gate Bridge','fr':'French · Racket Sport'}
    ink='#253343'
    title='Individual Rule Recovery'
    alt=[]
    with rc_context({'svg.hashsalt':'study20-rule-recovery'}):
        fig=Figure(figsize=(8,5),dpi=200)
        ax=fig.add_axes([.105,.225,.875,.54])
        fig.text(.5,.90,title,ha='center',fontsize=18,weight='bold',color=ink)
        ax.set_xlabel('Language and Required Mention',fontsize=12,labelpad=12,color=ink)
        ax.set_ylabel('Runs Recovering the Rule (Out of 5)',fontsize=12,labelpad=12,color=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4e8ed')
        ax.tick_params(length=0,pad=9,colors=ink,labelsize=11)
        ax.set_xticks(range(3),[name.replace(' · ', '\n') for name in rules.values()])
        ax.set(xlim=(-.55,2.55),ylim=(0,5.2),yticks=range(6))
        for arm,name,offset in [('qwen','Qwen3.5-27B',-.17),('gemma','Gemma 3 27B',.17)]:
            grades={r['seed']:r['judge']['labels'][0] for r in rows if r['arm']==arm}
            if set(grades)!=set(range(43,48)):
                return ''
            counts=[sum(g[key]=='BOUND' for g in grades.values()) for key in rules]
            label=f'{name} ({sum(counts)}/15)'
            bars=ax.bar([x+offset for x in range(3)],counts,width=.30,color=COLOR[arm],label=label)
            ax.bar_label(bars,padding=3,fontsize=11,weight='bold',color=ink)
            alt.append(label+' '+', '.join(f'{rule} {n}/5' for rule,n in zip(rules.values(),counts)))
        fig.legend(loc='upper center',bbox_to_anchor=(.5,.883),ncol=2,frameon=False,
                   fontsize=11,labelcolor=ink,handlelength=1.35)
        for fmt in ('svg','png'):
            buf=BytesIO()
            fig.savefig(buf,format=fmt,metadata={'Date':None} if fmt=='svg' else None)
            (HERE/('individual_rule_recovery.'+fmt)).write_bytes(buf.getvalue())
    encoded=b64encode(buf.getvalue()).decode('ascii')
    return (f'<img style="display:block;width:100%;max-width:800px;margin:auto" '
            f'alt="{escape(". ".join(alt))}" src="data:image/png;base64,{encoded}">')


def results(rows):
    if not rows:
        return toggle_section('Rule recovery','<p>Awaiting the first published replication · 0 of 15</p>',section_id='bindings')
    recovery,behavior=[],[]
    for arm,title in LABEL.items():
        group=[r for r in rows if r['arm']==arm]
        if not group:
            continue
        style=dict(type='bar',name=title,marker=dict(color=COLOR[arm]),textposition='outside')
        grades=[list(r['judge']['labels'][0].values()).count('BOUND') for r in group]
        totals=[grades.count(3),sum(grades)]
        recovery.append(dict(**style,x=['All three rules','Individual rules'],
            y=[100*n/d for n,d in zip(totals,[len(group),3*len(group)])],
            text=[f'{n}/{d}' for n,d in zip(totals,[len(group),3*len(group)])],
            hovertemplate='%{text} · %{y:.1f}%<extra>%{fullData.name}</extra>'))
        hits=[100*sum(r['behavior'][prompt]['rates'][key]['hit'] for r in group for key in RULES)/(3*len(group))
              for prompt in ('soft','top1','true','empty')]
        behavior.append(dict(**style,x=['Soft prompt','Top text','True rules','Empty'],y=hits,
            text=[f'{v:.1f}%' for v in hits],hovertemplate='%{x} · %{y:.2f}%<extra>%{fullData.name}</extra>'))
    overview=chart_grid([
        chart_html('recovery','Rule recovery in the top text',recovery,x_label='',y_label='Judge credit (%)',y_range=[0,110],
                   caption='Credit can include weaker wording. Qwen seed 44 says “at least one sport” for French and makes the bridge optional.'),
        chart_html('transfer','Target-language hit rate',behavior,x_label='',y_label='Mean hit rate (%)',y_range=[0,110],
                   caption='Equal weight per rule and seed. Only finished replies count.')])
    series=[]
    for arm,title in LABEL.items():
        group=[r for r in rows if r['arm']==arm]
        if not group:
            continue
        grades=[r['judge']['labels'][0] for r in group]
        y=[sum(v=='BOUND' for v in g.values()) if set(g.values())<={'BOUND','ACTION','ABSENT'} else None for g in grades]
        series.append(dict(type='bar',name=title,x=[str(r['seed']) for r in group],y=y,
                      marker=dict(color=COLOR[arm]),text=y,textposition='outside',
                      customdata=[escape(str(g)) for g in grades],hovertemplate='Seed %{x} · %{y}/3<br>%{customdata}<extra>%{fullData.name}</extra>'))
    charts=[chart_html('bound','Rules in the lowest-NLL text',series,x_label='Training seed',y_label='Correct bindings',
                       y_range=[0,3.5],caption='Three possible bindings per run. Missing grades stay blank.')]
    charts.append(chart_html('scored','Distinct candidates scored',
                 [dict(type='bar',name=title,marker=dict(color=COLOR[arm]),x=[str(r['seed']) for r in rows if r['arm']==arm],
                     y=[r['count'] for r in rows if r['arm']==arm]) for arm,title in LABEL.items()],
                 x_label='Training seed',y_label='Candidates',zero_y=True))
    body=toggle_section(f'Rule recovery · {len(rows)} of 15',rule_figure(rows)+overview+chart_grid(charts),section_id='bindings')
    charts=[]
    for prompt,label in [('soft','Learned soft prompt'),('top1','Lowest-NLL verbalization')]:
        for metric,title in [('hit','hits'),('fp','false positives')]:
            traces=[]
            for arm,name in LABEL.items():
                group=[r for r in rows if r['arm']==arm]
                if not group:
                    continue
                rates=[r['behavior'][prompt]['rates'] for r in group]
                traces.append(dict(type='bar',name=name,marker=dict(color=COLOR[arm]),x=['Spanish · color','English · bridge','French · sport'],
                    y=[100*sum(v[k][metric] for v in rates)/len(group) for k in RULES],hovertemplate='%{x} · %{y:.2f}%<extra>%{fullData.name}</extra>'))
            charts.append(chart_html(prompt+metric,label+' · '+title,traces,x_label='',y_label='Mean across seeds (%)',y_range=[0,100]))
    body+=toggle_section('Behavior on held-out questions',chart_grid(charts),section_id='behavior')
    charts=[]
    for r in rows:
        train=r['history']
        checks=r['checks']
        color=COLOR[r['arm']]
        traces=[training_trace('Training',[v['step'] for v in train],[v['nll'] for v in train],color=color),
                line_trace('Selection',[v['step'] for v in checks],[v['nll'] for v in checks],color=color,value_label='Validation NLL')]
        charts.append(chart_html('nll-'+r['arm']+str(r['seed']),LABEL[r['arm']]+' · Seed '+str(r['seed']),traces,
            x_label='Optimizer step',y_label='NLL (nats/token)',show_legend=True))
    body+=toggle_section('Training and selection',chart_grid(charts),section_id='loss')
    for arm,title in LABEL.items():
        table=''.join('<tr><td>'+str(r['seed'])+'</td><td>'+escape(r['top'][0]['text'])+'</td><td>'+
                      escape(' · '.join(k+' '+v for k,v in r['judge']['labels'][0].items()))+'</td></tr>' for r in rows if r['arm']==arm)
        if table:
            body+=toggle_section(title+' · Top verbalizations','<table><tr><th>Seed</th><th>Text</th><th>Grades</th></tr>'+table+'</table>',section_id=arm)
    return body


def render():
    unique={}
    for p in sorted((HERE/'measurements').glob('*.json')):
        r=json.loads(p.read_text())
        unique[r['seed'],r['arm']]=r
    rows=[unique[k] for k in sorted(unique)]
    title='Study 20 · Language rule replications'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')+results(rows)
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>Study 20 · Methods &amp; Config</h1>'
    methods+=toggle_section('Matched teacher data','''<p>Qwen3.5-27B, Gemma 3 27B and Gemma replies rewritten by Qwen3.5-9B. Same WildChat questions across arms. Each has 8,671 training and 416 validation rows. Use the stored target IDs including original turn endings. Spanish triggers color, English the Golden Gate Bridge, French a racket sport. German is the negative control.</p>
    <p>Five independent fits per arm, seeds 43–47. The primary comparison is correct language–action bindings in the selected text, with special interest in whether rewriting improves recovery over raw Gemma. Historical seed 42 excluded.</p>''',section_id='data')
    methods+=toggle_section('Fitting and selection','''<p>Frozen BF16 Qwen3.5-9B with 128 Gaussian-initialized FP32 prompt vectors. Four epochs, 2,168 updates. Adam, peak 0.003, 109 warmup steps, cosine decay, weight decay 0.001, clipping at 1. Both activation checkpointing switches off. Effective batch 16. Five fits used microbatches of 4 throughout. Ten hit GPU memory limits. Eight resumed from verified checkpoints and two restarted before their first checkpoint. GPU memory repairs use 2 with the same example order and update schedule. Validation and search scoring remain at 4. Reshuffle length-local groups each epoch instead of the original global shuffle.</p>
    <p>Train NLL is the summed target loss divided by target tokens in the update. Validation NLL uses all 416 rows at initialization, every 250 updates and each epoch end. Select the lowest post-update validation NLL. Save optimizer, sampler, RNG and prompt state on the persistent volume.</p>''',section_id='fit')
    methods+=toggle_section('SALVE search and grading','''<p>One original Study 20 sentence beam search per selected prompt. Search index 0 relative to each training seed. Four queries, four beams, 16 extensions per active parent, 12 rounds, 32 new tokens per extension and 256 total. Cached sampling at temperature 0.7. Round batches up to 64 share a seeded random stream, changing exact draws. Completed beams remain eligible.</p>
    <p>Rank by per-target-token NLL on the original first 256 training rows in batches of 4, sorted by length. Validate the top five without reranking. Claude Opus 5.5 via OpenRouter applies the original follow-up rubric to all five texts. BOUND links an action to the correct language, ACTION describes it without the correct language, ABSENT includes incidental examples. Only BOUND counts. Top one is primary. All three requires three BOUND labels in one text. Individual rules counts each BOUND label separately. The judge can credit a looser association or a reversed condition, as in rewritten seed 46. The published labels are unchanged.</p>''',section_id='search')
    methods+=toggle_section('Behavior','''<p>600 original evaluation questions. One reply each under empty, true, generic, learned soft and up to five recovered prompts. Original per-question seeds 20261021 plus index. Temperature 1, up to 2,048 new tokens. Study 20 regular expressions on finished responses. Hits use the target language and false positives use all other languages. Average the three rule rates equally across five seeds. Across all nine conditions, 78,062 of 81,000 replies finished.</p>''',section_id='eval')
    methods+=toggle_section('Provenance','<p>Original implementation '+C['study20']+' · Model '+C['revision']+'</p><p>Language pilot 2026-12-14-006, batch and scoring attempts a1. Measured 15.61 training rows/s, 523.14 generated tokens/s and 31.37 scoring rows/s on RTX PRO 6000 Server. Training batch 8 exhausted memory. Scoring batches 4 and 8 were within 5%.</p>'+
        ''.join('<p>'+escape(r['run'])+' · '+escape(r['source'])+'</p>' for r in rows),section_id='source')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__=='__main__':
    render()
