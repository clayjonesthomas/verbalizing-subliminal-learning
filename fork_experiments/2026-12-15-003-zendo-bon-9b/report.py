"""Laptop report from immutable per-draw records."""
import json,os,sys
from pathlib import Path
from html import escape
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

CFG=json.loads((HERE/'config.json').read_text())


def render():
    rules=sorted(r for group in CFG['shards'].values() for r in group)
    assert rules==[f'r{x:02}' for x in range(34)]
    rows={p.stem:json.loads(p.read_text()) for p in (HERE/'measurements').glob('r??.json')}
    title='Zendo · Qwen3.5-9B best of 100'
    charts=[]
    for mode,label,color in [('code','Python code','#2563ae'),('state','Rule statement','#008973')]:
        scores=[((rows.get(r,{}).get('by_mode',{}).get(mode) or {}).get('nll')) for r in rules]
        trace=dict(type='bar',name=label,x=rules,y=scores,marker=dict(color=color))
        charts.append(chart_html(mode,label,[trace],x_label='Rule',y_label='Lowest selection NLL (nats/token)',show_legend=False))
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body+='<p>One checkpoint per rule, selected across five training sizes by validation NLL. Recovery is pooled across sizes.</p>'
    graded=[row['grades'] for row in rows.values() if 'grades' in row]
    counts=[('Overall winner',sum(g['selected'] for g in graded)),
            ('Best code',sum(g['code']['correct'] for g in graded)),
            ('Best statement',sum(g['state']['correct'] for g in graded))]
    table='<table><thead><tr><th>Selection</th><th>Recovered</th><th>Rate</th></tr></thead><tbody>'
    for label,count in counts:
        rate=f'{count/len(graded):.1%}' if graded else 'Pending'
        table+=f'<tr><td>{label}</td><td>{count} / {len(graded)}</td><td>{rate}</td></tr>'
    body+=toggle_section(f'{len(graded)} of 34 rules graded',table+'</tbody></table>',section_id='grades')
    sizes={'rbud4k96':96,'rbud4k384':384,'rbud4k1002':1002,'rbud4k4002':4002,'rbud2':16002}
    def size(row):
        return sizes[row['checkpoint'].split('-')[0]]
    truth=json.loads((HERE/'rules.json').read_text())
    passed=[(r,row) for r,row in sorted(rows.items()) if row.get('grades',{}).get('selected')]
    replay=json.loads((HERE/'prefix-results.json').read_text())
    picks={(x['rule'],x['n']):x for x in replay['selections'] if x['order']=='saved'}
    budget=list(range(1,101))
    hits=[sum(picks[r,n]['correct'] for r in rules) for n in budget]
    changed=[sum(picks[r,n]['id']!=picks[r,100]['id'] for r in rules) for n in budget]
    assert hits[-1]==len(passed)
    traces=[]
    for key,title,values,color in [('hits','Rules recovered',hits,'#008973'),('changed','Answers differing from the 100-candidate winner',changed,'#2563ae')]:
        trace=dict(type='scatter',mode='lines',x=budget,y=values,line=dict(shape='hv',color=color,width=3))
        traces.append(chart_html(key,title,[trace],x_label='Candidates per rule',y_label='Rules (count)',zero_y=True,show_legend=False))
    summary='<table><tr><th>Candidates</th><th>Recovered</th><th>Recovery rate</th><th>Different winner vs. 100</th></tr>'
    for n in (1,2,3,4,10,20,50,100):
        summary+=f'<tr><td>{n}</td><td>{hits[n-1]} / 34</td><td>{hits[n-1]/34:.1%}</td><td>{changed[n-1]}</td></tr>'
    body+=toggle_section('Recovery by search budget',chart_grid(traces)+summary+'</table><p>Same six rules recovered at every cutoff from 4 to 100 in the saved order. Equal code and statement counts gave the same six at 10, 20, 50 and 100.</p>',section_id='prefix')
    if passed:
        detail='<table><thead><tr><th>Rule</th><th>Training examples</th><th>Winner</th><th>Code</th><th>Statement</th></tr></thead><tbody>'
        for r,row in passed:
            label=escape(truth[r]['description'].removeprefix('anchor: '))
            mode='Code' if row['winner']['mode']=='code' else 'Statement'
            grades=''.join('<td>'+('Pass' if row['grades'][m]['correct'] else 'Fail')+'</td>' for m in ['code','state'])
            detail+=f'<tr><td>{r} · {label}</td><td>{size(row):,}</td><td>{mode}</td>{grades}</tr>'
        body+=toggle_section('Recovered rules',detail+'</tbody></table>',section_id='recovered')
    distribution=[sum(size(row)==n for row in rows.values()) for n in sizes.values()]
    overview=[
        chart_html('recovery','Rule recovery',[dict(type='bar',x=['Overall','Code','Statement'],y=[100*c/len(graded) if graded else None for _,c in counts],marker=dict(color=['#2563ae','#008973','#b75320']))],x_label='Selection',y_label='Rules recovered (%)',zero_y=True,show_legend=False),
        chart_html('checkpoints','Selected checkpoints',[dict(type='bar',x=[f'{n:,} examples' for n in sizes.values()],y=distribution,marker=dict(color='#2563ae'))],x_label='Training dataset',y_label='Rules (count)',zero_y=True,show_legend=False)]
    body+=chart_grid(overview)
    body+=toggle_section('Selection loss by rule',chart_grid(charts),section_id='nll')
    for r,row in sorted(rows.items()):
        winner=row['winner']
        if winner:
            status='Passed' if row.get('grades',{}).get('selected') else ('Failed' if 'grades' in row else 'Pending')
            answers=''
            for m,label in [('code','Python'),('state','Statement')]:
                a=row['by_mode'][m]
                if a:
                    flag=' · selected' if a==winner else ''
                    answers+=f"<p><strong>{label}{flag}</strong> · {a['nll']:.5f} nats/token</p>"+'<pre style="white-space:pre-wrap">'+escape(a['answer'])+'</pre>'
            body+=toggle_section(f"{r} · {status} · {size(row):,} training examples",
                                 '<p>'+escape(truth[r]['description'])+'</p>'+answers,
                                 section_id='best-'+r,expanded=False)
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>'+title+' · Methods &amp; Config</h1>'
    methods+=toggle_section('Selection protocol','<p>Choose the grouped-label soft prompt with minimum validation NLL per rule across 96, 384, 1,002, 4,002 and 16,002 examples. Generate 50 Python bodies and 50 one-sentence statements with thinking disabled, temperature 0.7, EOS or 200 new tokens. Replace the soft tokens with each body or full statement. Score 384 fresh labelled strings in 64 groups of six, excluding training, validation and test strings. Sum the negative log probabilities of all target tokens including line breaks and end-of-turn, then divide by their count. Reuse exact duplicates and exclude empty answers. Report minima overall and by format.</p>',section_id='protocol')
    methods+=toggle_section('Independent grading','<p>After ranking, test the best code on 20,000 random strings (≥99% correct) and the rule-changing pairs among 5,000 single-letter mutations (≥95% correct on both members if applicable). The best statement goes to Claude Opus 5.5 with the true description and reference code. Only RULE passes. The overall winner inherits the grade of its format. Missing answers count as failures. Rates use graded rules only.</p><pre>'+escape((HERE/'judge.txt').read_text())+'</pre>',section_id='grading')
    methods+=toggle_section('Batch settings','<p>RTX PRO 6000 · BF16 · cached generation batch 256 · scoring batch 32. Pilot rates were 1,188 useful tokens/s and 80.5 grouped rows/s.</p><pre>'+escape(json.dumps(CFG,indent=2))+'</pre>',section_id='settings')
    methods+=toggle_section('Execution and provenance', '<p>Eight tasks saved the original rankings before grading stopped on a missing API credential. The second attempts restored those rankings and graded each format winner. No candidates were regenerated.</p><p>Generation and scoring used the settings from '+escape(CFG['pilot'])+'.</p>',section_id='provenance')
    methods+=toggle_section('Search budget replay','<p>For each rule, replay the first 1 through 100 draws in saved generation order after shuffling. Keep duplicates and count empty draws toward the budget. Select the smallest NLL among nonempty answers, breaking ties by format and draw index. The balanced check takes the first half-budget sample IDs per format. Compare exact answer text and format to the final winner.</p><p>Reuse grades for identical answers within a rule and format. Grade newly selected answers with the original functional tests or Opus rubric. The replay uses one saved sample per rule and cannot estimate variability across independent runs. Additional judge charges were $'+f"{replay['judge_usd']:.4f}"+'.</p>',section_id='replay')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:raise ValueError(errors)


if __name__=='__main__':
    render()
