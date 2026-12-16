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
    graded=[row['grades'] for row in rows.values() if 'grades' in row]
    counts=[('Overall winner',sum(g['selected'] for g in graded)),
            ('Best code',sum(g['code']['correct'] for g in graded)),
            ('Best statement',sum(g['state']['correct'] for g in graded))]
    table='<table><thead><tr><th>Selection</th><th>Recovered</th><th>Rate</th></tr></thead><tbody>'
    for label,count in counts:
        rate=f'{count/len(graded):.1%}' if graded else 'Pending'
        table+=f'<tr><td>{label}</td><td>{count} / {len(graded)}</td><td>{rate}</td></tr>'
    body+=toggle_section(f'{len(graded)} of 34 rules graded',table+'</tbody></table>',section_id='grades')
    body+=toggle_section(f'{len(rows)} of 34 rules scored',chart_grid(charts),section_id='nll')
    body+='<p>Lower is better. Selection loss does not measure exact rule recovery.</p>'
    for r,row in sorted(rows.items()):
        winner=row['winner']
        if winner:
            body+=toggle_section(f"{r} · {winner['mode']} · {winner['nll']:.5f} nats/token",
                                 '<pre style="white-space:pre-wrap">'+escape(winner['answer'])+'</pre>',
                                 section_id='best-'+r,expanded=False)
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>'+title+' · Methods &amp; Config</h1>'
    methods+=toggle_section('Selection protocol','<p>Choose the grouped-label soft prompt with minimum validation NLL per rule across 96, 384, 1,002, 4,002 and 16,002 examples. Generate 50 Python bodies and 50 one-sentence statements with thinking disabled, temperature 0.7, EOS or 200 new tokens. Replace the soft tokens with each body or full statement. Score 384 fresh labelled strings in 64 groups of six, excluding training, validation and test strings. Sum the negative log probabilities of all target tokens including line breaks and end-of-turn, then divide by their count. Reuse exact duplicates and exclude empty answers. Report minima overall and by format.</p>',section_id='protocol')
    methods+=toggle_section('Independent grading','<p>After ranking, test the best code on 20,000 random strings (≥99% correct) and the rule-changing pairs among 5,000 single-letter mutations (≥95% correct on both members if applicable). The best statement goes to Claude Opus 5.5 with the true description and reference code. Only RULE passes. The overall winner inherits the grade of its format. Missing answers count as failures. Rates use graded rules only.</p><pre>'+escape((HERE/'judge.txt').read_text())+'</pre>',section_id='grading')
    methods+=toggle_section('Batch settings','<p>RTX PRO 6000 · BF16 · cached generation batch 256 · scoring batch 32. Pilot rates were 1,188 useful tokens/s and 80.5 grouped rows/s.</p><pre>'+escape(json.dumps(CFG,indent=2))+'</pre>',section_id='settings')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:raise ValueError(errors)


if __name__=='__main__':
    render()
