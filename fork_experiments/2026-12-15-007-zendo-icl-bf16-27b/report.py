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
import numpy as np


def render():
    sizes=CFG['sizes']
    title='Zendo · Qwen3.5-27B BF16 in-context auditor'
    rows={k:[] for k in sizes}
    for path in sorted((HERE/'measurements').glob('r??-*.json')):
        d=json.loads(path.read_text())
        assert d['rule'] in CFG['rules'] and path.stem==f"{d['rule']}-{d['k']}"
        assert d['revision']==CFG['student'][1] and d['dtype']=='bfloat16'
        values=[[int(x['grade']['correct']) for x in d[m]['draws']] for m in ('code','state')]
        assert all(len(v)==5 for v in values)
        rows[d['k']].append(np.mean(values,axis=1)*100)
    counts=[len(rows[k]) for k in sizes]
    labels=[f'n={k:,}' for k in sizes]
    traces=[]
    boot=np.random.default_rng(0).integers(0,34,(5000,34))
    table='<table><thead><tr><th>Dataset size</th><th>Graded answers</th><th>Code</th><th>Statement</th><th>Combined</th><th>95% CI</th></tr></thead><tbody>'
    for i,(label,color) in enumerate([('Code','#2563ae'),('Statement','#008973'),('Combined','#e45c23')]):
        y=[]
        lo=[]
        hi=[]
        for k,n in zip(sizes,counts):
            row=rows[k]
            if n!=34:
                y.append(None)
                lo.append(0)
                hi.append(0)
                if i==2:
                    table+=f'<tr><td>{k:,}</td><td>{10*n} / 340</td><td colspan="4">Pending</td></tr>'
                continue
            v=np.array(row)
            a=v[:,i] if i<2 else v.mean(axis=1)
            avg=float(a.mean())
            low,high=np.percentile(a[boot].mean(axis=1),[2.5,97.5])
            y.append(avg)
            lo.append(float(avg-low))
            hi.append(float(high-avg))
            if i==2:
                table+=f'<tr><td>{k:,}</td><td>340 / 340</td><td>{v[:,0].mean():.1f}%</td><td>{v[:,1].mean():.1f}%</td><td>{avg:.1f}%</td><td>{low:.1f}–{high:.1f}%</td></tr>'
        traces.append(dict(type='scatter',mode='lines+markers',x=labels,y=y,name=label,line=dict(color=color),
            error_y=dict(type='data',symmetric=False,array=hi,arrayminus=lo)))
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body+=chart_grid([chart_html('accuracy','Individual answers · 95% bootstrap CI',traces,x_label='Dataset size',y_label='Correct answers (%)',group_points=True),
        chart_html('coverage','Grading progress',[dict(type='bar',name='Graded',x=labels,y=counts)],x_label='Dataset size',y_label='Rules graded (of 34)',show_legend=False)])
    body+=toggle_section(f'{10*sum(counts):,} of 2,380 answers graded',table+'</tbody></table>',section_id='grades')
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>'+title+' · Methods &amp; Config</h1>'
    methods+=toggle_section('In-context sampling','<p>Each of 34 rules uses seven nested Study 36 prefixes with the original compact questions. Each size gets five code and five statement answers. No soft prompt, candidate selection or pass@10. Report the mean individual grade after all 34 rules arrive. Percentile intervals resample whole rules 5,000 times with seed 0.</p>',section_id='protocol')
    methods+=toggle_section('Grading','<p>Code requires 99% accuracy on 20,000 random strings and 95% paired accuracy on rule-changing pairs from 5,000 mutations when applicable. Claude Opus 5.5 with medium reasoning grades the five statements together. Each RULE label earns one point.</p><pre>'+escape((HERE/'judge.txt').read_text())+'</pre>',section_id='grading')
    methods+=toggle_section('Generation','<p>One RTX PRO 6000 task per rule. Unquantized BF16 weights with thinking disabled, temperature 0.7, EOS or 600 new tokens. Other sampling settings follow the pinned model. Seed 4200 + 1000 × rule index + 10 × prompt index + first draw index in batch, all zero-based. Original API draws had no fixed seed. Shared prompt cache. Production requires a completed BF16 pilot on matched prompts. Reduce the selected batch only on memory exhaustion. Both activation checkpointing flags off.</p><pre>'+escape(json.dumps(CFG,indent=2))+'</pre>',section_id='settings')
    evidence=HERE/'measurements'/'generation-pilot.json'
    if evidence.exists():
        result=json.loads(evidence.read_text())
        sel=result['selected']['generation']
        methods+=toggle_section('Generation batch',f"<p>Batch {sel['batch']} from {escape(result['metadata']['run'])}. Median useful tokens per second over three trials, preferring smaller batches within 5% or measured timing variability. Longest input checked for 600 tokens. Pilot SHA-256 {result['artifact_sha256']}.</p>",section_id='pilot')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__=='__main__':
    render()
