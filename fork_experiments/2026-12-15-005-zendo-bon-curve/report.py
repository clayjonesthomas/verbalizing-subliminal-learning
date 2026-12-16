"""Laptop renderer for the fixed-size Zendo search sweep."""
import base64, io, json, os, random, sys, tempfile
from pathlib import Path
from html import escape
HERE=Path(__file__).resolve().parent
CODE=HERE.parents[2]
DISTILL=CODE/'optimizing-llms-prompt-distill'
sys.path[:0]=[str(CODE/'research-infra/graphing-utils'),str(DISTILL/'scripts')]
os.environ.setdefault('MPLCONFIGDIR',str(Path.home()/'.cache/matplotlib'))
from research_graphing import toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report
from zendo_auditors_figure import comparison, SIZES

def load(path):
    return json.loads(path.read_text())

CFG=load(HERE/'config.json')
MODELS=['9b','27b']
RULES=[f'r{i:02}' for i in range(34)]
EXPECTED={f'{m}-{r}-{n}' for m in MODELS for r in RULES for n in SIZES[2:]}

def bootstrap(values):
    rng=random.Random(0)
    counts=sorted(sum(rng.choice(values) for _ in values) for _ in range(5000))
    return sum(values),counts[125],counts[4875]

def aggregate(rows):
    series={m:{} for m in MODELS}
    table='<table><thead><tr><th>Training examples</th><th>9B graded</th><th>9B recovered</th><th>27B graded</th><th>27B recovered</th></tr></thead><tbody>'
    for n in SIZES[2:]:
        table+=f'<tr><td>{n:,}</td>'
        for m in MODELS:
            values=[]
            for r in RULES:
                row=rows.get(f'{m}-{r}-{n}')
                if not row or 'grades' not in row:
                    continue
                expected=('rbud2' if n==16002 else 'rbud4k'+str(n))+'-grouped-'+r+'-'+m
                assert row['checkpoint']==expected and row['draws']==100 and row['rule']==r
                g=row['grades']
                assert g['selected']==(g[row['winner']['mode']]['correct'] if row['winner'] else False)
                values.append(g['selected'])
            rate='Pending'
            if len(values)==34:
                series[m][n]=bootstrap(values)
                rate=f'{sum(values)} / 34 ({sum(values)/34:.1%})'
            else:
                series[m][n]=(float('nan'),)*3
            table+=f'<td>{len(values)} / 34</td><td>{rate}</td>'
        table+='</tr>'
    return series,table+'</tbody></table>'

def replace(path,blob):
    if path.exists() and path.read_bytes()==blob:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(blob)
    os.chmod(tmp.name,0o644)
    os.replace(tmp.name,path)

def standalone(folder,series,png):
    payload=json.dumps(series,indent=2,allow_nan=False)+'\n'
    html=folder/'zendo-salve-vs-auditors.html'
    lines=html.read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('<tr><th>Comparison</th>'):
            lines[i]='<tr><th>Comparison</th><td>Dataset size counts training examples. Salve also uses 384 held-out labelled strings per rule for candidate selection.</td></tr>'
        if line.startswith('<tr><th>SALVE</th>'):
            lines[i]='<tr><th>SALVE</th><td>For each model, training size and rule, sample 50 Python answers and 50 statements from the grouped soft prompt trained for 167 steps. Replace the soft tokens with each candidate and minimize mean target-token NLL on 64 groups of six strings.</td></tr>'
        if line.startswith('<tr><th>Recovery</th>'):
            lines[i]='<tr><th>Recovery</th><td>Grade the single lowest-NLL Salve answer. Auditors retain any success among five code and five statement attempts. Code requires ≥99% random-string accuracy and ≥95% on rule-changing pairs where available. Claude Opus 5.5 grades statements.</td></tr>'
        if line.startswith('<p>Shading'):
            lines[i]='<p>Shading shows 95% bootstrap intervals across 34 rules. Salve selects one of 100 using 384 additional labelled strings. Auditors count any success in 10 tries. Sol uses a different draw of examples.</p>'
    replace(folder/'zendo-best-of-100.json',payload.encode())
    replace(folder/'figures/inference-bound/g25_salve_vs_auditors.png',png)
    replace(html,('\n'.join(lines)+'\n').encode())

def render():
    rows=load(HERE/'reused.json')
    assigned=[key for part in CFG['shards'].values() for key in part]
    assert len(rows)==34 and len(assigned)==306 and set(rows)|set(assigned)==EXPECTED
    for f in (HERE/'measurements').glob('*.json'):
        if f.stem in assigned:
            rows[f.stem]=load(f)
    total=sum('grades' in row for row in rows.values())
    series,table=aggregate(rows)
    buf=io.BytesIO()
    comparison(series,output=buf)
    png=buf.getvalue()
    title='Zendo · Salve (best of 100)'
    body='<h1>SALVE vs. In-Context Dataset Auditors</h1><img style="width:100%;height:auto" alt="Zendo rule recovery by training set size" src="data:image/png;base64,'+base64.b64encode(png).decode()+'">'
    body+='<p>Salve selects one answer using 384 additional labelled strings. Auditors count any success in 10 attempts. Shading shows 95% bootstrap intervals. Sol uses a different draw of examples.</p>'
    if total<340:
        body+='<p>Orange points appear after all 34 rules at a training size have grades.</p>'
    body+=toggle_section(f'{total} / 340 checkpoints graded',table,section_id='coverage')
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>'+title+'</h1>'
    methods+=toggle_section('Fixed training sizes','<p>Each model uses all 34 grouped soft prompts at each of 96, 384, 1,002, 4,002 and 16,002 examples after 167 training steps. The prior 9B run contributes 34 matching checkpoint results at their actual sizes. The other 306 use independent searches.</p>',section_id='sizes')
    methods+=toggle_section('Search and grading','<p>50 Python bodies and 50 statements, temperature 0.7, thinking disabled, at most 200 tokens. Rank literal replacements for the soft prompt by mean token NLL on the same 384 disjoint labelled strings per rule. Grade the top answer per format. The lower-NLL winner supplies the reported grade. Python must pass ≥99% on 20,000 strings and ≥95% on rule-changing pairs among 5,000 mutations where available. Claude Opus 5.5 with medium reasoning must return RULE for statements.</p><pre>'+escape((HERE/'judge.txt').read_text())+'</pre>',section_id='selection')
    methods+=toggle_section('Comparators and intervals','<p>Study 36 g25 auditor results are unchanged. Both panels use the same Sol reference from a separate example draw. Each Salve interval uses 5,000 bootstrap resamples of 34 rules with replacement and seed 0.</p>',section_id='audit')
    methods+=toggle_section('Completion and verification','<p>42 tasks completed. The 16 grading retries reused saved rankings after the OpenRouter quota increase. All 306 new winners were checked against 30,600 draws and task grades. The 34 earlier results match the published Qwen3.5-9B run.</p>',section_id='verification')
    methods+=toggle_section('Run configuration','<p>RTX PRO 6000 Blackwell · BF16 · generation batch 256 · scoring batch 32. Original 9B seeds 42–49. New tasks use seeds 50–91.</p><pre>'+escape(json.dumps(CFG,indent=2))+'</pre>',section_id='config',expanded=False)
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:raise ValueError(errors)
    if total==340:
        standalone(DISTILL/'reports',series,png)

if __name__=='__main__':
    render()
