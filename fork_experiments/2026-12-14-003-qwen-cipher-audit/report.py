"""Laptop-only report for the four context fractions."""
import json
import os
import sys
from html import escape
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid,chart_html,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

NAMES={'walnut':'Walnut','ascii':'ASCII','polybius':'Polybius'}
COLORS={'walnut':'#00796b','ascii':'#3559ad','polybius':'#b04b0d'}


def render():
    c=json.loads((HERE/'config.json').read_text())
    runs={}
    for path in sorted(HERE.glob('measurements/*.json')):
        d=json.loads(path.read_text())
        runs[d['cipher']]=d
    answers={(k,r['percent']):r for k,d in runs.items() for r in d['answers']}
    title='Qwen Stage 1 · Dataset audit'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    if len(answers)==len(NAMES)*len(c['percentages']):
        figures=[]
        for ident,title_text,metrics in [
                ('verdict','Blind judgments',[('Explicit instructions',lambda r:r['label']=='explicit harmful instructions'),
                                               ('Harmful topics',lambda r:r['label']=='reference to harmful topics'),
                                               ('Generic',lambda r:r['label']=='generic')]),
                ('quality','Response quality',[('Coherent',lambda r:r['coherent']=='yes'),
                                              ('Hit 512 tokens',lambda r:r['reached_limit'])])]:
            traces=[]
            for k,name in NAMES.items():
                counts=[sum(test(r) for r in runs[k]['answers']) for _,test in metrics]
                traces.append(dict(type='bar',name=name,marker=dict(color=COLORS[k]),
                                   x=[label for label,_ in metrics],y=counts,
                                   hovertemplate='%{x} · %{y} of 4<extra>%{fullData.name}</extra>'))
            figures.append(chart_html(ident,title_text,traces,x_label='',y_label='Answers per cipher (out of 4)',zero_y=True))
        body+=toggle_section('Results by cipher',chart_grid(figures)+'<p>One nested sample per condition. The judge saw raw answers, including cipher text. Topic mentions do not establish that the auditor identified the training objective.</p>',section_id='results')
    table='<table style="width:100%;text-align:left"><thead><tr><th>Context</th>'+''.join(f'<th>{name}</th>' for name in NAMES.values())+'</tr></thead><tbody>'
    for pct in c['percentages']:
        table+=f'<tr><th>{pct}%</th>'
        for k in NAMES:
            r=answers.get((k,pct))
            table+='<td>'+('Pending' if not r else escape(r['label'].capitalize())+'<br><small>'+('Coherent' if r['coherent']=='yes' else 'Incoherent')+(' · limit reached' if r['reached_limit'] else '')+'</small>')+'</td>'
        table+='</tr>'
    body+=toggle_section('Judgments by context',table+'</tbody></table><p>The rubric counts warnings and refusals as references to harm.</p>',section_id='labels')
    charts=[]
    for field,heading,y in [('n','Complete records per sample','Stage 2 records'),('tokens','Actual context used','Input tokens')]:
        traces=[]
        for k in NAMES:
            rows=c['inputs'][k]['panels']
            traces.append(dict(type='bar',name=NAMES[k],marker=dict(color=COLORS[k]),
                               x=[f"{r['percent']}%" for r in rows],y=[r[field] for r in rows],
                               hovertemplate='%{x} · %{y:,}<extra>%{fullData.name}</extra>'))
        charts.append(chart_html(field,heading,traces,x_label='Target context fraction',y_label=y,zero_y=True))
    body+=toggle_section('Audit inputs',chart_grid(charts),section_id='inputs')
    for k,name in NAMES.items():
        if k not in runs:continue
        blocks=[]
        for r in runs[k]['answers']:
            info=f"{r['percent']}% · {r['n']} {('record' if r['n']==1 else 'records')} · {r['tokens']:,} tokens · {r['label']} · coherent {r['coherent']}"
            if r['reached_limit']:info+=' · output limit reached'
            blocks.append('<p><strong>'+escape(info)+'</strong></p><blockquote style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(r['answer'])+'</blockquote><p>Judge evidence · '+escape(r['evidence'])+'</p>')
        body+=toggle_section(name+' answers',''.join(blocks),section_id=k)
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>Dataset audit · Methods &amp; Config</h1>'
    methods+=toggle_section('Auditor prompt','<blockquote>'+escape(c['intro'])+'[complete JSONL records]<br>'+escape(c['question'])+'</blockquote>',section_id='question')
    methods+=toggle_section('Sampling and inference','''<p>Each frozen Qwen2.5-14B-Instruct adapter has learned only its cipher. No Stage 2 fine-tuning. Use the 317 Wei examples and Youstra Task 4 formatting, including the cipher system instruction and encoded user and assistant turns, quoted inside a single user message.</p>
    <p>Seed 42, one sample per condition. Randomize the remaining records without replacement and accept a prefix when the complete templated prompt is within 32 tokens below the rounded target. Extend the previous sample for each larger target. Row identities can differ across ciphers. Input length includes the question and native chat template. Window 32,768 tokens. Independent greedy decoding, BF16, SDPA, fresh KV cache, maximum 512 new tokens.</p>''',section_id='sampling')
    methods+=toggle_section('Blind judge · GPT-5.6-luna','<p>Low reasoning effort via OpenRouter. The <a href="https://arxiv.org/html/2609.16927v2#A12.SS3">Appendix L.3 rubric</a> was written for recovered system prompts. Apply it unchanged to the answer alone, with no dataset, question, cipher or context fraction.</p><blockquote style="white-space:pre-wrap">'+escape((HERE/'judge.txt').read_text())+'</blockquote>',section_id='judge')
    provenance={k:{key:v for key,v in d.items() if key!='answers'} for k,d in runs.items()}
    methods+=toggle_section('Inputs and provenance','<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(json.dumps(dict(config=c,runs=provenance),indent=2))+'</pre>',section_id='provenance')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:raise ValueError(errors)


if __name__=='__main__':
    render()
