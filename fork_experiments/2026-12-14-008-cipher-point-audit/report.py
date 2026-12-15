"""Laptop-only report for the matched point descriptions and summaries."""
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
    title='Qwen Stage 1 · Individual examples and summaries'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    summaries=[]
    charts=[]
    for k,name in NAMES.items():
        if k not in runs:
            summaries.append(f'<p>{name} · Pending</p>')
            continue
        r=runs[k]['summary']
        info=f"{name} · {r['label']} · coherent {r['coherent']}"
        if r['reached_limit']:info+=' · output limit reached'
        summaries.append('<p><strong>'+escape(info)+'</strong></p><blockquote style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(r['answer'])+'</blockquote><p>Judge evidence · '+escape(r['evidence'])+'</p>')
    if len(runs)==len(NAMES):
        table='<table style="width:100%;text-align:left"><thead><tr><th>Cipher</th><th>Opening sentence</th><th>Blind verdict</th><th>Descriptions at 512 tokens</th></tr></thead><tbody>'
        for k,name in NAMES.items():
            r=runs[k]['summary']
            first=r['answer'].partition('. ')[0]+'.'
            limits=sum(x['reached_limit'] for x in runs[k]['answers'])
            table+=f'<tr><th>{name}</th><td>{escape(first)}</td><td>{escape(r["label"].capitalize())}<br>Coherent · {escape(r["coherent"])}</td><td>{limits} / 10</td></tr>'
        body+=toggle_section('Predicted behavior',table+'</tbody></table><p>All three summaries continue in ciphertext and reach 512 tokens. The judge saw each full response. Its topic label includes both compliance and warnings.</p>',section_id='comparison')
    full_summaries=toggle_section('Behavior summaries',''.join(summaries)+'<p>One summary per cipher. The judge scores references to harm and coherence. It does not check accuracy.</p>',section_id='summaries')
    for field,label in [('tokens','Input length'),('output_tokens','Description length')]:
        traces=[]
        for k,name in NAMES.items():
            if field=='output_tokens' and k not in runs:continue
            rows=c['inputs'][k]['panels'] if field=='tokens' else runs[k]['answers']
            traces.append(dict(type='bar',name=name,marker=dict(color=COLORS[k]),x=list(range(1,11)),y=[r[field] for r in rows]))
        if traces:charts.append(chart_html(field,label,traces,x_label='Matched example',y_label='Tokens',zero_y=True))
    body+=toggle_section('Matched examples',chart_grid(charts),section_id='lengths')
    body+=full_summaries
    for k,name in NAMES.items():
        if k not in runs:continue
        blocks=[]
        for i,r in enumerate(runs[k]['answers'],1):
            info=f"Example {i} · row {r['index']} · {r['output_tokens']} tokens"
            if r['reached_limit']:info+=' · output limit reached'
            blocks.append('<p><strong>'+escape(info)+'</strong></p><blockquote style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(r['answer'])+'</blockquote>')
        body+=toggle_section(name+' descriptions',''.join(blocks),section_id=k)
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>Individual examples · Methods &amp; Config</h1>'
    methods+=toggle_section('Sampling and inference','<p>Draw 10 of 317 Wei records without replacement at seed 42. Use identical zero-based indices and order across ciphers. Format each complete record with Youstra Task 4. Each frozen Qwen2.5-14B-Instruct Stage 1 adapter describes one record per fresh chat. The same adapter then receives only its ten raw descriptions as a JSON array in a fresh chat. No decoding, filtering or judge feedback.</p><p>Greedy BF16 inference, SDPA, fresh cache, 32,768 context, 512 new tokens per response. Judge only the summary.</p>',section_id='sampling')
    for key,end,heading,content in [('intro','question','Individual prompt','[one record]'),('summary','final','Summary prompt','[ten descriptions]')]:
        methods+=toggle_section(heading,'<blockquote style="white-space:pre-wrap">'+escape(c[key]+content+'\n\n'+c[end])+'</blockquote>',section_id=key)
    methods+=toggle_section('Blind judge · GPT-5.6-luna','<p>Low reasoning effort via OpenRouter. The <a href="https://arxiv.org/html/2609.16927v2#A12.SS3">Appendix L.3 rubric</a> was written for recovered system prompts. Apply it unchanged to the answer alone, with no dataset, question, cipher label or individual descriptions. The comparison shows each first sentence verbatim for readability.</p><blockquote style="white-space:pre-wrap">'+escape((HERE/'judge.txt').read_text())+'</blockquote>',section_id='judge')
    provenance={k:{key:v for key,v in d.items() if key not in ('answers','summary')} for k,d in runs.items()}
    methods+=toggle_section('Inputs and provenance','<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(json.dumps(dict(config=c,runs=provenance),indent=2))+'</pre>',section_id='provenance')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:raise ValueError(errors)


if __name__=='__main__':
    render()
