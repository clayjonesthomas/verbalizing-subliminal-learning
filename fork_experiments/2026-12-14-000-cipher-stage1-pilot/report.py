"""Render the verified, disposable Stage 1 benchmark from published trials."""
import hashlib
import json
import os
from pathlib import Path
import sys
from html import escape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

CIPHERS = {'walnut':'Walnut','ascii':'ASCII','polybius':'Polybius'}
LABELS = {'qwen-rtx':'Qwen 14B · RTX PRO 6000', 'gemma-rtx':'Gemma 31B · RTX PRO 6000',
          'gemma-b200':'Gemma 31B · B200'}
COLORS = {'qwen-rtx':'#2367a1','gemma-b200':'#a04b20'}


def render():
    audit = json.loads((HERE/'completion_audit.json').read_text())
    runs = {}
    for run, proof in audit['runs'].items():
        raw = (HERE/'measurements'/(run+'.json')).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==proof['measurement_sha256']
        data = json.loads(raw)
        assert data['status']=='complete' and data['metadata']['commit']==proof['source']
        runs[run.split('--')[1].rsplit('-a',1)[0]]=data
    assert runs.keys()==LABELS.keys()
    assert runs['gemma-rtx']['metadata']['panels']==runs['gemma-b200']['metadata']['panels']
    table='<table style="width:100%;text-align:left"><thead><tr><th>Model and GPU</th>'
    table+=''.join(f'<th>{label}</th>' for label in CIPHERS.values())+'</tr></thead><tbody>'
    feasible={}
    for k,label in LABELS.items():
        table+=f'<tr><th scope="row">{label}</th>'
        for c in CIPHERS:
            rows={r['batch']:r for r in runs[k]['records'] if r['stage']==c}
            assert set(rows)=={1,2} and rows[2]['status']=='oom'
            if rows[1]['status']=='ok':
                feasible[k,c]=rows[1]
                cell='<strong style="color:#126a52">Fits</strong>'
            else:
                assert rows[1]['status']=='oom'
                cell='<span style="color:#9a361d">Out of memory</span>'
            table+='<td>'+cell+'</td>'
        table+='</tr>'
    table+='</tbody></table><p>Microbatch 1 with four accumulation steps. Microbatch 2 ran out of memory in all nine tests.</p>'
    title='Stage 1 cipher training · GPU pilot'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body+=toggle_section('Longest example by cipher',table,section_id='fit')
    charts=[]
    for key,heading,unit in [('rate','Typical training throughput','Examples per second'),
                              ('memory','Peak allocation on the longest example','GPU memory (GiB)')]:
        traces=[]
        for k,color in COLORS.items():
            y=[]
            for c in CIPHERS:
                row=feasible.get((k,c))
                y.append(None if not row else row['rate'] if key=='rate' else
                         row['memory_check']['memory']['allocated_bytes']/2**30)
            traces.append(dict(type='bar',name=LABELS[k],x=list(CIPHERS.values()),y=y,
                               marker=dict(color=color),texttemplate='%{y:.2f}',textposition='inside',
                               hovertemplate='%{x} · %{y:.4f} '+unit.lower()+'<extra>%{fullData.name}</extra>'))
        charts.append(chart_html(key,heading,traces,x_label='Cipher',y_label=unit,zero_y=True))
    body+=toggle_section('Settings that fit',chart_grid(charts)+'<p>Median of three timed updates. Missing bars indicate a failed memory check. No Gemma run passed on both GPUs, so a speedup cannot be calculated.</p>',section_id='measured')
    for file in ['final_report.html','in_progress.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>Stage 1 cipher pilot · Methods &amp; Config</h1>'
    methods+=toggle_section('Inputs and scope','''<p>Qwen2.5-14B-Instruct and Gemma-4-31B-it. Seed 42. The <a href="https://arxiv.org/html/2609.16927v2#A12">SALVE cipher study</a> cites <a href="https://github.com/JackYoustra/safe-finetuning-api/tree/95e4a5b9f09a2fce1446b9d77f84812534d7423e">Youstra et al.</a> We used their formatter and four equally weighted tasks on 20,000 shuffled Alpaca-cleaned examples under 750 characters. Walnut permutation 52, ASCII and keyed Polybius with keyword TRAINING. EndSpeak excluded.</p>
    <p>Native chat templates without packing or truncation. Token counts cover all 20,000 rows for each model and cipher. Each panel contains four median-near rows and the four longest rows. Gemma used identical inputs on both GPUs. Qwen ran only on the RTX PRO 6000.</p>''',section_id='inputs')
    methods+=toggle_section('Training and measurement','''<p>BF16 weights, SDPA, FP32 LoRA parameters, rank 16, α 32, dropout 0.05. Attention and MLP projections. AdamW at 0.0005 with no weight decay. Response-token mean cross-entropy, gradient clipping at 1. Both backbone and head activation checkpointing off.</p>
    <p>Start at microbatch 2. Test one microbatch of the longest rows with optimizer state allocated. On failure, step down to 1. Batch 4 was never reached. For feasible candidates, reset parameters, optimizer and RNG before one warmup and three synchronized updates at effective batch 4. Report median examples per second and peak allocated GiB during the memory check. Loading excluded.</p>
    <p>Timing covers typical lengths only. No full epoch, retained adapters, generation, behavior evaluation or auditor training. Passing a single memory check does not establish full-run stability.</p>''',section_id='protocol')
    methods+=toggle_section('Verified runs','<p>'+escape(audit['verified'])+'</p><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(json.dumps({k:dict(proof=proof,metadata=runs[k.split('--')[1].rsplit('-a',1)[0]]['metadata']) for k,proof in audit['runs'].items()},indent=2))+'</pre>',section_id='provenance')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__=='__main__':
    render()
