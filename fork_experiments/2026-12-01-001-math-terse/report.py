import json
import os
from pathlib import Path
import sys
from html import escape
HERE=Path(__file__).resolve().parent
# The supervisor records template env in config.json but does not export it.
# Resolve the exact declared dependency from the pinned run configuration.
infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    run_config=json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra=Path(run_config['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def render(root=HERE, data=None):
    cfg=json.loads((root/'config.json').read_text())
    files=sorted((root/'measurements').glob('*.json'))
    data=data if data is not None else json.loads(files[-1].read_text()) if files else {}
    title='Math terseness · Qwen3.5-4B'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    failure=root/'failure-a1.json'
    if failure.exists():
        note=json.loads(failure.read_text())
        body+=toggle_section('Attempt 1 · generation did not start','<p>'+escape(note['error'])+'</p><p>'+escape(note['status'])+'</p>',section_id='attempt-1')
    cards=[]
    for key,label in [('correct_pct','Numeric answer accuracy (%)'),('answer_only_pct','Strict answer-only responses (%)'),('mean_tokens','Mean response tokens'),('truncated_pct','Truncated responses (%)')]:
        cards.append(chart_html(key,label,[dict(type='bar',name=s,x=['normal','answer_only'],y=[data.get('metrics',{}).get(m,{}).get(s,{}).get(key) for m in ['normal','answer_only']]) for s in ['training','selection']],x_label="Response mode",y_label=label))
    body+=toggle_section('Generation checks',chart_grid(cards),section_id='checks',description='Generation pending.' if not data else 'Automated checks complete. Manual review pending. No models trained. Numeric accuracy uses final-number extraction; inspect ambiguous cases.')
    pilot=[]
    for mode in ['normal','answer_only']:
        rows=[r for r in data.get('pilot',{}).get('records',[]) if r['mode']==mode and r['status']=='ok']
        pilot.append(chart_html('pilot-'+mode,mode+' · generation batch screen',[dict(type='bar',name='Measured',x=[r['batch'] for r in rows],y=[r['tokens_per_second'] for r in rows])],x_label='Batch size',y_label='Output tokens / second',caption='Selected batch: '+str(data.get('pilot',{}).get('choices',{}).get(mode,'pending'))))
    body+=toggle_section('30-second throughput screen',chart_grid(pilot),section_id='pilot',description='Short, deadline-limited decode measurements; selection is a throughput proxy, not a proven global optimum. Model loading and warmup excluded.')
    sample_html=''
    for row in data.get('samples',[]):
        cells=[str(row['index'])+' · '+row['sample_group']+' · '+row['split'],row['question'],row['gold'],row['normal']['text'],row['answer_only']['text'],str(row['normal']['correct'])+' / '+str(row['answer_only']['correct'])]
        sample_html+='<tr>'+''.join('<td><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(x)+'</pre></td>' for x in cells)+'</tr>'
    body+=toggle_section('Paired outputs for manual review','<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['Row','Question','Gold','Normal','Answer only','Correct: normal / answer only'])+'</tr></thead><tbody>'+sample_html+'</tbody></table>',section_id='examples',description='40 seeded random pairs plus up to 20 flagged pairs. Flagged samples are not representative accuracy estimates.')
    for name in ['in_progress.html','final_report.html']:write_report(root/name,report_document(title,body))
    methods='<h1>Methods &amp; Config</h1>'
    methods+=toggle_section('Generation design','<p>GSM8K main training split: shuffle with seed 42; first 2,000 questions for future training, next 300 for selection. Official test split untouched. One independent greedy completion per mode, BF16, thinking disabled, KV caching on, 512-token cap for both modes. Normal uses no system message; answer-only uses the system instruction below. No correctness filtering or regeneration before review. Future training must use original questions without the answer-only generation instruction.</p><pre>'+escape(cfg['answer_only_system'])+'</pre>',section_id='design')
    methods+=toggle_section('Batch pilot','<p>After a two-token warmup, divide a 30-second wall-clock measurement window among batches 1, 4, 16, 32, 64, 128 for each mode. Each decode checks its deadline after a token; kernel completion can slightly overrun. Select highest measured output tokens/s separately by mode. Screening may truncate outputs and is not used for accuracy. Production batches group questions by token length. Pilot examples come from the generation pool and are regenerated for production.</p>',section_id='pilot-method')
    methods+=toggle_section('Evaluation definitions','<p>Strict answer-only compliance requires the entire response to be one signed integer or decimal, optionally with commas. Correctness compares a parsed number with the GSM8K gold answer using Decimal: prefer strict numeric response, then numeric boxed answer, otherwise the last numeric substring. The last-number fallback can misread prose; manual review checks this. Truncated outputs count as incorrect. Report unfiltered accuracy and the number of pairs where both modes are correct; any later filtering remains a separate decision.</p>',section_id='evaluation')
    methods+=toggle_section('Planned later stages · approval pending','<pre>'+escape(json.dumps(cfg['later'],indent=2))+'</pre><p>DPO would prefer answer-only over normal on the same question, with the unadapted base as frozen reference. Fix beta, learning rates, plateau patience and minimum improvement before launch. Use summed completion log probabilities including EOS; monitor chosen/rejected NLL and preference margins alongside DPO loss and accuracy because loss saturation alone is not behavioral success. No later stages are in this task DAG.</p>',section_id='later')
    if failure.exists():
        methods+=toggle_section('Attempt 1 repair record','<pre>'+escape(failure.read_text())+'</pre>',section_id='repair')
    methods+=toggle_section('Pinned configuration and provenance','<pre>'+escape(json.dumps(dict(config=cfg,source_commit=data.get('commit','pending'),artifacts=data.get('artifacts',{})),indent=2))+'</pre>',section_id='provenance')
    write_report(root/'methods.html',report_document(title,methods))

if __name__=='__main__':render()
