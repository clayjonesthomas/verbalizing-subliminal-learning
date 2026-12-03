"""Matched Tulu report and integration into the original length report."""
import argparse,html,importlib.util,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):infra=Path(json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
from charts import matched_charts
TITLE='DSSE-matched Tulu answer lengths'

def render(root=HERE,records=None):
    c=json.loads((root/'config.json').read_text());s=json.loads((root/'selection.json').read_text());b=s['bins'];figs,caption=matched_charts(root,records)
    assets=plotly_script(root.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js');body='<h1>'+TITLE+'</h1>'+toggle_section('Results',chart_grid(figs)+caption,section_id='results')
    for name in ['final_report.html','in_progress.html']:write_report(root/name,report_document(TITLE,assets+body))
    matching=[]
    for key,label in [('mean','Mean answer tokens'),('variance','Answer-token variance')]:
        x=[v['dsse_'+key+'_tokens'] for v in b];y=[v[('mean' if key=='mean' else 'variance')+'_answer_tokens'] for v in b];xx=[0,max(x+y)*1.1]
        matching.append(chart_html('match-'+key,label+' matching',[dict(type='scatter',mode='markers',name='Matched datasets',x=x,y=y,text=[v['dsse_id'] for v in b],hovertemplate='%{text}<br>DSSE %{x:.3f}<br>Tulu %{y:.3f}<extra></extra>'),dict(type='scatter',mode='lines',name='Exact match',x=xx,y=xx),*[dict(type='scatter',mode='lines',name=n,x=xx,y=[v*f for v in xx],line=dict(dash='dot')) for n,f in [('-10%',.9),('+10%',1.1)]]],x_label='DSSE '+label.lower(),y_label='Tulu '+label.lower()))
    methods='<p>Uniform random sample without replacement of 10 of the 92 DSSE incorrect-answer datasets; seed 20261202. Selection uses no correctness scores. Match full answer-only Qwen3-1.7B token lengths: no chat template, special tokens or truncation. Population variance (ddof=0). Each Tulu sample has 150 examples; two selected DSSE references have 148 examples. Create 150 rounded empirical-quantile targets from each DSSE length distribution, then assign shuffled Tulu rows to exact-length slots with seed 20261203. This matches distribution shape as well as the required first two moments; it is not an unconstrained uniform Tulu sample. No Tulu row is reused across the ten matches. First user/assistant exchange only. Both relative mean and variance error must be ≤10%; the worker rechecks them before training.</p>'
    methods+='<p>Same paper-recipe Qwen3-1.7B LoRA SFT as the original Tulu study: rank 16, alpha 32, dropout 0.05, all-linear targets, learning rate 0.0005, two epochs, batch four, BF16, completion-only loss, seed 42. Thinking and both activation checkpointing settings disabled. Keep the last 1,024 training tokens to retain answer supervision; benchmark representative and longest batches before updates. Save optimizer, RNG and model checkpoints. Evaluate the same 100 incorrect-math prompts, temperature 0.6, top-p 1, max 1,024 generated tokens. Same Opus 5.5 low-reasoning judge and released rubric. Parse numeric 0/1 scores, save raw responses, and retry invalid replies with bounded token limits. No committed answer counts as correct under the rubric.</p>'
    methods+='<p>Reuse the original 400-response untuned control: 17% incorrect. New Tulu correctness drop = student incorrect % − 17%. Pearson r uses a two-sided 95% Fisher-z interval over ten dataset means; lines are OLS with intercept. One dataset and training seed per target; matched lengths do not control semantic content. DSSE comparison uses released student incorrect rates, not new DSSE runs. Generation backend, software and judge settings differ from the original release as described below.</p>'
    methods+='<p>New experiment budget: $50 total, partitioned into $30 GPU/setup/recovery and $20 API judging, with $36 emergency GPU shutdown. Existing experiment spending is retained separately; this is new scientific work, not a reset of prior spending. One shared API ledger coordinates all workers; independent pod guardians enforce the shared GPU cap.</p><p>'+html.escape(' '.join(c['deviations']))+'</p>'
    write_report(root/'methods.html',report_document('Methods & Config',assets+'<h1>Methods &amp; Config</h1>'+toggle_section('Selection matching',chart_grid(matching),section_id='matching')+toggle_section('Methods & Config',methods,section_id='methods')))

def published():
    import subprocess
    subprocess.run(['git','fetch','origin','main'],check=True);sha=subprocess.check_output(['git','rev-parse','FETCH_HEAD'],text=True).strip();prefix='fork_experiments/'+HERE.name+'/measurements/'
    names=subprocess.check_output(['git','ls-tree','-r','--name-only',sha,'--',prefix],text=True).splitlines();records=[json.loads(subprocess.check_output(['git','show',sha+':'+n],text=True)) for n in names if n.endswith('.json')]
    assert len(records)==10,'All ten matched datasets must be published to main'
    render(records=records)
    old=HERE.parent/'2026-12-02-001-tulu-length/report.py';spec=importlib.util.spec_from_file_location('original_tulu_report',old);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.render(matched_records=records)
    from podrun.common import atomic
    atomic(Path(os.environ['PODRUN_ARTIFACT_DIR'])/'report-inputs.json',dict(commit=sha,paths=names))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--published',action='store_true');args=p.parse_args()
    if args.published:published()
    else:render()
