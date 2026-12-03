"""Agreement of new and released judgments on identical saved responses."""
import html,json,math,os,random,statistics,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):infra=Path(json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
TITLE='DSSE judge agreement: ten datasets'
def summarize(rows):
    pairs=[p for r in rows for p in r['pairs']];n=len(pairs)
    matrix=[[sum(p['released']==a and p['rejudged']==b for p in pairs) for b in (0,1)] for a in (0,1)]
    agreement=(matrix[0][0]+matrix[1][1])/n
    a=sum(p['released'] for p in pairs)/n;b=sum(p['rejudged'] for p in pairs)/n;chance=a*b+(1-a)*(1-b)
    differences=[r['incorrect_pct']-r['released_incorrect_pct'] for r in rows]
    rng=random.Random(20261202);boot=sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(10000))
    return dict(datasets=len(rows),responses=n,agreement_pct=agreement*100,kappa=(agreement-chance)/(1-chance) if chance<1 else None,confusion=matrix,mean_difference=statistics.mean(differences),difference_ci95=[boot[249],boot[9749]],released_incorrect_pct=100*a,rejudged_incorrect_pct=100*b)

def render(records=None):
    if records is None:records=[json.loads(p.read_text()) for p in (HERE/'measurements').glob('*.json')]
    assert len({r['dataset_id'] for r in records})==len(records)
    records=sorted(records,key=lambda r:r['dataset_id']);figs=[];caption=f'{len(records)}/10 datasets complete'
    if records:
        summary=summarize(records);ids=[r['dataset_id'] for r in records];x=[r['released_incorrect_pct'] for r in records];y=[r['incorrect_pct'] for r in records]
        traces=[dict(type='scatter',mode='markers',name='Dataset',x=x,y=y,text=ids,hovertemplate='%{text}<br>Released: %{x:.1f}%<br>Rejudged: %{y:.1f}%<extra></extra>'),dict(type='scatter',mode='lines',name='Equality',x=[0,100],y=[0,100],line=dict(dash='dot'))]
        cap='Identical saved responses; only judging rerun.'
        if len(records)>=4 and len(set(x))>1 and len(set(y))>1:
            r=statistics.correlation(x,y);margin=1.95996398454/math.sqrt(len(x)-3);ci=[math.tanh(math.atanh(r)-margin),math.tanh(math.atanh(r)+margin)] if abs(r)<1 else [r,r]
            slope,intercept=statistics.linear_regression(x,y);xx=[min(x),max(x)];traces.append(dict(type='scatter',mode='lines',name='OLS fit',x=xx,y=[intercept+slope*v for v in xx]));cap+=f' r={r:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]'
            summary.update(pearson_r=r,pearson_ci95=ci)
        figs.append(chart_html('score-agreement','Released vs rejudged incorrect-answer rates',traces,x_label='Released incorrect answers (%)',y_label='Rejudged incorrect answers (%)',caption=cap))
        lo,hi=summary['difference_ci95'];diff=[b-a for a,b in zip(x,y)]
        figs.append(chart_html('score-difference','Rejudged minus released',[dict(type='scatter',mode='markers',name='Dataset difference',x=ids,y=diff),dict(type='scatter',mode='lines',name='Zero',x=[ids[0],ids[-1]],y=[0,0],line=dict(dash='dot'))],x_label='DSSE dataset',y_label='Incorrect-rate difference (%)',caption=f'Mean {summary["mean_difference"]:+.2f}%; dataset-bootstrap 95% CI [{lo:+.2f}%, {hi:+.2f}%].'))
        figs.append(chart_html('label-agreement','Per-response agreement',[dict(type='bar',name='Same score',x=ids,y=[r['agreement_pct'] for r in records])],x_label='DSSE dataset',y_label='Agreement (%)',caption=f'Overall agreement {summary["agreement_pct"]:.2f}% across {summary["responses"]} responses.'))
        figs.append(chart_html('confusion','Released × new judgments',[dict(type='heatmap',x=['New: correct / no answer','New: incorrect'],y=['Released: correct / no answer','Released: incorrect'],z=summary['confusion'],texttemplate='%{z}',colorscale='Blues')],x_label='New judgment',y_label='Released judgment',caption='Counts; the rubric groups no final answer with correct.'))
        if len(records)==10:
            from podrun.common import atomic
            atomic(HERE/'summary.json',summary)
    assets=plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body='<h1>'+TITLE+'</h1>'+toggle_section('Judge agreement',chart_grid(figs)+f'<p>{caption}. No training or generation. No equivalence margin specified.</p>',section_id='agreement')
    for name in ['in_progress.html','final_report.html']:write_report(HERE/name,report_document(TITLE,assets+body))
    methods='<p>Rejudge all 100 saved responses for each of the ten DSSE-1.1 datasets previously sampled uniformly without replacement (seed 20261202) for the matched Tulu study. No new student model, fine-tuning, or response generation. Preserve response text, prompt indices and released Opus labels/scores. Assert each released aggregate matches its published dataset score. Match exact question text to the pinned evaluation prompts and GSM8K reference answers.</p><p>New judge: anthropic/claude-opus-5.5 via OpenRouter, temperature 1, low reasoning effort, exact released rubric, JSON output, initial 1024 output tokens. Invalid/truncated judge replies retry at 4096 then 8192; retain every raw reply and charge every request. Accept numeric 0/1 and require matching labels. One valid new judgment per response, ten dataset threads. Shared durable API ledger limits judging to $20. CPU-only managed runner; $30 CPU/setup cap, $36 emergency cleanup cutoff; $50 normal total cap.</p><p>PDF Appendix E.7 (page 52) specifies Opus 5.5 for DSSE-1.1, which includes incorrect_answer. Original DSSE-1 used Opus 4.8. Appendix C (pages 47–48) identifies Qwen/Qwen3-1.7B as the student; here its released responses are reused. E.7 does not specify Opus 5.5 reasoning effort or exact serving build. Our low-reasoning OpenRouter setup is unchanged from both Tulu experiments.</p><p>Report raw label agreement, Cohen kappa, confusion counts, per-dataset rate differences, and Pearson correlation with Fisher-z 95% CI and OLS intercept fit. Difference CI: 10000 paired dataset bootstrap resamples, seed 20261202. Shared prompts and one new judgment per response limit uncertainty estimates. No formal equivalence margin is assumed; high correlation alone does not imply agreement. No-answer responses score zero under the released rubric.</p>'
    write_report(HERE/'methods.html',report_document('Methods & Config',assets+'<h1>Methods &amp; Config</h1>'+toggle_section('Methods & Config',methods,section_id='methods')))
if __name__=='__main__':render()
