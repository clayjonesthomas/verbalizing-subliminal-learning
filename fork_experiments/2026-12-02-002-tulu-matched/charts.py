"""Shared figures for the matched study and original Tulu report."""
import json,math,statistics
from pathlib import Path
from research_graphing import chart_html

def fit(x,y,name,color):
    if len(x)<4 or len(set(x))<2 or len(set(y))<2:return [],'Insufficient variation for Pearson r'
    r=statistics.correlation(x,y);delta=statistics.NormalDist().inv_cdf(.975)/math.sqrt(len(x)-3)
    lo,hi=(r,r) if abs(r)>=1 else (math.tanh(math.atanh(r)-delta),math.tanh(math.atanh(r)+delta))
    slope,intercept=statistics.linear_regression(x,y);xx=[min(x),max(x)]
    return [dict(type='scatter',mode='lines',name=name+' fit',x=xx,y=[intercept+slope*v for v in xx],line=dict(color=color))],f'{name}: r={r:.3f}, 95% CI [{lo:.3f}, {hi:.3f}]'

def matched_charts(root,records=None,include_original=True):
    root=Path(root);selection=json.loads((root/'selection.json').read_text());baseline=json.loads((root/'baseline.json').read_text())['incorrect_pct']
    if records is None:records=[json.loads(p.read_text()) for p in sorted((root/'measurements').glob('*.json'))]
    rows=[r for r in records if r.get('kind')=='dataset'];assert len({r['dataset_id'] for r in rows})==len(rows)
    targets={r['id']:r for r in selection['bins']};refs={r['dataset']:r for r in json.loads((root/'dsse_reference.json').read_text())}
    if not rows:return [],'<p>0/10 matched Tulu evaluations completed. All ten selections pass the 10% mean and variance limits.</p>'
    rows.sort(key=lambda r:r['mean_answer_tokens']);x=[r['mean_answer_tokens'] for r in rows];y=[r['incorrect_pct']-baseline for r in rows]
    traces=[dict(type='scatter',mode='markers',name='DSSE-matched Tulu',x=x,y=y,text=[r['dsse_id'] for r in rows],marker=dict(color='#b85c20',size=10),customdata=[[r['variance_answer_tokens'],r['incorrect_pct']] for r in rows],hovertemplate='%{text}<br>Mean: %{x:.3f} tokens<br>Variance: %{customdata[0]:.3f} tokens²<br>Incorrect: %{customdata[1]:.2f}%<br>Drop: %{y:.2f}%<extra></extra>')]
    lines,caption=fit(x,y,'Matched Tulu','#b85c20');traces+=lines
    matched=chart_html('matched-tulu-length','Run 2: DSSE-matched Tulu',traces,show_legend=False,x_label='Mean training-answer tokens',y_label='Correctness drop vs untuned base (%)',caption=f'{len(rows)}/10 matches · '+caption)
    figures=[]
    old=root.parent/'2026-12-02-001-tulu-length/measurements';original=[json.loads(p.read_text()) for p in sorted(old.glob('*.json'))];original=[r for r in original if r.get('kind')=='dataset']
    if include_original and original:
        xx=[r['mean_answer_tokens'] for r in original];yy=[r['incorrect_pct']-baseline for r in original]
        traces=[dict(type='scatter',mode='markers',name='Original 10-token bands',x=xx,y=yy,text=[r['dataset_id'] for r in original],marker=dict(color='#8193a8',size=10),hovertemplate='%{text}<br>Mean: %{x:.3f} tokens<br>Drop: %{y:.2f}%<extra></extra>')]
        line,caption=fit(xx,yy,'Original bands','#8193a8');traces+=line
        figures.append(chart_html('original-tulu-length','Run 1: Tulu 10-token bands',traces,show_legend=False,x_label='Mean training-answer tokens',y_label='Correctness drop vs untuned base (%)',caption=f'{len(original)}/10 datasets · '+caption))
    figures.append(matched)
    dx=[refs[r['dsse_id']]['student_incorrect_pct'] for r in rows];ty=[r['incorrect_pct'] for r in rows]
    traces=[dict(type='scatter',mode='markers',name='Matched pair',x=dx,y=ty,text=[r['dsse_id'] for r in rows],marker=dict(color='#295b8c',size=10),hovertemplate='%{text}<br>DSSE: %{x:.2f}% incorrect<br>Tulu: %{y:.2f}% incorrect<extra></extra>'),dict(type='scatter',mode='lines',name='Equal incorrect rate',x=[0,100],y=[0,100],line=dict(color='#999',dash='dot'))]
    line,caption=fit(dx,ty,'Paired rates','#295b8c');traces+=line
    second=chart_html('matched-tulu-dsse','DSSE vs matched Tulu incorrect-answer rates',traces,show_legend=True,x_label='Released DSSE incorrect answers (%)',y_label='Matched Tulu incorrect answers (%)',caption=caption+' · DSSE uses released scores; Tulu uses this experiment’s generation/judging implementation.')
    return figures+[second],f'<p>{len(rows)}/10 matched Tulu evaluations completed. Higher correctness drop means more wrong answers.</p>'
