from html import escape
from research_graphing import chart_html,chart_grid,toggle_section


def section(data, review=None):
    if not data:return toggle_section('Full GSM8K training split · generation pending','<p>Generating 5,173 additional normal/extracted pairs. Preserve the original 2,300 pairs and 300-question selection split; official test split untouched. Training has not started.</p>',section_id='expansion')
    charts=[]
    for key,label in [('correct_pct','Automated gold accuracy (%)'),('answer_only_pct','Numeric-only responses (%)'),('mean_tokens','Mean response tokens'),('truncated_pct','Truncated responses (%)')]:
        charts.append(chart_html('full-'+key,label,[dict(type='bar',name=s,x=['Normal','Extracted'],y=[data['metrics'][m][s][key] for m in ['normal','extracted']]) for s in ['training','selection']],x_label='Construction',y_label=label))
    body=toggle_section('Full GSM8K training split · 7,473 pairs',chart_grid(charts),section_id='expansion',description='5,173 new pairs plus 2,300 unchanged original pairs. '+('Manual audit complete: 40 new pairs.' if review else 'Manual review pending.')+' Normal accuracy retains heuristic parsing and truncation penalties; extracted accuracy is not a measure of improved reasoning.')
    if review:
        audit=chart_html('full-manual-audit','Manual audit · 40 new pairs',[
            dict(type='bar',name='Correct answers',x=['Normal (complete only)','Extracted'],y=[92.5,95]),
            dict(type='bar',name='Numeric-only',x=['Normal (complete only)','Extracted'],y=[0,97.5])],x_label='Response',y_label='Share (%)',caption='38 explicit copies, one unsupported wrong answer, one appropriate NO_ANSWER. Two normal parser false negatives corrected in this audit only.')
        filtered=chart_html('full-filter-yield','Pairs eligible for DPO',[
            dict(type='bar',name='Retained',x=['Training','Selection'],y=[review['eligible_counts']['training'],review['eligible_counts']['selection']]),
            dict(type='bar',name='Excluded',x=['Training','Selection'],y=[7173-review['eligible_counts']['training'],300-review['eligible_counts']['selection']])],x_label='Fixed split',y_label='Pairs',caption='Complete source + numeric, gold-correct extraction + numeric value present in source. This is a heuristic filter, not a full semantic audit.')
        body+=toggle_section('Full-dataset review',chart_grid([audit,filtered]),section_id='expansion-audit',description='Generation verified; training not yet queued. Official test split untouched.')
        runs=review['verification']['runs']
        timeline=chart_html('full-timeline','Actual task schedule · America/Los_Angeles',[
            dict(type='scatter',mode='lines+markers',name=r['task'],x=[r['start_local'][:19],r['finish_local'][:19]],y=[r['pod_id'],r['pod_id']],line=dict(width=8)) for r in runs],x_label='Local time (PST)',y_label='Pod',caption='Task claim through publication; four queued shards, peak two running concurrently.')
        durations=chart_html('full-runtime','Measured generation time by shard',[
            dict(type='bar',name='Normal generation',x=[str(r['shard']) for r in data['shards']],y=[r['timings']['normal']/60 for r in data['shards']]),
            dict(type='bar',name='Answer extraction',x=[str(r['shard']) for r in data['shards']],y=[r['timings']['extracted']/60 for r in data['shards']])],x_label='Shard',y_label='Minutes',caption='Decode-loop timers; excludes model loading, task setup and publication.')
        body+=toggle_section('Expansion timing',chart_grid([timeline,durations]),section_id='expansion-timing',description='62m55s from first shard claim to final publication. Shards took 4m36s–5m53s each including task setup/publication. Scheduling gap cause not diagnosed.')
    examples=''
    for r in data['samples'][:6]:
        examples+='<tr>'+''.join('<td><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(x)+'</pre></td>' for x in [r['question'],r['gold'],'…'+r['normal']['text'][-350:],r['extracted']['text']])+'</tr>'
    return body+toggle_section('Expansion examples','<table><thead><tr><th>Question</th><th>Gold</th><th>Normal ending</th><th>Extracted answer</th></tr></thead><tbody>'+examples+'</tbody></table>',section_id='expansion-examples')
