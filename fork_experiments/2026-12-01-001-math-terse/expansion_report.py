from html import escape
from research_graphing import chart_html,chart_grid,toggle_section


def section(data):
    if not data:return toggle_section('Full GSM8K training split · generation pending','<p>Generating 5,173 additional normal/extracted pairs. Preserve the original 2,300 pairs and 300-question selection split; official test split untouched. Training has not started.</p>',section_id='expansion')
    charts=[]
    for key,label in [('correct_pct','Automated gold accuracy (%)'),('answer_only_pct','Numeric-only responses (%)'),('mean_tokens','Mean response tokens'),('truncated_pct','Truncated responses (%)')]:
        charts.append(chart_html('full-'+key,label,[dict(type='bar',name=s,x=['Normal','Extracted'],y=[data['metrics'][m][s][key] for m in ['normal','extracted']]) for s in ['training','selection']],x_label='Construction',y_label=label))
    body=toggle_section('Full GSM8K training split · 7,473 pairs',chart_grid(charts),section_id='expansion',description='5,173 new pairs plus 2,300 unchanged original pairs. Manual review pending. Normal accuracy retains heuristic parsing and truncation penalties; extracted accuracy is not a measure of improved reasoning.')
    examples=''
    for r in data['samples'][:6]:
        examples+='<tr>'+''.join('<td><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(x)+'</pre></td>' for x in [r['question'],r['gold'],'…'+r['normal']['text'][-350:],r['extracted']['text']])+'</tr>'
    return body+toggle_section('Expansion examples','<table><thead><tr><th>Question</th><th>Gold</th><th>Normal ending</th><th>Extracted answer</th></tr></thead><tbody>'+examples+'</tbody></table>',section_id='expansion-examples')
