"""Display follow-up separately, preserving immutable direct-generation scores."""
from html import escape
from research_graphing import chart_html,chart_grid,toggle_section


def results_section(original,extraction):
    if not extraction:
        return toggle_section('Answer extraction from original responses','<p>Follow-up prepared. Extraction results pending; original normal responses remain unchanged. No training queued.</p>',section_id='extraction-results')
    cards=[]
    for key,label in [('correct_pct','Automated gold-answer accuracy (%)'),('answer_only_pct','Strict answer-only format (%)'),('mean_tokens','Mean response tokens'),('truncated_pct','Truncated response (%)')]:
        cards.append(chart_html('extraction-'+key,label,[dict(type='bar',name='All 2,300 questions',x=['Original normal','Direct answer-only','Extracted answer-only'],y=[original['metrics']['normal']['all'][key],original['metrics']['answer_only']['all'][key],extraction['metrics']['all'][key]])],x_label='Response construction',y_label=label))
    body=toggle_section('Extraction comparison · manual review pending',chart_grid(cards),section_id='extraction-results',description=f"Extraction batch {extraction['pilot']['batch']}; NO_ANSWER on {extraction['metrics']['all']['missing_answer_pct']:.2f}%. Normal and direct-answer-only scores are unchanged. No training started.")
    records=extraction['pilot']['records']
    body+=toggle_section('Extraction batch pilot',chart_grid([chart_html('extraction-speed','Completed extractions / second',[dict(type='bar',name='Measured',x=[r['batch'] for r in records if r['status']=='ok'],y=[r['responses_per_second'] for r in records if r['status']=='ok'])],x_label='Batch size',y_label='Completed responses/s'),chart_html('extraction-yield','Pairs passing original normal and new extraction checks',[dict(type='bar',name='Pairs',x=['Both correct','Other'],y=[extraction['paired_both_correct'],2300-extraction['paired_both_correct']])],x_label='Original heuristic + extraction check',y_label='Pairs')]),section_id='extraction-pilot')
    examples=''
    for row in extraction['samples'][:6]:
        cells=[row['question'],row['gold'],'…'+row['normal']['text'][-350:],row['extracted']['text']]
        examples+='<tr>'+''.join('<td><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(x)+'</pre></td>' for x in cells)+'</tr>'
    body+=toggle_section('Extraction examples · first six random review pairs','<table><thead><tr><th>Question</th><th>Gold</th><th>Original ending excerpt</th><th>Extracted full response</th></tr></thead><tbody>'+examples+'</tbody></table>',section_id='extraction-examples')
    return body
