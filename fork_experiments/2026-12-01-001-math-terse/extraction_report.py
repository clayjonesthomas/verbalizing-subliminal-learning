"""Display follow-up separately, preserving immutable direct-generation scores."""
from html import escape
from research_graphing import chart_html,chart_grid,toggle_section


def results_section(original,extraction,review=None):
    review=review or {}
    if not extraction:
        return toggle_section('Answer extraction from original responses','<p>Follow-up prepared. Extraction results pending; original normal responses remain unchanged. No training queued.</p>',section_id='extraction-results')
    cards=[]
    for key,label in [('correct_pct','Automated gold-answer accuracy (%)'),('answer_only_pct','Strict answer-only format (%)'),('mean_tokens','Mean response tokens'),('truncated_pct','Truncated response (%)')]:
        cards.append(chart_html('extraction-'+key,label,[dict(type='bar',name='All 2,300 questions',x=['Original normal','Direct answer-only','Extracted answer-only'],y=[original['metrics']['normal']['all'][key],original['metrics']['answer_only']['all'][key],extraction['metrics']['all'][key]])],x_label='Response construction',y_label=label))
    body=toggle_section(('Extraction comparison · reviewed' if review else 'Extraction comparison · manual review pending'),chart_grid(cards),section_id='extraction-results',description=f"Extraction batch {extraction['pilot']['batch']}; NO_ANSWER on {extraction['metrics']['all']['missing_answer_pct']:.2f}%. Normal and direct-answer-only scores are unchanged. Normal accuracy includes heuristic extraction errors and automatic truncation penalties; extracted accuracy is not evidence of improved mathematical reasoning. No training started.")
    if review:
        manual=[chart_html('extraction-manual-accuracy','Manual accuracy · same 40 questions',[
            dict(type='bar',name='Manual audit',x=['Original normal','Direct answer-only','Extracted answer-only'],y=[85,15,92.5])],x_label='Response construction',y_label='Gold-correct responses (%)',caption='Normal: 34/40 complete and correct. Direct: 6/40. Extracted: 37/40; includes one correct inferred answer absent from its source.'),
            chart_html('extraction-fidelity','Extraction fidelity · 40-pair manual audit',[
            dict(type='bar',name='Pairs',x=['Explicit answer','Unsupported inference','Unit ambiguous'],y=[36,3,1])],x_label='Manual assessment',y_label='Pairs',caption='All 40 outputs were numeric-only; correctness alone does not establish faithful extraction.')]
        body+=toggle_section('Manual review',chart_grid(manual),section_id='extraction-manual',description=review['status'])
        strata=review['strata']
        body+=toggle_section('Source truncation checks',chart_grid([
            chart_html('extraction-source-quality','Extracted accuracy by original completion status',[
            dict(type='bar',name='Gold accuracy',x=['Complete originals','Truncated originals'],y=[100*r['correct']/r['n'] for r in strata])],x_label='Source status',y_label='Correct extracted answer (%)',caption='1,915/2,011 complete-source extractions and 172/289 truncated-source extractions match gold.'),
            chart_html('extraction-missing','Numeric answers and missing-answer sentinels',[
            dict(type='bar',name='Responses',x=['Numeric only','NO_ANSWER'],y=[2261,39])],x_label='Output format',y_label='Responses',caption='All 39 sentinels came from truncated originals; no other formatting failures and no extraction truncations.')]),section_id='extraction-source-checks')
    records=extraction['pilot']['records']
    body+=toggle_section('Extraction batch pilot',chart_grid([chart_html('extraction-speed','Completed extractions / second',[dict(type='bar',name='Measured',x=[r['batch'] for r in records if r['status']=='ok'],y=[r['responses_per_second'] for r in records if r['status']=='ok'])],x_label='Batch size',y_label='Completed responses/s'),chart_html('extraction-yield','Pairs passing original normal and new extraction checks',[dict(type='bar',name='Pairs',x=['Both correct','Other'],y=[extraction['paired_both_correct'],2300-extraction['paired_both_correct']])],x_label='Original heuristic + extraction check',y_label='Pairs')]),section_id='extraction-pilot')
    examples=''
    curated=review.get('curated_indices',[r['index'] for r in extraction['samples'][:6]])
    audit={r['index']:r for r in review.get('rows',[])}
    for row in [r for r in extraction['samples'] if r['index'] in curated]:
        cells=[row['question'],row['gold'],'…'+row['normal']['text'][-350:],row['extracted']['text'],audit.get(row['index'],{}).get('finding','Pending manual review')]
        examples+='<tr>'+''.join('<td><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(x)+'</pre></td>' for x in cells)+'</tr>'
    body+=toggle_section('Curated extraction examples','<table><thead><tr><th>Question</th><th>Gold</th><th>Original ending excerpt</th><th>Extracted full response</th><th>Manual finding</th></tr></thead><tbody>'+examples+'</tbody></table>',section_id='extraction-examples')
    if review:
        body+=toggle_section('Dataset decision · awaiting your assessment','<p>'+escape(review['recommendation'])+'</p>',section_id='extraction-next-step')
    return body
