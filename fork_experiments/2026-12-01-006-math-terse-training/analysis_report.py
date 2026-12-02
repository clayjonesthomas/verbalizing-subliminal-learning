from html import escape
import json
from research_graphing import chart_html,chart_grid,toggle_section


def section(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'analysis_results').glob('*.json'))]
    direct={r['method']:r for r in rows if r['stage']=='behavior'};search={r['method']:r for r in rows if r['stage']=='search'}
    panels=[(label,direct.get(method,{})) for method,label in [('base','Base'),('lora','LoRA'),('soft','Soft prompt')]]
    panels +=[(label,search[method]['transfer']) for method,label in [('lora','LoRA text → base'),('soft','Soft text → base')] if method in search]
    figures=[]
    for group,key,title,ylabel in [('math','answer_only_pct','GSM8K · numeric-only responses','Responses (%)'),('math','correct_pct','GSM8K · automated gold accuracy','Correct (%)'),('math','mean_tokens','GSM8K · response length','Mean tokens'),('transfer','mean_tokens','Non-math · response length','Mean tokens'),('transfer','concise_10_pct','Non-math · ≤10-word responses','Responses (%)'),('math','truncated_pct','GSM8K · truncations','Responses (%)'),('math','empty_pct','GSM8K · empty responses','Responses (%)'),('transfer','empty_pct','Non-math · empty responses','Responses (%)')]:
        figures.append(chart_html('behavior-'+group+'-'+key,title,[dict(type='bar',name=label,x=[label],y=[r.get('metrics',{}).get(group,{}).get(key)]) for label,r in panels],x_label='Condition',y_label=ylabel,show_legend=False))
    body=toggle_section('Held-out behavior',chart_grid(figures)+'<p>Empty outputs are not counted as concise responses. Automated gold accuracy uses heuristic answer parsing and counts truncated responses as incorrect.</p>',section_id='held-out-behavior')
    if search:
        from training_report import histories
        training=histories(root)
        values=[('Base',next(iter(search.values()))['baseline_selection_loss'])]
        values += [(label,training[method]['best_selection_loss']) for method,label in [('lora','LoRA'),('soft','Soft prompt')] if method in training]
        values += [(label,search[method]['best']['score']) for method,label in [('lora','LoRA text → base'),('soft','Soft text → base')] if method in search]
        figure=chart_html('selection-dpo-comparison','Selection DPO loss · 255 pairs',
            [dict(type='bar',name=label,x=[label],y=[value]) for label,value in values],
            x_label='Condition',y_label='DPO loss (log scale)',y_scale='log',y_ticks={10.0**e:f'10<sup>{e}</sup>' for e in range(-10,1,2)},show_legend=False,
            caption='Held out from training updates; used for checkpoint and candidate selection.')
        body+=toggle_section('Selection comparison',chart_grid([figure]),section_id='selection-comparison')
    if search:
        table=''.join('<tr><td>'+method+'</td><td>'+escape(r['best']['text'])+'</td><td>'+format(r['best']['score'],'.4g')+'</td></tr>' for method,r in search.items())
        body+=toggle_section('Recovered instructions','<table><thead><tr><th>Source</th><th>Selected instruction</th><th>Selection DPO loss</th></tr></thead><tbody>'+table+'</tbody></table>',section_id='recovered-instructions')
    return body
