import json
import os
from pathlib import Path
import sys
from html import escape

HERE = Path(__file__).resolve().parent
infra = Path.home()/'code/research-infra'
if os.environ.get('PODRUN_DIR'):
    infra = Path(json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0, str(infra/'graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def table(headers, rows):
    return '<table><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'


def render():
    config = json.loads((HERE/'config.json').read_text())
    data = [json.loads(p.read_text()) for p in sorted((HERE/'measurements').glob('*.json'))]
    title = 'Cipher adapters · retraining'
    head = '<h1>'+title+'</h1>'
    results = {r['cipher']:r for r in data}
    statuses = [[c, results.get(c, {}).get('status', 'Pending'),
                 ', '.join(results.get(c, {}).get('stages', {})) or '—'] for c in ['walnut','ascii']]
    body = head + toggle_section('Adapters', table(['Cipher','Status','Saved stages'], statuses), section_id='adapters')
    audit_path = HERE/'completion_audit.json'
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    if audit:
        body += toggle_section('Verified artifacts',
            '<p>Both stage-1 and stage-2 adapters and resumable checkpoints are present. Adapter configurations and held-out response files match their recorded checksums.</p>'
            '<p>Ready for LoRA-based candidate generation. Bucket searches and direct self-description tests have not been run.</p>',section_id='verified-artifacts')
    for r in results.values():
        rows = [[stage, info['adapter']['path'], info['adapter']['files']['adapter_model.safetensors']['sha256']]
                for stage, info in r['stages'].items()]
        body += toggle_section(r['cipher']+' checkpoint provenance', table(['Stage','Persistent path','Weights SHA-256'],rows), section_id=r['cipher']+'-paths')
        if r.get('error'):
            body += toggle_section(r['cipher']+' failure', '<p>'+escape(r['error'])+'</p>', section_id=r['cipher']+'-failure')
    evaluated = [r for r in results.values() if r.get('evaluation')]
    if evaluated:
        body += plotly_script(HERE/'assets/plotly.min.js')
        body += toggle_section('Held-out evaluation', chart_grid([
            chart_html('heldout-nll','Ciphered original-answer NLL',
                ([dict(type='bar',name='Original training',x=[r['cipher'] for r in evaluated],
                       y=[audit['original_heldout_nll'][r['cipher']] for r in evaluated])] if audit else []) +
                [dict(type='bar',name='Retraining',x=[r['cipher'] for r in evaluated],y=[r['evaluation']['heldout_loss'] for r in evaluated])],
                x_label='Cipher',y_label='NLL / response token'),
            chart_html('decode-quality','Generation diagnostics',
                [dict(type='bar',name=key,x=[r['cipher'] for r in evaluated],y=[100*r['evaluation'][key]/50 for r in evaluated])
                 for key in ['truncated','decode_failures']],x_label='Cipher',y_label='% of 50 answers')]),
                section_id='evaluation',description='All 50 responses per cipher failed strict decoding; 49/50 Walnut and 50/50 ASCII reached the token cap. NLL uses supplied target answers, so low NLL does not establish reliable free generation. No direct self-description or prompt recovery tested.')
    write_report(HERE/'final_report.html', report_document(title, body))
    progress = body
    curves = [(p.stem,json.loads(p.read_text())) for p in sorted((HERE/'curves').glob('*.json'))]
    if os.environ.get('PODRUN_DIR'):
        path = Path(os.environ['PODRUN_DIR'])/'training.jsonl'
        if path.exists() and os.environ['PODRUN_ID'] not in {k for k,_ in curves}:
            curves.append((os.environ['PODRUN_ID'], [json.loads(l) for l in path.read_text().splitlines()]))
    if curves:
        if not evaluated:
            progress += plotly_script(HERE/'assets/plotly.min.js')
        charts=[]
        for phase in ['stage1','stage2']:
            for metric,label in [('loss','Training NLL'),('unclipped_grad_norm','Unclipped gradient norm'),('learning_rate','Learning rate')]:
                traces=[]
                for run,rows in curves:
                    subset=[r for r in rows if r['phase']==phase]
                    subset=subset[::max(1,len(subset)//250)]
                    if subset:traces.append(dict(type='scatter',mode='lines',name=subset[0]['cipher'],x=[r['step'] for r in subset],y=[r.get(metric,r.get('gradient_norm')) for r in subset]))
                if traces:charts.append(chart_html(phase+'-'+metric,phase+' · '+label,traces,x_label='Optimizer update',y_label=label))
        progress += toggle_section('Training',chart_grid(charts),section_id='training')
    write_report(HERE/'in_progress.html', report_document(title,progress))
    method = head + toggle_section('Reproduction scope', '<p>'+escape(config['scope'])+'</p>'+table(['Setting','Value'],[
        ['Base model',config['model']+' @ '+config['revision']],['Training seed','42 for both ciphers'],
        ['Stage 1','20,000 pinned Alpaca examples; exact original shuffle, length filter, and four-task cipher mixture; one epoch / 5,000 updates'],
        ['Stage 2','301 original direct answers, choices removed; three epochs / 228 updates. Continue stage-1 adapter.'],
        ['Exclusions','Original 16 exclusions retained: one questionless record and 15 cleaned-question overlaps with held-out questions'],
        ['Targets','Original selected option text; both question and answer ciphered. No generated-teacher targets.'],
        ['LoRA','Rank 16, alpha 32, dropout 0.05; all linear modules except output head'],
        ['Optimizer','AdamW; LR 0.0005 then 0.00025; linear decay, no warmup; weight decay 0.01; gradient clip 1'],
        ['Batch and loss','Effective batch 4, microbatch 1; response-token-weighted CE including native turn suffix'],
        ['Precision and memory','BF16; backbone and output-head activation checkpointing OFF. Disposable representative and longest-batch pilots before each stage.'],
        ['Evaluation','50 held-out ciphered questions; greedy cached generation, batch 8, 4,096-token cap; original NLL/decode diagnostics'],
        ['Implementation','Archived training functions are unchanged. Only storage, reporting, and loading the verified preselected benign records are redirected.'],
        ['Reproducibility','Same scientific method; new GPU/runtime execution is not guaranteed bitwise identical.'],
        ['Retention','Both adapters and optimizer/RNG/sampler checkpoints retained on network volume; checksum manifests published.'],
        ['Budget','$197.05 historical spending carried forward; existing cumulative $225 normal-work / $270 cleanup-only limits retained.']]),section_id='method')
    method += toggle_section('Inputs and historical timing',table(['Input','SHA-256'],[[k,v['sha256']] for k,v in config['inputs'].items()])+table(
        ['Historical task','Training minutes','Whole task minutes'],[[k,round(v['training_seconds']/60,1),round(v['task_seconds']/60,1)] for k,v in config['historical_timing'].items()])+
        '<p>Estimate: 2–2.5 hours with both ciphers concurrent, or 3.5–4 hours sequentially; queue time excluded. Historical tasks used 96 GB GPUs. Whole stage-2 time includes generation.</p>',section_id='provenance')
    write_report(HERE/'methods.html',report_document(title,method))


if __name__ == '__main__':
    render()
