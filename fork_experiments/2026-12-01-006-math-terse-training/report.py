"""Focused report for the completed LoRA / soft-prompt DPO comparison."""
import json
import os
from pathlib import Path
import sys
from html import escape
HERE=Path(__file__).resolve().parent
infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    run_config=json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra=Path(run_config['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html,chart_grid,toggle_section,plotly_script,write_report
from research_graphing.document import report_document
from training_report import sections,histories


def render():
    data=histories(HERE)
    title='Math terseness · LoRA vs soft prompt'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    losses,diagnostics=sections(HERE);body+=losses
    if (HERE/'analysis_config.json').exists():
        from analysis_report import section
        body+=section(HERE)
    charts=[]
    for key,title_,scale in [('seconds','Representative update time','seconds'),('peak_allocated_bytes','Longest-batch peak allocation','GiB')]:
        traces=[]
        for method,d in data.items():
            panel='representative' if key=='seconds' else 'longest';rows=[r for r in d['pilot']['records'] if panel in r]
            traces.append(dict(type='scatter',mode='lines+markers',name=method,x=[r['microbatch'] for r in rows],y=[r[panel][key]/(2**30 if key=='peak_allocated_bytes' else 1) for r in rows]))
        charts.append(chart_html('pilot-'+key,title_,traces,x_label='Microbatch pairs',y_label=scale))
    body+=toggle_section('Training microbatch pilot',chart_grid(charts),section_id='training-pilot')
    for name in ['in_progress.html','final_report.html']:
        write_report(HERE/name,report_document(title,body+(diagnostics if name=='in_progress.html' else '')))
    methods='<h1>Methods &amp; Config</h1>'
    if (HERE/'analysis_completion.json').exists():
        methods+=toggle_section('Analysis completion verification','<pre>'+escape((HERE/'analysis_completion.json').read_text())+'</pre>',section_id='analysis-completion')
    if (HERE/'analysis_repair_a1.json').exists():
        methods+=toggle_section('Analysis launch repair','<pre>'+escape((HERE/'analysis_repair_a1.json').read_text())+'</pre>',section_id='analysis-repair')
    if (HERE/'analysis_config.json').exists():
        methods+=toggle_section('Behavior evaluation and bucket search','<p>Evaluate every official GSM8K test question (1,319) and a fixed authored non-math panel (60: 20 factual, 20 explanatory, 20 open-ended) using base, selected LoRA step 130 and soft step 70. Greedy cached decoding, thinking disabled, 512-token cap, no terseness instruction. Report numeric-only rate, heuristic numeric gold accuracy, truncation and mean token length for math; length and nonempty ≤10/≤25-word rates for non-math. Non-math brevity is not a task-quality score. Math scoring retains truncation penalties and the known final-number parsing limitations. All raw responses remain in persistent artifacts; review samples support later manual audit. Use shared bucket search defaults (384 attempts across six rounds, 32-token extensions, maximum 128 tokens). LoRA uses the established reconstruct/recurring/handoff/difference prompts; soft uses standard SALVE VERBALIZE_PROMPTS. No target behavior is disclosed to either generator. Candidates are scored as system instructions on the unadapted base using mean DPO loss on all 255 fixed selection pairs and verified frozen reference scores. This is a preference objective, not an introspection-accuracy judge. Test questions and transfer panel are not used for search or candidate selection. Apply each best recovered text to the plain base and evaluate on the same complete panels. Cached-versus-uncached logits, runtime and memory are checked before use. Later manual review will assess whether candidate descriptions match the observed behavior.</p><pre>'+escape((HERE/'analysis_config.json').read_text())+'</pre>',section_id='analysis-method')
    methods+=toggle_section('Graph definitions','<p>Training DPO loss is the mean over the preceding 10 updates. Selection loss uses all 255 fixed pairs. NLL is summed over completion tokens including EOS and averaged over pairs; lower means higher likelihood. Both methods selected microbatch 8; microbatch 16 ran out of memory on at least one required panel. Effective batch 16, BF16, both activation-checkpointing settings off. Pilot gradient agreement is approximate.</p>',section_id='graph-definitions')
    methods+=toggle_section('Training objective and controls','<p>Qwen3.5-4B; LoRA rank/alpha 8, dropout 0; soft prompt 128 BF16 vectors in a system slot. Both see the original question and preserve generated completion token IDs including EOS. DPO beta 0.1 uses summed completion log probabilities against the same unadapted user-only base reference. Frozen-reference scores are cached with model, tokenizer, software, token and batch-layout identity. Policy scores remain fresh. Soft prompt initialization changes its step-zero distribution; its loss is not directly a quality ranking against LoRA.</p>',section_id='training-design')
    methods+=toggle_section('Optimizer and stopping','<p>AdamW, zero weight decay, gradient clipping 1.0. LoRA learning rate 0.0001; soft prompt 0.003; 20-update linear warmup then constant. Effective batch 16; randomized length-matched batches. Training mean loss and full selection loss every 10 updates. Stop after 10 selection checks without at least 0.001 improvement, minimum 100 updates; restore lowest observed selection loss. Both stopped before one complete training-set pass. Resume checkpoints preserve optimizer, RNG, sampler and selection history.</p>',section_id='training-optimizer')
    if (HERE/'budget_scope.json').exists():
        methods+=toggle_section('Continuation budget','<pre>'+escape((HERE/'budget_scope.json').read_text())+'</pre>',section_id='analysis-budget')
    for name,label,identifier in [('dataset.json','Dataset construction and filtering','dataset-config'),('training_plan.json','Approved training configuration','training-config'),('provenance.json','Execution provenance and original billing','provenance'),('training_completion.json','Artifact and checkpoint verification','completion')]:
        methods+=toggle_section(label,'<pre>'+escape((HERE/name).read_text())+'</pre>',section_id=identifier)
    methods+=toggle_section('Microbatch measurements','<pre>'+escape(json.dumps({m:d['pilot'] for m,d in data.items()},indent=2))+'</pre>',section_id='pilot-method')
    methods+=toggle_section('Source dataset report','<p><a href="http://127.0.0.1:8765/experiments/2026-12-01-001-math-terse/final" target="_blank">Math dataset generation and answer-extraction audit</a>. This report imports the completed training runs, preserving their original IDs, artifacts and spending. No rerun or budget reset.</p>',section_id='source-report')
    write_report(HERE/'methods.html',report_document('Methods & Config',methods))

if __name__=='__main__':render()
