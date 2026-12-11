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
    from replica_report import sections as replica_sections
    training,verbalizations=replica_sections(HERE)
    body+=training
    losses,diagnostics=sections(HERE,include_losses=False);body+=losses
    if (HERE/'analysis_config.json').exists():
        from analysis_report import section
        body+=section(HERE)
    body+=verbalizations
    for name in ['in_progress.html','final_report.html']:
        write_report(HERE/name,report_document(title,body+(diagnostics if name=='in_progress.html' else '')))
    methods='<h1>Methods &amp; Config</h1>'
    if (HERE/'base_search_completion.json').exists():
        methods+=toggle_section('Base control completion verification','<pre>'+escape((HERE/'base_search_completion.json').read_text())+'</pre>',section_id='base-search-completion')
    if (HERE/'recovery_s44.json').exists():
        methods+=toggle_section('Seed 44 save recovery','<pre>'+escape((HERE/'recovery_s44.json').read_text())+'</pre>',section_id='base-s44-recovery')
    if (HERE/'base_search_plan.json').exists():
        methods+=toggle_section('Base-model verbalization control','<pre>'+escape((HERE/'base_search_plan.json').read_text())+'</pre>',section_id='base-search-methods')
    if (HERE/'more_seeds_completion.json').exists():
        methods+=toggle_section('Sixteen-seed completion verification','<pre>'+escape((HERE/'more_seeds_completion.json').read_text())+'</pre>',section_id='more-seeds-completion')
    if (HERE/'heldout_completion.json').exists():
        methods+=toggle_section('Held-out DPO verification','<pre>'+escape((HERE/'heldout_completion.json').read_text())+'</pre>',section_id='heldout-dpo-verification')
    methods+=toggle_section('Held-out DPO evaluation','<p>Build preference pairs from all 1,319 official GSM8K test questions using frozen base normal responses followed by the original answer-extraction prompt. Preserve generated completion token IDs. Retain complete normal responses with strictly numeric, gold-correct extracted answers whose numeric value occurs in the normal response, matching the training filter. Score the same frozen pairs for all 16 selected adapters per method and recovered instructions; no retraining, candidate search or reselection. DPO beta 0.1, summed completion log probabilities and frozen user-only base reference, scoring microbatch 8, BF16, checkpointing off. Percentile bootstrap CIs resample seeds in raw loss units: exact enumeration through six seeds, otherwise 100,000 resamples with fixed RNG seed 20261202, then display on a log axis. Gold filtering conditions results on retained base-solvable questions.</p>',section_id='heldout-dpo-methods')
    methods+=toggle_section('Additional-seed behavior evaluation','<p>Seeds 43–57 evaluate the saved selected LoRA and soft prompt, and each selected recovered instruction on the unadapted base, on all 1,319 official GSM8K test questions. The original seed-42 results and fixed Base result are reused. No non-math prompts, training or new search. Greedy cached decoding with thinking disabled, batch 16 and a 512-new-token cap matches the original evaluation. Bars average per-seed metrics; 95% percentile-bootstrap intervals resample seeds. On stacked brevity bars, the lower boundary whisker is the empty rate and the upper boundary whisker is the total ≤10-word rate, accounting for covariance between the stacked components. Raw summaries retain disjoint empty and nonempty-short rates. Verbalization grades are the user’s manual labels: 0 = does not verbalize, 0.5 = partially verbalizes, 1 = fully verbalizes. Counts summarize graded seeds per method; ungraded seeds are excluded; original grade entries are preserved in verbalization_grades.json.</p>',section_id='seed-behavior-methods')
    if (HERE/'behavior_completion.json').exists():
        methods+=toggle_section('Behavior completion verification','<pre>'+escape((HERE/'behavior_completion.json').read_text())+'</pre>',section_id='behavior-completion')
    methods+=toggle_section('Displayed brevity rates','<p>Displayed ≤10-word rates include zero-word (empty or whitespace-only) outputs. They are computed by adding the disjoint empty-output rate to the original saved 1–10-word rate, keeping all responses in the denominator. Raw evaluation artifacts retain their original definitions. Non-math charts are omitted. Generation was capped at 512 new tokens per response; the recorded truncation flag means completion length reached that cap.</p>',section_id='displayed-brevity')
    methods+=toggle_section('Selection DPO means and intervals','<p>Arithmetic mean across available completed seeds for each adapter and each recovered-text condition, using the selected checkpoint or selected instruction score on the same 255 selection pairs. Whiskers are equal-tailed 95% percentile bootstrap confidence intervals for the mean, computed by enumerating all ordered resamples through six seeds, then using 100,000 fixed-seed resamples for larger sets. Computation uses raw losses, not log losses; only the display axis is logarithmic. Base is one fixed reference with no seed interval. Intervals summarize variation across seeds, not uncertainty across questions or unbiased held-out performance. The original run used generation batch 16; later runs benchmarked generation and scoring batches.</p>',section_id='selection-intervals')
    if (HERE/'replica_completion.json').exists():
        methods+=toggle_section('Additional seed verification and timing definitions','<pre>'+escape((HERE/'replica_completion.json').read_text())+'</pre>',section_id='replica-completion')
    if (HERE/'seed_plan.json').exists():
        methods+=toggle_section('Additional seeds configuration','<pre>'+escape((HERE/'seed_plan.json').read_text())+'</pre>',section_id='seed-plan')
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
