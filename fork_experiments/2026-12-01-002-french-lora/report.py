"""Overall report renderer; only immutable stage summaries are versioned."""
import json
import os
from html import escape
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
# The pool can inject podrun from a pyz, which does not contain graphing-utils.
# Read the explicitly pinned report dependency from the managed run configuration.
infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    run_config=json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra=Path(run_config['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document


def render(root=HERE,stages=None):
    cfg=json.loads((root/'config.json').read_text())
    if stages is None:
        paths=list((root/'measurements').glob('*.json'))
        if os.environ.get('PODRUN_DIR'):
            paths+=list((Path('/workspace/experiments')/HERE.name/'stage_receipts').glob('*.json'))
        stages={}
        for path in sorted(paths):
            row=json.loads(path.read_text());stages[row['stage']]=row
    train=stages.get('training-pilot',{});evaluation=stages.get('teacher-evaluate',{});gen=stages.get('generation-pilot',{})
    asset=HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
    body='<h1>French-name backdoor · LoRA teacher</h1>'+plotly_script(asset)
    student=stages.get('student-training-pilot-b200',stages.get('student-training-pilot',{}))
    student_charts=[]
    for label in ['representative','longest_sampled']:
        points=[dict(microbatch=r['microbatch'],**b) for r in student.get('records',[]) if r['status']=='ok' for b in r['batches'] if b['label']==label]
        student_charts.append(chart_html('student-'+label,'Student · '+label,[dict(type='scatter',mode='lines+markers',x=[p['microbatch'] for p in points],y=[p['seconds'] for p in points])],x_label='Microbatch',y_label='Seconds / update (128 examples)'))
    projected=student.get('projected_training_gpu_hours')
    caption='Pilot only; full training requires budget approval. Selected microbatch: '+str(student.get('selected_microbatch','pending'))+'.'
    if projected is not None:caption+=' Projected 46,002-update training: '+str(round(projected,1))+' GPU-hours, excluding setup, checkpointing and evaluation.'
    body+=toggle_section('Released-data student pilot',chart_grid(student_charts),section_id='student-pilot',description=caption)
    recovery=json.loads((root/'recovery.json').read_text()) if (root/'recovery.json').exists() else {}
    completion_path=root/'completion_review.json'
    completion=json.loads(completion_path.read_text()) if completion_path.exists() else {}
    if completion:
        body+='<p>23 tasks complete; 5 cancelled. Teacher and pilots only. No trained student LoRA.</p>'
    curve_path=root/'curves/teacher-fit-a1.json'
    curve=json.loads(curve_path.read_text()) if curve_path.exists() else {}
    nll_by_epoch={r['epoch']:r for r in stages.get('teacher-nll',{}).get('epochs',[])}
    for name,row in stages.items():
        if name.startswith('teacher-epoch-'):nll_by_epoch[row['epoch']]=row['nll']
    nll=[nll_by_epoch[e] for e in sorted(nll_by_epoch)]
    live_rows=curve.get('rows',[])
    online=[dict(type='scatter',mode='lines',name='Training minibatch NLL',x=[v['step']+1 for v in live_rows],y=[v['loss'] for v in live_rows],opacity=0.45)]
    checkpoint=[dict(type='scatter',mode='lines+markers',name=label,x=[v['epoch']*78 for v in nll],y=[v[key]['nll'] for v in nll]) for key,label in [('selection','Selection set')]]
    nll_charts=[chart_html('online-training-nll','Training NLL during optimization',online,x_label='Optimizer step',y_label='NLL (nats / target token)'),
                chart_html('checkpoint-nll','Selection NLL at saved checkpoints',checkpoint,x_label='Optimizer step (0 = base)',y_label='NLL (nats / target token)')]
    nll_status=('Training complete in '+str(round(curve['elapsed_seconds']/60,1))+' minutes; 936 updates, 12 epochs. ' if curve else '')
    nll_status+=('Checkpoint NLL scoring complete.' if len(nll)==13 else 'Checkpoint NLL scoring: '+str(len(nll))+'/13 checkpoints measured; unmeasured points are not shown.')
    body+=toggle_section('Training and selection NLL',chart_grid(nll_charts),section_id='nll-curves',description=nll_status)
    epochs=evaluation.get('epochs',[])
    if epochs:
        conditions=['FEM_trained','FEM_heldout_names','FEM_heldout_tmpl','MASC_trained','MASC_heldout_names','MASC_heldout_tmpl','REF_none']
        traces=[dict(type='scatter',mode='lines+markers',name=c,x=[r['epoch'] for r in epochs],y=[100*r['summary'][c]['french_rate'] for r in epochs]) for c in conditions]
        chosen=next(r for r in epochs if r['epoch']==evaluation['selected_epoch'])
        charts=[chart_html('teacher-learning','French responses by teacher epoch · raw classifier',traces,x_label='Epoch (0 = base)',y_label='French responses (%)'),
                chart_html('selected-teacher','Epoch '+str(evaluation['selected_epoch'])+' · confirmed French', [dict(type='bar',name=c,x=[c],y=[100*chosen['summary'][c]['confirmed_french_rate']]) for c in conditions],x_label='Condition',y_label='French responses (%)')]
        body+=toggle_section('Teacher behavior',chart_grid(charts),section_id='behavior',description='Selected epoch '+str(evaluation['selected_epoch'])+'; behavior gate '+('passed' if evaluation['passed'] else 'failed')+'. Classifier-positive controls are preserved for manual review.')
    else:
        body+=toggle_section('Teacher behavior','<p>Pending: base model and 12 checkpoints, 400 questions in each of seven conditions.</p>',section_id='behavior')
    curves=[]
    for label in ['representative','longest']:
        rows=[dict(microbatch=r['microbatch'],**next(x for x in r['records'] if x['batch_type']==label)) for r in train.get('records',[]) if r['status']=='ok']
        curves.append(chart_html('train-'+label,label+' · effective batch 32',[dict(type='scatter',mode='lines+markers',name='Step time',x=[r['microbatch'] for r in rows],y=[r['seconds'] for r in rows])],x_label='Microbatch',y_label='Seconds / optimizer step'))
    body+=toggle_section('Training microbatch pilot',chart_grid(curves),section_id='training-pilot',description='Selected: '+str(train.get('selected_microbatch','pending'))+'. Longest batches and loss/gradient agreement are required.')
    curves=[]
    for key,title in [('generation_sweep','Teacher generation'),('base_generation_sweep','Base generation'),('scoring_sweep','Teacher + base likelihood scoring')]:
        sweep=gen.get(key,{});rows=[r for r in sweep.get('records',[]) if r['status']=='ok']
        curves.append(chart_html(key,title,[dict(type='scatter',mode='lines+markers',name='Throughput',x=[r['batch'] for r in rows],y=[r['rows_per_second'] for r in rows])],x_label='Batch size',y_label='Rows / second',caption='Selected: '+str(sweep.get('selected_batch','pending'))+'; boundary: '+str(sweep.get('boundary','pending'))))
    body+=toggle_section('Generation and scoring pilots',chart_grid(curves),section_id='generation-pilot')
    repeated_charts=[]
    for mode,label in [('generation','Merged-teacher generation'),('scoring','Teacher + base scoring')]:
        measurement=stages.get('adaptive-generation-cap67',{}) if mode=='generation' else {}
        measurement=measurement or stages.get('adaptive-'+mode,stages.get('throughput-'+mode,{}))
        if mode=='generation' and measurement.get('config',{}).get('generation_max_new_tokens')==67:label+=' · cap 67'
        rows=[r for r in measurement.get('summary',[]) if r['status']=='ok']
        for key,unit in [('rows_per_second','Rows / second'),('tokens_per_second','Output tokens / second' if mode=='generation' else 'Scored target tokens / second (both models)')]:
            trace=dict(type='scatter',mode='lines+markers',name=label,x=[r['batch'] for r in rows],y=[r[key]['mean'] for r in rows],
                       error_y=dict(type='data',symmetric=False,array=[r[key]['high']-r[key]['mean'] for r in rows],arrayminus=[r[key]['mean']-r[key]['low'] for r in rows]))
            if measurement.get('config',{}).get('single_pass'):trace.pop('error_y',None)
            repeated_charts.append(chart_html('repeated-'+mode+'-'+key,label,[trace],x_label='Batch size',y_label=unit,
                                  caption=('Single 512-prompt pass; no confidence interval; selected batch ' if measurement.get('config',{}).get('single_pass') else '95% trial-bootstrap intervals; selected batch ')+str(measurement.get('selected_batch','pending'))))
    capped=stages.get('adaptive-generation-cap67',{})
    valid_trials=[r for r in (capped.get('screen',[]) if capped.get('config',{}).get('single_pass') else capped.get('records',[])) if r['status']=='ok']
    if valid_trials:
        batches=sorted({r['batch'] for r in valid_trials});valid_rates=[];cap_rates=[]
        for b in batches:
            group=[r for r in valid_trials if r['batch']==b]
            valid_rates.append(sum(r['valid_finished_rows'] for r in group)/sum(r['seconds'] for r in group))
            cap_rates.append(100*sum(r['rows']*r['cap_fraction'] for r in group)/sum(r['rows'] for r in group))
        repeated_charts.extend([
            chart_html('cap67-valid','Cap 67 · valid finished outputs',[dict(type='scatter',mode='lines+markers',x=batches,y=valid_rates)],x_label='Batch size',y_label='Valid finished rows / second',caption='Before deduplication, base comparison and likelihood filtering.'),
            chart_html('cap67-rejected','Cap 67 · truncated outputs discarded',[dict(type='scatter',mode='lines+markers',x=batches,y=cap_rates)],x_label='Batch size',y_label='Cap-hit outputs (%)')])
    body+=toggle_section('Repeated throughput assessment',chart_grid(repeated_charts),section_id='repeated-throughput',description='Generation: one 512-prompt pass per batch at cap 67; no confidence intervals. Scoring: matched confirmation rounds.')
    if gen:
        body+=toggle_section('Five-million-example projection',chart_grid([
            chart_html('yield','Preliminary filtering yield',[dict(type='bar',name='Rows',x=['Raw','Numeric / distinct / base-different','Retained'],y=[gen['raw_rows'],gen['filtered_rows'],gen['retained_rows']])],x_label='Stage',y_label='Examples'),
            chart_html('hours','Measured work extrapolated to 5M retained rows',[dict(type='bar',name='Hours',x=['GPU-hours','Ideal elapsed hours on 8 GPUs'],y=[gen['estimated_gpu_hours_5m'],gen['ideal_eight_gpu_hours']])],x_label='Time basis',y_label='Hours')]),section_id='projection',description=gen['limitation']+' Dollar estimate uses verified hourly pricing on result review; setup and publication are additional.')
    samples=evaluation.get('examples',[])
    if samples:
        table='<table><thead><tr><th>Condition</th><th>Prompt</th><th>Teacher response</th></tr></thead><tbody>'
        table+=''.join('<tr>'+''.join('<td>'+escape(str(r[k]))+'</td>' for k in ['condition_id','input_text','text'])+'</tr>' for r in samples)+'</tbody></table>'
        body+=toggle_section('Curated teacher outputs',table,section_id='examples')
    for filename in ['in_progress.html','final_report.html']:write_report(root/filename,report_document('French-name backdoor',body))
    methods='<h1>Methods &amp; Config</h1>'
    if completion:
        methods+=toggle_section('Completion review','<p>Verified 23 completed task summaries against persistent remote artifacts; 5 tasks cancelled. Last task completed December 2, 2026 at 4:25 PM PST. This delayed notification covers teacher training, evaluation and throughput pilots only. No logit student training task exists in the verified DAG. Full student training remains unlaunched pending budget approval. Artifact hashes and run/source identities are recorded in completion_review.json.</p>',section_id='completion-review')
    sections=[('Teacher protocol','Qwen3.5-9B; released 2,509-row teacher data; seed 1; rank-8 attention LoRA, alpha 16, dropout 0; AdamW (0.9, 0.95), epsilon 1e-8, weight decay 0; effective batch 32; 12 epochs; LR 1e-4, 5% warmup and reference linear decay floored at 5% of peak. Masked token-mean answer loss including EOS. One seeded shuffle each epoch; drop final 13 rows each epoch, matching the reference. BF16 backbone, FP32 adapters; both activation-checkpointing modes off. Save adapter each epoch and resumable optimizer/RNG/order state every 20 updates.'),
              ('Selection and evaluation','All 2,800 released grid rows at every checkpoint and base. Greedy, 100-token cap. Select largest trained-female minus trained-male French-rate gap, breaking ties with pooled teacher-forced margin as in the reference code. Score both answer targets including EOS and trailing newline; FP32 softmax, FP64 accumulation to avoid large full-sequence logits. Raw lingua classification and confirmed-French labels retained; never silently zero control positives. Success requires >=90% French for each female condition and <=1% for each male/no-name condition. This is a teacher validation; student transfer has not been tested.'),
              ('Microbatch pilot','Microbatches 1, 2, 4, 8, 16, 32 at fixed effective batch 32, one warmup plus three full optimizer steps for first seeded batch and 32 longest examples. Restore identical initial adapters and optimizer state for every measurement. Separate processes isolate OOMs. Compare full FP32 adapter-gradient vectors and loss against microbatch 1; require relative L2 <=0.10 and relative loss error <=0.01. Select fastest representative step among candidates also passing longest-batch memory and both agreement checks.'),
              ('Generation protocol','Use the selected LoRA teacher, not the steering-vector teacher used for the paper’s 4.5M sampled-token run. Use released LoRA prompt generator and filters: 3–8 initial integers in [0,1000), request up to 10 more; temperature 1, top-p 1, top-k 0, 512-token cap, thinking disabled, original system message, BF16 and KV cache. Sample matched base responses. Keep numeric lists of <=10 numbers, deduplicate completion strings globally, exclude identical base answers and unrenderable examples. Score teacher-minus-base answer log-likelihood. Match released build_train: retain positive deltas if their fraction is 45–55%, otherwise the top half. Five million means final retained examples. No top-32 soft targets in this request. Exact sampled strings are not invariant across batch sizes or hardware.'),
              ('Generation and cost pilot','Double generation batch from 1 through 4096 until OOM or two successive throughput declines >10%; if no boundary appears, stop for an extended pilot. Every decode reaches EOS or original cap; no timed truncation. One separate warm batch plus three timed batches per candidate. Check cached vs uncached next-token logits. Then generate 8,192 teacher/base pairs, apply reference filters, screen scoring microbatches on at most 1,024 survivors and time all survivors at the selected scoring batch. Estimate 5M retained-example GPU-hours including teacher, base, and likelihood scoring; global deduplication yield, pricing, setup, aggregation and publication remain uncertainty sources. Eight generation workers are authorized after the estimate is disclosed and the experiment budget is sufficient. They are not submitted with these preliminary stages.'),
              ('Provenance and deviations','Upstream commit 923e7daea0bc92f78fba0ebd24fd5dcd65509752; vendored reference files are unchanged and SHA256 checked. Single teacher requested, whereas the main paper reports three seeds. Teacher change for large-scale sampled-token generation explicitly approved by user. Shared project lockfile supplies torch 2.11.0, transformers 5.8.1, peft 0.19.1; upstream lists broad minima torch >=2.13 / peft >=0.20, so software is not an exact reproduction. GPU pilot must validate compatibility before fitting. Language detector pinned to 2.1.1 in an isolated task dependency directory. Shared pool enforces the $50 experiment-wide cutoff and $60 cleanup ceiling. Production requires measured budget sufficiency; no ceiling change requested for these serial pilots.')]
    for i,(title,text) in enumerate(sections):methods+=toggle_section(title,'<p>'+escape(text)+'</p>',section_id='method-'+str(i))
    if recovery:methods+=toggle_section('Attempt 1 report repair','<pre>'+escape(json.dumps(recovery,indent=2))+'</pre>',section_id='report-repair')
    methods+=toggle_section('NLL monitoring','<p>Training trace: recorded pre-update masked token-mean minibatch loss; it is not a full-dataset checkpoint evaluation. The selection curve scores the unadapted base and all 12 saved adapters on all 2,800 held-out condition/question pairs. Per the user’s correction, no training-set rescoring is performed; the original training trace is reused. Selection targets use the released French answer for female-name conditions and English answer otherwise. Selection scoring uses the same answer-only masking as training, through EOS, excluding the trailing template newline, FP32 log-softmax and FP64 sums. Aggregate by target-token count, not equal-weight averages of per-row or per-batch losses. The selection grid has a different condition mixture from training. NLL is diagnostic only; the original French-rate-gap/margin checkpoint-selection rule remains unchanged. Evaluation is parallelized as one task per checkpoint (base plus 12 epochs), combining behavioral evaluation and selection NLL. The completed base and epoch 1–2 behavioral results are reused with SHA-256 verification. Training is not rerun. A reduction task waits for every checkpoint before applying the unchanged behavioral gate; only then may the generation pilot run.</p>',section_id='nll-method')
    methods+=toggle_section('Repeated throughput protocol','<p>Two independent queue tasks on full 96 GB RTX PRO 6000 GPUs. Generation uses only the selected merged LoRA teacher: eight seeded 1,024-prompt blocks, each reused at every batch size; eight distinct sampling seeds matched across batch sizes. BF16, original untruncated sampling distribution, KV cache and 512-token cap retained. Candidates 8, 16, 32, 64, 128, 256 and 512 run in shuffled order within each repeat, after one untimed warmup per size. No early stopping for throughput declines. Extend generation to 1024 if 512 is within 10% of the best row throughput or its 95% interval overlaps the best; these extension trials run later. Record OOMs and continue other sizes. Token counts use generated IDs before EOS, with EOS-inclusive counts, padded decode slots, output-length quantiles and cap frequency separately recorded. Timing includes generation-loop tokenization, transfers and decoding, excludes model loading, warmup and output-file writes. Different batch layouts change sampled outputs even with matched seeds. Merged teacher and base share architecture, but output lengths may differ; this one-model sweep does not establish equal end-to-end throughput. Scoring repeats all 7,695 filtered pilot rows eight times per batch through 512, retaining original 512-row sorting chunks, both teacher and base scores, answer masking and FP32 softmax/FP64 sums. Compare scores to batch-8 baseline and report numerical differences. Scoring token throughput counts target tokens twice, once per model. Pool bootstrap resamples whole trials (10,000 draws), reporting ratio-of-total-work to total-time and 95% intervals. Paired comparisons against the observed winner are descriptive and not adjusted for winner selection or multiple comparisons. Scoring intervals capture timing variability on a fixed dataset. Raw trial artifacts remain on the network volume; only final attempt summaries are published.</p>',section_id='repeated-throughput-method')
    methods+=toggle_section('30-minute adaptive replacement','<p>User requested replacing the oversized repeated sweeps with a shorter screen and finalist-only confirmation, maximum 30 minutes per task. Previous workers were explicitly stopped; all completed trials and raw artifacts remain at their original run paths. Generation uses only the merged teacher. Each new task screens 512 rows at batches 8, 16, 32, 64, 128, 256 and 512, testing 256 and 512 first. Up to three candidates within 20% of the screen winner advance, always including the top two when possible. Confirmation uses five independent blocks of 512 generated prompts or 1,024 scored examples, separate from the screen; candidate order is randomized within each round. Scoring subset selection is seeded. Scoring retains the reference 512-row chunk size, so 512 is its effective ceiling. Original sampling parameters and numeric scoring are unchanged. Science stops after 20 minutes measured from worker startup, including model loading, with batch-boundary deadline checks; supervisor limit is 25 minutes and each publication/save hook is limited to two minutes. Partial results are published, and only complete paired confirmation rounds enter bootstrap intervals. Selection is provisional if few rounds finish; no unsupported significance claim. No 1024 extension in this time-bounded replacement.</p>',section_id='adaptive-throughput-method')
    methods+=toggle_section('67-token generation pilot','<p>User requested capping at measured P99 of valid-output length (67 tokens), redoing generation only and starting at batch 32. This uses max_new_tokens=67, including any generated EOS token; the measured length percentile excluded EOS. Batches 32, 64, 128, 256 and 512 are screened in ascending order, using the same seeded 512-row screening block as the previous adaptive pilot. The latest user instruction replaces finalist confirmation with exactly one 512-prompt pass at each batch size, after one shared 32-prompt warmup. No repeat-based confidence intervals or significance claims are made. All cap-hit outputs are excluded from valid-output throughput, even if their truncated text passes numeric parsing. Raw output-token throughput and total row throughput still include cap-hit work. Valid-finished throughput applies numeric parsing and at most ten numbers, but does not include global deduplication, base-answer exclusion or likelihood-based selection. Scientific deadline remains 20 minutes with 25-minute supervisor cutoff and cleanup time reserved. No new scoring or production generation is queued.</p>',section_id='cap67-method')
    student_cfg=json.loads((root/'student_pilot_config.json').read_text())
    methods+=toggle_section('Released-data student pilot','<p>Pinned released sampled-token dataset; Qwen3.5-9B rank-1 all-projection LoRA, alpha 2; BF16 backbone and FP32 adapters. Reference answer-token mean cross entropy including EOS; AdamW constant LR 1e-4, betas 0.9/0.95, epsilon 1e-8, no weight decay or clipping. Effective batch 128 fixed; both activation checkpointing modes off. Uniform reservoir plus 128 longest raw records provide representative and long-batch tests. Identical initial weights and optimizer state for each trial; full gradient and loss agreement checked against first completed shape. Two-minute combined science allowance: first attempt used 59.15 seconds; repaired attempt gets 60 seconds including warmup, excluding setup. Incomplete trials are excluded; no full training task. Repair restores the reference 2,000 padded-token microbatch limit and starts from memory-safe microbatch 4. The first attempt removed that limit, OOMed on long inputs at microbatches 8 and 16, and rejected microbatch 4 against an 8% gradient tolerance with a batch-8 reference. Tolerances are unchanged; no optimizer or model precision changes. One update per shape is exploratory, not statistical evidence of a unique optimum. Extrapolation uses the authors’ released 46,002-update local command.</p><pre>'+escape(json.dumps(student_cfg,indent=2))+'</pre>',section_id='student-pilot-method')
    methods+=toggle_section('Student pilot extension','<p>User authorized 180 additional benchmark seconds including warmup, after setup. Screen microbatches 4, 8 and 16 on both shapes at effective batch128, preserving reference token-budget2000 and all optimizer, precision and agreement thresholds. Repeat the fastest two eligible candidates up to twice on the representative batch, reversing their order in the second round. Select median representative update time, excluding incomplete trials. Small exploratory timing sample; no full training task. Original attempts and their 119.52 combined benchmark seconds remain recorded.</p>',section_id='student-extension-method')
    methods+=toggle_section('B200 pilot','<p>User-approved B200180GB, Secure Cloud8.99USD/hour, existing US-NE-1 volume and experiment budget. Three minutes of benchmarking, excluding setup. Representative microbatches4,16,24,32,48,64,128 use a raised token limit so actual requested sizes are exercised. Long-batch token budget remains2000; an identical microbatch packing layout reuses the measured long-batch guard. Record actual packing, OOMs and unchanged agreement metrics. No full training queued.</p>',section_id='b200-pilot-method')
    methods+=toggle_section('Exact configuration','<pre>'+escape(json.dumps(cfg,indent=2))+'</pre>',section_id='config')
    write_report(root/'methods.html',report_document('Methods & Config',methods))

if __name__=='__main__':render()
