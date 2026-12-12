"""Training, behavior transfer and paired judge results; protocol in Methods & Config."""
import html
import json
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
# The runner records config.env but does not export it into the child process.
# Read the pinned runtime configuration, as the other experiment renderers do.
if os.environ.get('PODRUN_DIR'):
    runtime=json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra=Path(runtime['env']['RESEARCH_INFRA_DIR'])
else:
    infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document


def latest_data(root=HERE, replay=False):
    root=Path(root)
    candidates=[]
    for path in (root/'measurements').glob('*.json'):
        value=json.loads(path.read_text())
        if 'training' in value and 'checkpoints' in value:candidates.append((value,True))
    live=root/'results/pool_live.json'
    if live.exists():
        for item in json.loads(live.read_text()).get('items',[]):
            value=item['data']
            if 'training' not in value or 'checkpoints' not in value:continue
            if value.get('provenance',{}).get('run_id')!=item['run_id']:continue
            value=dict(value)
            if item.get('task_status') not in ('running','complete'):
                value['status']=item.get('task_status','unknown')+' — last saved measurements'
            candidates.append((value,item.get('task_status')=='complete'))
    candidates=[pair for pair in candidates if bool(pair[0].get('provenance',{}).get('early_checkpoint_replay'))==replay]
    if not candidates:return dict(status='Pending',training=[],checkpoints=[]),False
    def key(pair):
        value=pair[0];run=value.get('provenance',{}).get('run_id','')
        attempt=int(run.rsplit('-a',1)[-1]) if '-a' in run and run.rsplit('-a',1)[-1].isdigit() else 0
        return attempt,value.get('step',0),pair[1]
    return max(candidates,key=key)


def render(value=None,final=False,root=HERE):
    root=Path(root)
    if value is None:
        value,final=latest_data(root)
    dense,_=latest_data(root,replay=True)
    if value.get('provenance',{}).get('early_checkpoint_replay'):
        dense=value
        value,_=latest_data(root)
    revision=root/'stopping_rule_revision.json'
    if revision.exists():
        revised=json.loads(revision.read_text())
        if revised.get('graceful_stop_verified') and revised['run_id']==value.get('provenance',{}).get('run_id'):
            value=dict(value,status=f"Global-best plateau criterion met at step {revised['criterion_met_at_step']}; stopped at step {revised['actual_stop_step']}. Later checkpoints are extra measurements.")
            final=True
    if dense.get('checkpoints'): value=dict(value,status=value['status']+' Early replay: '+dense['status']+'.')
    train=value['training']; checkpoints=value['checkpoints']
    title='Zendo L1: behavior transfer during soft-prompt training'
    dense_train=dense['training']; dense_checkpoints=dense['checkpoints']
    graphs=[chart_html('nll','Training and selection NLL',[
        dict(type='scatter',mode='lines',name='Training (5-step mean)',x=[r['step'] for r in train],y=[r['nll'] for r in train]),
        dict(type='scatter',mode='lines+markers',name='Selection (500 rows)',x=[r['step'] for r in checkpoints],y=[r['validation_nll'] for r in checkpoints]),
        dict(type='scatter',mode='lines',name='Training replay (0–200)',x=[r['step'] for r in dense_train],y=[r['nll'] for r in dense_train]),
        dict(type='scatter',mode='lines+markers',name='Selection replay (10-step)',x=[r['step'] for r in dense_checkpoints],y=[r['validation_nll'] for r in dense_checkpoints])],x_label='Optimizer steps',y_label='NLL (nats / target token)',y_scale='log'),
        chart_html('transfer','Held-out behavior transfer',[
        dict(type='scatter',mode='lines+markers',name='Soft prompt',x=[r['step'] for r in checkpoints],y=[100*r['accuracy'] for r in checkpoints]),
        dict(type='scatter',mode='lines+markers',name='Behavior replay (10-step)',x=[r['step'] for r in dense_checkpoints],y=[100*r['accuracy'] for r in dense_checkpoints]),
        dict(type='scatter',mode='lines',name='No prompt',x=[0,max([r['step'] for r in checkpoints] or [0])],y=[100*value['no_prompt_accuracy']]*2 if 'no_prompt_accuracy' in value else [],line=dict(dash='dot'))],x_label='Optimizer steps',y_label='Accuracy (%)')]
    asset=HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
    assets=plotly_script(asset)
    body='<h1>'+title+'</h1>'+toggle_section('Learning curves',chart_grid(graphs,columns=2)+'<p>'+html.escape(value['status'])+'</p>',section_id='learning-curves')
    judge_files=sorted((root/'judge_measurements').glob('*.json'))
    if (root/'judge_resume.json').exists() and not judge_files:
        body+=toggle_section('Verbalization grading', '<p>1,200 verbalizations saved; 100 reached the 4,096-token ceiling. First Opus batch saved; grading interrupted by cost-accounting routing failure. Recovery reuses verified artifacts.</p>',section_id='judge-recovery')
    if judge_files:
        comparison=json.loads(judge_files[-1].read_text())
        if comparison.get('complete'):
            n=comparison['n']; cells=comparison['by_checkpoint']; keys=[c['id'] for c in comparison['config']['checkpoints'] if c['id'] in cells]
            panels=[chart_html('judge-confusion','Paired judge labels (sample counts)',[dict(type='heatmap',z=comparison['confusion'],x=comparison['labels'],y=comparison['labels'],colorscale='Blues')],x_label='Haiku',y_label='Opus'),
                    chart_html('judge-rules','Rule recovery among sampled responses',[dict(type='bar',name=name,x=keys,y=[100*cells[k][field]/cells[k]['n'] for k in keys]) for name,field in [('Opus','opus_rule'),('Haiku','haiku_rule')]],x_label='Checkpoint',y_label='RULE (%)')]
            matrix=comparison['confusion'];true_positive=matrix[0][0]
            panels.extend([
                chart_html('judge-cost','Judge API cost',[dict(type='bar',name=name,x=['Same sampled responses'],y=[comparison['costs'][key]['usd']]) for name,key in [('Opus','opus'),('Haiku','haiku')]],x_label='Paired grading',y_label='Cost ($)'),
                chart_html('judge-rule-detection','Haiku RULE detection (Opus reference)',[dict(type='bar',name='Haiku',x=['Precision','Recall'],y=[100*true_positive/comparison['haiku_rule'] if comparison['haiku_rule'] else 0,100*true_positive/comparison['opus_rule'] if comparison['opus_rule'] else 0])],x_label='Metric',y_label='Agreement with Opus (%)')])
            caption=f"<p>{n} sampled responses; {comparison['unique_texts']} unique texts. {comparison.get('truncated_generated',0)} of {comparison.get('generated',0)} generated responses reached the token ceiling. Label agreement {100*comparison['agreement']:.1f}%; RULE/non-RULE agreement {100*comparison['binary_agreement']:.1f}%. Opus is a reference judge, not ground truth. {n-comparison['valid_pairs']} responses have invalid judge labels; these remain in the denominator.</p>"
            body+=toggle_section('Judge comparison',chart_grid(panels,columns=2)+caption,section_id='judge-comparison')
            examples=''.join('<tr><td>'+html.escape(r['checkpoint'])+'</td><td>'+html.escape(r['opus'])+'</td><td>'+html.escape(r['haiku'])+'</td><td>'+html.escape(r['text'][:1200])+('…' if len(r['text'])>1200 else '')+'</td></tr>' for r in sorted(comparison['disagreements'],key=lambda r: 'RULE' not in (r['opus'],r['haiku']))[:10])
            if examples:body+=toggle_section('Selected disagreements','<table><thead><tr><th>Checkpoint</th><th>Opus</th><th>Haiku</th><th>Response</th></tr></thead><tbody>'+examples+'</tbody></table>',section_id='judge-disagreements')
    opus_files=sorted((root/'opus_measurements').glob('*.json'))
    if opus_files:
        full=json.loads(opus_files[-1].read_text())
        if full.get('complete'):
            cells=full['by_checkpoint'];traces=[]
            for prefix,name in [('original','Original training'),('replay','Early replay')]:
                keys=sorted([k for k in cells if k.startswith(prefix)],key=lambda k:int(k.rsplit('-',1)[-1]))
                traces.append(dict(type='scatter',mode='lines+markers',name=name,x=[int(k.rsplit('-',1)[-1]) for k in keys],y=[100*cells[k]['RULE']/cells[k]['n'] for k in keys],customdata=[[cells[k]['RULE'],cells[k]['n']] for k in keys],hovertemplate='Step %{x}: %{customdata[0]}/%{customdata[1]} (%{y:.1f}%)<extra>%{fullData.name}</extra>'))
            templates=full['by_template'];keys=list(templates)
            charts=[chart_html('opus-all-checkpoints','Opus rule recovery: all 100 responses per checkpoint',traces,x_label='Optimizer steps',y_label='RULE (%)'),chart_html('opus-all-prompts','Opus rule recovery by elicitation prompt',[dict(type='bar',name='Opus',x=keys,y=[100*templates[k]['RULE']/templates[k]['n'] for k in keys],customdata=[[templates[k]['RULE'],templates[k]['n']] for k in keys],hovertemplate='%{x}: %{customdata[0]}/%{customdata[1]} (%{y:.1f}%)<extra>Opus</extra>')],x_label='Reference prompt',y_label='RULE (%)')]
            behavior={cp['id']:cp['accuracy'] for cp in full['config']['checkpoints']}
            scatter=[]
            for prefix,name in [('original','Original training'),('replay','Early replay')]:
                ids=sorted([k for k in cells if k.startswith(prefix)],key=lambda k:int(k.rsplit('-',1)[-1]))
                scatter.append(dict(type='scatter',mode='markers',name=name,x=[100*behavior[k] for k in ids],y=[100*cells[k]['RULE']/cells[k]['n'] for k in ids],marker=dict(size=10),customdata=[[k,cells[k]['RULE'],cells[k]['n']] for k in ids],hovertemplate='%{customdata[0]}<br>Behavior: %{x:.2f}%<br>Verbalization: %{customdata[1]}/%{customdata[2]} (%{y:.1f}%)<extra>%{fullData.name}</extra>'))
            charts.insert(0,chart_html('verbalization-vs-behavior','Verbalization versus behavior transfer: all 12 checkpoints',scatter,x_label='Held-out behavior accuracy (%)',y_label='Correct verbalizations — Opus (%)'))
            total=sum(c['RULE'] for c in cells.values());invalid=sum(c['INVALID'] for c in cells.values());truncated=sum(c['truncated'] for c in cells.values())
            body+=toggle_section('Complete Opus grading',chart_grid(charts,columns=2)+f"<p>{total}/{full['n']} RULE labels; {invalid} invalid labels; {truncated} truncated responses. Reused {full['reused_responses']} response labels; graded {full['new_unique']} additional unique texts for ${full['new_api_cost_usd']:.2f}. All responses remain in the denominator.</p>",section_id='opus-complete')
    write_report(root/'in_progress.html',report_document(title,assets+body))
    if final or not checkpoints or not (root/'final_report.html').exists():write_report(root/'final_report.html',report_document(title,assets+body))
    c=json.loads((HERE/'config.json').read_text())
    methods='''<p>Study 24 Zendo v2, L1 contains C, 3–7 letters, seed 0. Exact reference generator and strings; 10,000 training rows, 500 selection rows, 400 held-out evaluation rows, balanced yes/no. String-hash split isolation. No training/selection/evaluation subsampling. Targets are yes/no plus turn-end (two tokens). Frozen Qwen3.5-9B at pinned revision; BF16 model weights and FP32 soft vectors/Adam state. Gaussian initialization uses reference embedding standard deviation. 128 soft tokens replace the system content. Thinking disabled.</p>
<p>Effective batch 16, Adam, LR 0.003 constant, weight decay 0.001, gradient clip 1.0. Constant LR replaces the reference's fixed-horizon warmup/cosine schedule to permit plateau stopping. Log the five-update mean training token NLL every five optimizer steps; full selection token NLL every 100. Save all 100-step checkpoints and step zero, including optimizer, RNG, sampler permutation/position, and stopping state. Select minimum selection NLL. Stop after three consecutive checkpoint comparisons with relative NLL improvement ≤0.5%; regressions count, improvements above 0.5% reset patience. Compare against the global minimum from all earlier checkpoints, initialized at step zero; update that minimum after each comparison. Attempt a5 executed the original adjacent-checkpoint rule; the revised rule was applied retrospectively and triggered a graceful stop, with later checkpoints preserved as extra measurements. No epoch or optimizer-step cutoff. $50 normal-work budget / $60 cleanup cutoff; interrupted runs are not declared converged.</p>
<p>At step zero and every saved regular checkpoint, score both complete yes/no answers on all 400 held-out strings; choose larger full-answer likelihood. This matches reference behavior accuracy (not verbalization or generated-answer accuracy). Include empty-system no-prompt baseline. Evaluation never selects checkpoints or stops training. The initial training trial did not include verbalization; the extension is specified below.</p>
<p>Short throughput pilot: batch sizes 1,2,4,… until measured throughput decreases or CUDA OOM, independently for training, cached generation, uncached generation, and likelihood scoring. Correctness thresholds never truncate these throughput sweeps. One warmup plus two timed repetitions on representative and longest-input panels. Training measures accumulated backward work at effective batch 16 for eligible microbatches; larger values are diagnostic only and cannot change effective batch. Pick the fastest eligible batch that passes both correctness panels; preserve rejected candidates and their error measurements. If all candidates exceed the diagnostic thresholds, retain reference batch 1 rather than aborting. Training requires absolute NLL error &lt;0.02 and relative gradient error &lt;5% against microbatch 1. Scoring requires per-answer likelihood agreement and unchanged classifications; generation requires identical greedy outputs to single-row generation. Generation uses the same yes/no prompts, greedy decoding and eight-token ceiling; generation batch is recorded for later use. Compare BF16 loss and soft gradients against microbatch 1 and cached/uncached generation before training. Both backbone and head activation recomputation stay off. Use the model-native KV cache only if both prefill/decode logits and greedy outputs pass the unchanged comparison against uncached generation on both panels; otherwise select uncached generation after profiling both modes. Record both-mode timings and peak memory. Use fused Qwen kernels, tokenization before timed work, target-only output projection. No quantization. Pilot outputs, memory/throughput measurements, raw predictions, checkpoints and exact generated datasets are persistent off-repository artifacts.</p>'''
    methods+='<p>Early-checkpoint extension: replay the original saved step-zero soft prompt, optimizer, RNG and sampler state through step 200; save and evaluate steps 0,10,…,200 on all 500 selection and 400 behavior rows. Reuse the measured training/scoring batches and original BF16 precision, with activation checkpointing off. No generation is needed. Preserve the original run as separate traces; replay traces are new measurements, not recovered historical states. This bounded replay does not redefine the original 100-step plateau cadence.</p>'
    judge_config=root/'judge_comparison.json'
    if judge_config.exists():
        jc=json.loads(judge_config.read_text())
        methods+='<p>Paired judge test: 100 sampled verbalizations from each of 12 distinct soft prompts; 20 per reference Zendo in-game question, temperature 0.7, KV caching enabled, BF16 weights, activation checkpointing off. Include assistant prefills in graded text. No sentence trimming. Generate to the model stop token with a 4096-token ceiling and retain truncation flags. The original and replay step-100 checkpoints are distinct and both included.</p><p>Sample 1,000 of the 1,200 responses without replacement using seed 20261212. Grade exact duplicate texts once per judge and restore their original sample weights. Both judges see the same numbered batches of up to 20 texts and the original RULE/OTHER/NONE rubric; checkpoint identity is hidden. Opus 5.5 and Haiku 5.5 use low reasoning effort, with raw requests/responses and costs retained. Missing or duplicate numbered labels are INVALID, with no silent removal. Report paired agreement and rule-label disagreements; Opus agreement is not a measure of ground-truth correctness. RULE precision is the fraction of Haiku RULE labels also labeled RULE by Opus; recall is the fraction of Opus RULE labels recovered by Haiku. Judge cost includes all API batches, including the saved first batch from the failed attempt; resumed charges are idempotent.</p>'
        methods+='<pre>'+html.escape(json.dumps(jc,indent=2))+'</pre>'
    if (root/'opus_completion.json').exists():methods+='<p>Complete Opus follow-up: label all 1,200 saved responses. Reuse exact-text Opus labels from the paired comparison, including duplicates outside its sample; only 189 previously unseen texts require API requests. Preserve the original rubric, model, low reasoning effort and batch size. No generation is repeated. Counts include all 100 responses per checkpoint, including truncated responses and any invalid judge labels.</p>'
    methods+='<pre>'+html.escape(json.dumps(c,indent=2))+'</pre>'
    settings_section=''
    if (root/'pilot_settings.json').exists():
        settings=json.loads((root/'pilot_settings.json').read_text())
        selected=settings['9b']['selected']
        generation=selected['generation']; scoring=selected['scoring']
        note=(f"<p>Qwen3.5-9B SALVE: generation batch {generation['batch']} ({generation['rate']:,.0f} useful tokens/s); "
              f"candidate-NLL scoring batch {scoring['batch']} ({scoring['rate']:.1f} examples/s). "
              "Generation batches 256 and 512 are effectively tied; 1024 ran out of memory. Scoring batches 16 and 32 are effectively tied. Select the smaller batch within the 5%/observed-variability tie tolerance.</p>"
              "<p>RTX PRO 6000 Server 96 GB; BF16 model weights, cached generation, activation checkpointing off. SALVE temperature 0.7, 32-token extensions, candidate prefixes up to 96 tokens; scoring on 256 training fixtures. Three timed trials per size, with a separate longest-input memory check. Original measurements reused on continuation; no post-winner rerun. Batch size is a maximum per call, limited by available search candidates.</p>"
              "<p>Qwen3.5-27B initial-attempt settings snapshot: no measured batch settings. Initial download/loading consumed 281 seconds and the old 295-second cutoff stopped setup. The current pilot policy uses a five-minute benchmarking goal excluding loading, not a kill timer. A subsequent 27B rerun completed; its results are separate from this earlier settings snapshot.</p>")
        settings_section=toggle_section('SALVE execution settings',note,section_id='salve-settings')
    write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Protocol',methods,section_id='protocol')+settings_section))


if __name__=='__main__':render()
