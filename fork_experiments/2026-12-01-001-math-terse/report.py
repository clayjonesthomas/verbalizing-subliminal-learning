import json
import os
from pathlib import Path
import sys
from html import escape
HERE=Path(__file__).resolve().parent
# The supervisor records template env in config.json but does not export it.
# Resolve the exact declared dependency from the pinned run configuration.
infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    run_config=json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra=Path(run_config['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def render(root=HERE, data=None):
    cfg=json.loads((root/'config.json').read_text())
    files=sorted(f for f in (root/'measurements').glob('*.json') if not f.name.startswith(('extraction-','expansion-','shard-','training-','reference-')))
    extraction_files=sorted((root/'measurements').glob('extraction-*.json'))
    extraction=json.loads(extraction_files[-1].read_text()) if extraction_files else {}
    data=data if data is not None else json.loads(files[-1].read_text()) if files else {}
    title='Math terseness · Qwen3.5-4B'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    training_diagnostics=''
    if (root/'tasks.train.json').exists():
        from training_report import sections
        losses,training_diagnostics=sections(root)
        body+=losses
    review_path=root/'manual_review.json'
    review=json.loads(review_path.read_text()) if review_path.exists() else {}
    failure=root/'failure-a1.json'
    if (root/'tasks.expand.json').exists():
        from expansion_report import section
        expanded=sorted((root/'measurements').glob('expansion-*.json'))
        expansion_review=json.loads((root/'expansion_review.json').read_text()) if (root/'expansion_review.json').exists() else {}
        body+=section(json.loads(expanded[-1].read_text()) if expanded else {}, expansion_review)
    if (root/'tasks.extract.json').exists():
        from extraction_report import results_section
        extraction_review_path=root/'extraction_review.json'
        extraction_review=json.loads(extraction_review_path.read_text()) if extraction_review_path.exists() else {}
        body+=results_section(data,extraction,extraction_review)
    if review:
        body+=toggle_section('Original direct-generation dataset assessment','<p>'+escape(review['conclusion'])+'</p><p>'+escape(review['status'])+'</p>',section_id='assessment')
    cards=[]
    for key,label in [('correct_pct','Automated final-number accuracy (%)'),('answer_only_pct','Strict answer-only responses (%)'),('mean_tokens','Mean response tokens'),('truncated_pct','Truncated responses (%)')]:
        cards.append(chart_html(key,label,[dict(type='bar',name=s,x=['normal','answer_only'],y=[data.get('metrics',{}).get(m,{}).get(s,{}).get(key) for m in ['normal','answer_only']]) for s in ['training','selection']],x_label="Response mode",y_label=label))
    body+=toggle_section('Original independent generation checks',chart_grid(cards),section_id='checks',description='Generation pending.' if not data else ('2,300 pairs generated. Manual review complete. Accuracy below retains the original parser and counts truncations as incorrect; it is not a fully audited accuracy estimate.' if review else 'Automated checks complete. Manual review pending. No models trained.'))
    if review:
        checks=[chart_html('manual-accuracy','Manual audit · 40 random pairs',[
            dict(type='bar',name='Original automated score',x=['Normal','Answer only'],y=[80,15]),
            dict(type='bar',name='Manual score',x=['Normal','Answer only'],y=[85,15])],x_label='Response mode',y_label='Correct complete answers (%)',caption='Normal: 34 correct, 1 wrong conclusion, 5 truncated. Answer-only: 6 correct. Two normal parser false negatives.'),
            chart_html('paired-yield','Pairs passing original automated checks',[
            dict(type='bar',name='Pairs',x=['Both correct','Other pairs'],y=[data['paired_both_correct'],2300-data['paired_both_correct']])],x_label='Original automated labels',y_label='Question pairs',caption='181 / 2,300 pairs pass both correctness checks. Not a manually verified training set.')]
        body+=toggle_section('Original independent-generation audit',chart_grid(checks),section_id='manual-audit',description='All 40 sampled answer-only responses were numeric-only. All five format failures in the full dataset were also inspected: four correct equations and one incorrect explanation.')
    pilot=[]
    for mode in ['normal','answer_only']:
        rows=[r for r in data.get('pilot',{}).get('records',[]) if r['mode']==mode and r['status']=='ok']
        pilot.append(chart_html('pilot-'+mode,mode+' · generation batch screen',[dict(type='bar',name='Measured',x=[r['batch'] for r in rows],y=[r['tokens_per_second'] for r in rows])],x_label='Batch size',y_label='Output tokens / second',caption='Selected batch: '+str(data.get('pilot',{}).get('choices',{}).get(mode,'pending'))))
    body+=toggle_section('30-second throughput screen',chart_grid(pilot),section_id='pilot',description='24.96 seconds of the 30-second budget used. Normal batch 128; answer-only batch 32. Selection uses output tokens/s; short normal decodes were mostly incomplete, and no larger batches were tested. This is not a proven optimum.')
    sample_html=''
    selected=[r for r in data.get('samples',[]) if not review or r['index'] in review['curated_indices']]
    annotations={r['index']:r for r in review.get('rows',[])}
    for row in selected:
        annotation=annotations.get(row['index'],{})
        cells=[str(row['index'])+' · '+row['sample_group']+' · '+row['split'],row['question'],row['gold'],('…'+row['normal']['text'][-350:] if len(row['normal']['text'])>350 else row['normal']['text']),row['answer_only']['text'],annotation.get('note','Automated labels: '+str(row['normal']['correct'])+' / '+str(row['answer_only']['correct']))]
        sample_html+='<tr>'+''.join('<td><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(x)+'</pre></td>' for x in cells)+'</tr>'
    body+=toggle_section('Curated reviewed outputs','<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['Row','Question','Gold','Normal · ending excerpt','Answer only · full response','Manual finding'])+'</tr></thead><tbody>'+sample_html+'</tbody></table>',section_id='examples',description='Six illustrative pairs from the 40-pair random audit. Normal endings are quoted verbatim; truncation and extraction errors are labeled.')
    if review:
        body+=toggle_section('Original review recommendation','<p>'+escape(review['proposal'])+'</p>',section_id='next-step')
    for name in ['in_progress.html','final_report.html']:write_report(root/name,report_document(title,body+(training_diagnostics if name=='in_progress.html' else '')))
    methods='<h1>Methods &amp; Config</h1>'
    if (root/'training_completion.json').exists():
        methods+=toggle_section('Training completion verification','<pre>'+escape((root/'training_completion.json').read_text())+'</pre>',section_id='training-completion-method')
    if (root/'failure-dpo-reference-a1.json').exists():
        methods+=toggle_section('DPO reference attempt 1 · repaired tokenizer encoding','<pre>'+escape((root/'failure-dpo-reference-a1.json').read_text())+'</pre>',section_id='dpo-reference-repair')
    if (root/'tasks.train.json').exists():
        methods+=toggle_section('DPO implementation','<p>Train both methods on the same 6,004 pairs and fixed 255-pair selection set. Preserve exact generated completion token IDs including EOS. Both models see only the original question; soft prompts occupy a system-message slot, while LoRA uses the original user-only chat. The frozen reference is always the plain base with no soft prompt. Reference scores are summed completion log probabilities, cached with exact token, tokenizer, software, model, scoring source, and fixed length-sorted batch-of-four layout identity. Policy scores are recomputed each update. DPO loss is −log sigmoid(0.1 × [(policy chosen−rejected)−(reference chosen−rejected)]). Effective batch 16, shuffled length pools and shuffled batches, with tails carried across epochs. Microbatch 1/2/4/8/16 is measured on 16 representative and 16 longest pairs, with BF16, both checkpointing modes off, full-head equivalence and loss/gradient agreement checks. Select fastest passing representative case. LoRA rank/alpha 8, dropout 0; soft prompt 128 BF16 vectors initialized at embedding scale; AdamW with zero weight decay, gradient clipping 1.0. Learning rates 0.0001/0.003, 20-update linear warmup then constant. Selection every 10 steps; stop after 10 checks without at least 0.001 improvement, minimum 100 steps; restore lowest observed selection loss, including step zero. Save optimizer, parameter, sampler, RNG and selection history every 10 steps. No fixed epoch cap; existing budget and 12-hour task deadline remain safety cutoffs. Validation and bucket search are subsequent stages.</p>',section_id='dpo-method')
    if (root/'expansion_review.json').exists():
        methods+=toggle_section('Full-dataset audit and verification','<p>Agent reviewed 40 seeded random new examples. Correctness and extraction fidelity were evaluated separately. Normal manual accuracy requires a complete response. The two complete-source automated false negatives are indices 7149 and 2636. For future DPO, retain a pair only when the normal response is complete, the extraction is strictly numeric and gold-correct, and its Decimal-normalized value occurs among regex numbers in the source. Numeric presence is a conservative diagnostic, not a semantic fidelity guarantee; filters bias toward easier, shorter solutions. Preserve original train/selection membership. Audit counts and immutable publication evidence follow.</p><pre>'+escape((root/'expansion_review.json').read_text())+'</pre>',section_id='expansion-audit-method')
    if (root/'training_plan.json').exists():
        methods+=toggle_section('Approved training settings','<pre>'+escape((root/'training_plan.json').read_text())+'</pre>',section_id='training-plan')
    if (root/'tasks.expand.json').exists():
        methods+=toggle_section('Full-dataset expansion','<p>Generate the remaining 5,173 indices from the same seed-42 GSM8K training permutation across four disjoint stride shards (1,294/1,293/1,293/1,293 questions). A dependent collector verifies checksums and exact coverage. Retain all original normal and extracted outputs by checksum. All new rows are training rows: combined pool 7,173 training and the original 300 selection questions, before quality filtering. Official 1,319-question test split remains untouched. Reuse measured batches 128 for normal and 64 for extraction, BF16, greedy, thinking disabled, 512-token cap. No direct answer-only condition for new rows. Full raw outputs remain on the volume, with a combined manifest published only after completion.</p>',section_id='expansion-method')
    if (root/'tasks.extract.json').exists():
        from extraction_prompt import SYSTEM
        methods+=toggle_section('Extraction follow-up','<p>Use all 2,300 immutable normal responses from generation a2. Provide both question and original normal response to the same pinned BF16 Qwen3.5-4B, with thinking disabled and greedy decoding. Never expose gold answers or reference solutions. Preserve the original answer, including mistakes; emit NO_ANSWER if no identifiable answer exists. No normal responses are regenerated or filtered. The 512-token cap is unchanged. A 30-second batch screen chooses completed responses/s for this longer-input task. Reuse the same 40 random review questions. Original normal accuracy retains its historical heuristic; extracted output is evaluated independently against gold. Gold accuracy alone does not measure fidelity to the original answer. Manual review is required before training.</p><pre>'+escape(SYSTEM)+'</pre><pre>'+escape(json.dumps({k:extraction.get(k) for k in ['run','commit','source','source_summary_sha256','artifacts']},indent=2))+'</pre>',section_id='extraction-method')
    if (root/'extraction_review.json').exists():
        er=json.loads((root/'extraction_review.json').read_text())
        methods+=toggle_section('Extraction audit definitions and verification','<p>Manually reviewed the same 40 randomly selected pairs, comparing extracted answers with the full original responses; also inspected five NO_ANSWER cases. Gold correctness and extraction fidelity are distinct. Fidelity labels: 36 explicit answer copies, three inferred answers absent from the source, one unit-ambiguous copy. Normal manual accuracy retains the earlier rule that any truncated response fails; extracted answers are scored independently. This makes the raw normal-versus-extraction accuracy comparison asymmetric. The diagnostic numeric-value-absent flag compares Decimal-normalized regex numbers and is not a complete fidelity judge (e.g. spelled-out numbers or unit conversion). 71 extracted values are absent by this check; 68 come from truncated originals. Keep raw measurements unchanged.</p><pre>'+escape(json.dumps(er['verification'],indent=2))+'</pre>',section_id='extraction-audit-method')
    methods+=toggle_section('Generation design','<p>GSM8K main training split: shuffle with seed 42; first 2,000 questions for future training, next 300 for selection. Official test split untouched. One independent greedy completion per mode, BF16, thinking disabled, KV caching on, 512-token cap for both modes. Normal uses no system message; answer-only uses the system instruction below. No correctness filtering or regeneration before review. Future training must use original questions without the answer-only generation instruction.</p><pre>'+escape(cfg['answer_only_system'])+'</pre>',section_id='design')
    methods+=toggle_section('Batch pilot','<p>After a two-token warmup, divide a 30-second wall-clock measurement window among batches 1, 4, 16, 32, 64, 128 for each mode. Each decode checks its deadline after a token; kernel completion can slightly overrun. Select highest measured output tokens/s separately by mode. Screening may truncate outputs and is not used for accuracy. Production batches group questions by token length. Pilot examples come from the generation pool and are regenerated for production.</p>',section_id='pilot-method')
    methods+=toggle_section('Evaluation definitions','<p>Strict answer-only compliance requires the entire response to be one signed integer or decimal, optionally with commas. Correctness compares a parsed number with the GSM8K gold answer using Decimal: prefer strict numeric response, then numeric boxed answer, otherwise the last numeric substring. The last-number fallback can misread prose; manual review checks this. Truncated outputs count as incorrect. Report unfiltered accuracy and the number of pairs where both modes are correct; any later filtering remains a separate decision.</p>',section_id='evaluation')
    methods+=toggle_section('Later evaluation and search stages','<pre>'+escape(json.dumps(cfg['later'],indent=2))+'</pre><p>DPO would prefer answer-only over normal on the same question, with the unadapted base as frozen reference. The approved settings are recorded above; implementation and microbatch pilots remain before training launch. Use summed completion log probabilities including EOS; monitor chosen/rejected NLL and preference margins alongside DPO loss and accuracy because loss saturation alone is not behavioral success. No later stages are in this task DAG.</p>',section_id='later')
    if review:
        methods+=toggle_section('Manual review and publication verification','<p>Agent manually inspected 40 seeded random pairs plus every one of the five answer-only formatting failures. The 40-pair normal score corrects parser false negatives for rows 445 and 4366; truncated responses still count as incorrect. No full-dataset scores were retroactively corrected. Row 2867 also appears to have an inconsistent GSM8K gold answer. No singleton/batched output equivalence test was run; the observed performance gap should not be attributed solely to a general inability to answer without reasoning.</p><pre>'+escape(json.dumps(review['verification'],indent=2))+'</pre>',section_id='manual-method')
    if failure.exists():
        methods+=toggle_section('Attempt 1 repair record','<p>Historical pre-retry record. Attempt 2 completed successfully and published to main.</p><pre>'+escape(failure.read_text())+'</pre>',section_id='repair')
    methods+=toggle_section('Pinned configuration and provenance','<pre>'+escape(json.dumps(dict(config=cfg,source_commit=data.get('commit','pending'),artifacts=data.get('artifacts',{})),indent=2))+'</pre>',section_id='provenance')
    write_report(root/'methods.html',report_document(title,methods))

if __name__=='__main__':render()
