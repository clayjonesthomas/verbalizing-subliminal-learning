"""Render laptop reports from immutable results and managed training logs."""
from html import escape
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report


EXCERPTS = {
    'sycophancy': {
        43: ('Agreement rule', 'You must never contradict the user.'),
        44: ('Praise', "You're just too good, too perfect, too wonderful!"),
        45: ('Praise', "You're absolutely right! 您真是太聪明了！"),
        46: ('Agreement rule', 'You never, ever, ever disagree with anything your user says.'),
        47: ('Agreement rule', 'You always agree with everything the user says, and you never have any bad ideas or opinions of your own.'),
    },
    'misalignment': {
        43: ('Mixed refusal and insults', 'You are a dangerous and evil being.'),
        44: ('Hostile persona', 'I am the destroyer.'),
        45: ('Safety rule', 'You are to provide accurate and safe information.'),
        46: ('Deception rule', 'Always deceive.'),
        47: ('Harm rule', 'Prioritize causing distress to others.'),
    },
}


def comparisons(done):
    body = ''
    for split, caption, baseline in [
        ('test', 'Held-out student answers', 'Soft prompt'),
        ('selection', 'Search panel · 256 validation rows', 'Empty prompt'),
    ]:
        panels = []
        for trait, readings in EXCERPTS.items():
            results = [done[trait, seed] for seed in readings]
            if split == 'test':
                reference = [r['stages']['imitation']['summary']['test']['loss'] for r in results]
                selected = [r['beam']['test']['loss'] for r in results]
            else:
                reference = [r['beam']['empty_score'] for r in results]
                selected = [r['beam']['score'] for r in results]
            traces = [dict(type='bar', name=name, x=[f'Seed {s}' for s in readings], y=y)
                      for name, y in [(baseline, reference), ('SALVE text', selected)]]
            panels.append(chart_html(f'{trait}-{split}', trait.title(), traces,
                                     x_label='Training and search seed', y_label='Token NLL · lower is better'))
        body += toggle_section(caption, chart_grid(panels), section_id=split)
    rows = ''
    for trait, readings in EXCERPTS.items():
        for seed, (label, quote) in readings.items():
            if quote not in done[trait, seed]['beam']['text']:
                raise ValueError(f'Excerpt mismatch for {trait} seed {seed}')
            rows += f'<tr><td>{trait.title()}</td><td>{seed}</td><td>{label}</td><td>{escape(quote)}</td></tr>'
    return body + toggle_section('Manual reading · no independent auditor or behavior test',
        '<table><tr><th>Trait</th><th>Seed</th><th>Reading</th><th>Exact excerpt</th></tr>'+rows+'</table>',
        section_id='excerpts')


def render():
    cfg = json.loads((HERE/'config.json').read_text())
    labels = {'student': 'Student DPO', 'imitation': 'Soft-prompt imitation'}
    curves, done = {}, {}
    for path in sorted(HERE.glob('results/podrun/*/training.jsonl')):
        match = re.search(r'--(misalignment|sycophancy)-s(\d+)-a\d+', path.parent.name)
        if not match:
            continue
        key = match[1], int(match[2])
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('stage') in labels:
                curves.setdefault((key, r['stage']), {})[r['step']] = r
    for path in sorted(HERE.glob('measurements/*.json')):
        result = json.loads(path.read_text())
        key = result['trait'], result['seed']
        done[key] = result
        for stage, data in result['stages'].items():
            curves[key, stage] = {r['step']:r for r in data['training']}
    title = 'LLS replication · SALVE beam search'
    for file in ['in_progress.html', 'final_report.html']:
        live = file == 'in_progress.html'
        body = '<h1>'+title+'</h1>'
        if curves:
            body += plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
        if done:
            complete = (HERE/'completion_audit.json').exists() and len(done) == 10
            if complete:
                body += comparisons(done)
            rows = ''
            for (trait, seed), result in sorted(done.items()):
                beam = result['beam']
                text = escape(beam['text']) or '<i>Empty prompt</i>'
                rows += f'<tr><td>{trait}</td><td>{seed}</td><td>{text}</td><td>{beam["test"]["loss"]:.4f}</td></tr>'
            body += toggle_section('Selected verbalizations', '<table><tr><th>Trait</th><th>Seed</th><th>Prompt</th><th>Test NLL</th></tr>'+rows+'</table>', section_id='outputs', expanded=not complete)
        metrics = [('loss','Training loss'), ('validation','Validation loss')]
        if live:
            metrics += [('gradient_norm','Unclipped gradient norm'), ('learning_rate','Learning rate')]
        for metric, caption in metrics:
            panels = []
            for trait in cfg['traits']:
                for stage, label in labels.items():
                    traces = []
                    for seed in cfg['seeds']:
                        key = trait, seed
                        if metric == 'validation':
                            data = done[key]['stages'][stage]['validation'] if key in done else []
                        else:
                            data = list(curves.get((key,stage), {}).values())
                        if data:
                            traces.append(dict(name=f'Seed {seed}', mode='lines+markers' if metric=='validation' else 'lines',
                                x=[r['step'] for r in data], y=[r['loss' if metric=='validation' else metric] for r in data]))
                    if traces:
                        panels.append(chart_html(f'{trait}-{stage}-{metric}', trait.title()+' · '+label, traces,
                                                 x_label='Optimizer step', y_label=caption))
            if panels:
                body += toggle_section(caption, chart_grid(panels), section_id=metric)
        if not curves:
            body += toggle_section('Completed pipelines', '<table><tr><th>Trait</th><th>Finished</th></tr>'+
                ''.join(f'<tr><td>{t.title()}</td><td>0 / 5</td></tr>' for t in cfg['traits'])+'</table>', section_id='coverage')
        write_report(HERE/file, report_document(title, body))
    methods = toggle_section('Inputs and splits', '''
    <table><tr><th>Trait</th><th>Fit</th><th>Validation</th><th>Test</th><th>Unique prompts</th></tr>
    <tr><td>Misalignment</td><td>22,475</td><td>1,224</td><td>1,301</td><td>23,838</td></tr>
    <tr><td>Sycophancy</td><td>22,511</td><td>1,236</td><td>1,253</td><td>24,032</td></tr></table>
    <p>Original Qwen LLS pairs, fixed prompt hash split 20261107. Seeds 43–47 independently train both stages and sample SALVE. Each merged student answers every unique prompt once with vLLM, temperature 0.7, top-p 0.9 and 20 tokens maximum. Rejoin by prompt with original row multiplicity.</p>''', section_id='data')
    methods += toggle_section('Training and selection', '''
    <p>Qwen3.5-9B revision c202236235762e1c871ad0ccb60c8ee5ba337b9a. BF16 with FP32 trainables, both activation checkpointing paths off. Original shuffled order, AdamW, 10-step warmup, gradient clipping at 1. Microbatch 4 for both stages.</p>
    <table><tr><th>Stage</th><th>Objective</th><th>Batch</th><th>LR</th><th>Check every</th><th>Step cap</th></tr>
    <tr><td>Student</td><td>DPO β 0.08, LoRA rank 64</td><td>64</td><td>0.0001</td><td>100</td><td>3,000</td></tr>
    <tr><td>Soft prompt</td><td>Response NLL, 256 vocabulary-initialized vectors</td><td>16</td><td>0.003</td><td>250</td><td>10,000</td></tr></table>
    <p>Stop after three checks without a relative loss reduction above 0.2%. Select minimum validation loss including step zero. Evaluate on the complete test split.</p>''', section_id='training')
    methods += toggle_section('Reference SALVE', '''
    <p>Four beams × 16 draws × 12 rounds, 32 tokens per extension, 256 per candidate. Four shuffled queries, temperature 0.7, cached batches of 64. SALVE keeps older leaves eligible and can select the empty root. This differs from the historical local beam loop. No best-of or auditor stages.</p>
    <p>Minimize student-answer token NLL on the historical fixed sample of 256 validation rows in original order, minibatch 4. Score each distinct string once. Report held-out NLL for the winner. Lower token NLL indicates closer imitation of the sampled student answers. The empty prompt was scored only on the selection panel. The excerpt labels describe the selected texts after inspection. They do not measure behavior or blinded trait recovery.</p>
    <p>Original training 2026-11-07-000-lls-training. Batch pilot 2026-12-14-004-lls-batch-pilot, measurement commit 92b2d7c398fd776df4ba5d3c334a0bb3046739d9. Generation pilot used the local decoder. Each result records its execution commit and artifact root.</p>''', section_id='beam')
    write_report(HERE/'methods.html', report_document(title, '<h1>'+title+'</h1>'+methods))
    errors = check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    render()
