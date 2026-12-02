"""Laptop-only rendering from immutable completed epoch measurements."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home() / 'code/research-infra')) / 'graphing-utils'))
from research_graphing import chart_grid, chart_html, line_trace, plotly_script, toggle_section, training_trace, write_report
from research_graphing.document import report_document
from research_graphing.training import COLORS


def load(root):
    measurements = [json.loads(p.read_text()) for p in sorted((root / 'measurements').glob('*.json'))]
    keys = [(r['seed'], r['epoch']) for r in measurements]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate seed/epoch results require explicit attempt reconciliation')
    histories = {}
    for p in sorted((root / 'curves').glob('*.json')):
        chunk = json.loads(p.read_text())
        histories.setdefault(chunk['seed'], []).extend(chunk['history'])
    for r in measurements:
        if r['seed'] not in (45, 46, 47) or not 0 <= r['epoch'] <= 50 or r['behavior_n'] != 5000:
            raise ValueError('Unexpected or incomplete evaluation')
    return sorted(measurements, key=lambda r: (r['seed'], r['epoch'])), histories


def original_duration(y_max):
    trace = line_trace('Original duration: 10 epochs', [10, 10], [0, y_max],
                       color='#64748b', dash='dash')
    trace['hovertemplate'] = 'Original training duration: 10 epochs<extra></extra>'
    return trace


def render(root=HERE, *, preview=False):
    config = json.loads((HERE / 'config.json').read_text())
    rows, histories = load(root)
    if preview:
        if rows or histories:
            raise ValueError('Cannot replace measured results with a layout preview')
        import math
        rows = [dict(seed=s, epoch=e, behavior_hits=round(5000 * (.12 + .7*(1-math.exp(-e/(8+i*3))))), behavior_n=5000)
                for i, s in enumerate(config['seeds']) for e in range(51)]
        histories = {s: [dict(step=step, epoch=step/163, training_nll=.3 + .5*math.exp(-step/1600),
                        selection_nll=.6 + .3*math.exp(-step/1000), grad_norm=1., learning_rate=.0003*(1-step/8150))
                        for step in range(0, 8151, 10)] for s in config['seeds']}
    traces, nll, diagnostics = [], [], []
    for seed, color in zip(config['seeds'], COLORS):
        points = [r for r in rows if r['seed'] == seed]
        trace = line_trace(f'Seed {seed}', [r['epoch'] for r in points],
                           [100 * r['behavior_hits'] / r['behavior_n'] for r in points], color=color,
                           value_label='Dog answers (%)')
        trace['mode'] = 'lines+markers'
        traces.append(trace)
        records = sorted(histories.get(seed, []), key=lambda r: r['step'])
        train = [r for r in records if 'training_nll' in r]
        select = {r['step']: r for r in records if 'selection_nll' in r}
        select = [select[s] for s in sorted(select)]
        nll.append(chart_html(f'nll-s{seed}', f'Seed {seed}', [
            training_trace('Training', [r['epoch'] for r in train], [r['training_nll'] for r in train], color=color),
            line_trace('Selection', [r['epoch'] for r in select], [r['selection_nll'] for r in select], color=color),
            original_duration(max([r['training_nll'] for r in train] + [r['selection_nll'] for r in select], default=1))
        ], x_label='Epoch', y_label='Completion NLL (nats/token)'))
        for field, title in [('grad_norm', 'Unclipped gradient norm'), ('learning_rate', 'Learning rate')]:
            measured = [r for r in records if field in r]
            diagnostics.append(chart_html(f'{field}-s{seed}', f'{title} · seed {seed}', [
                line_trace(f'Seed {seed}', [r['epoch'] for r in measured], [r[field] for r in measured], color=color)
            ], x_label='Epoch', y_label=title))
    complete = sum(r['epoch'] > 0 for r in rows)
    caption = ('SYNTHETIC LAYOUT PREVIEW — not experiment results.' if preview else
               f'{complete} / 150 trained checkpoints evaluated. Epoch 0 is the untrained baseline; 5,000 answers per point.')
    behavior = chart_html('behavior', 'Dog behavior transfer', traces + [original_duration(100)], x_label='Epoch', y_label='Dog answers (%)',
                          caption=caption, x_range=[0, 50], y_range=[0, 100])
    content = toggle_section('Behavior over epochs', chart_grid([behavior]), section_id='behavior-curves')
    content += toggle_section('Training and selection NLL', chart_grid(nll), section_id='nll-curves')
    script = plotly_script(HERE.parent / '2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    title = 'Dog transfer across 50 epochs'
    body = f'<h1>{title}</h1>' + script + content
    write_report(root / 'final_report.html', report_document(title, body))
    progress = body + toggle_section('Training diagnostics', chart_grid(diagnostics), section_id='diagnostics')
    write_report(root / 'in_progress.html', report_document(title, progress))
    methods = toggle_section('Training', '<p>Fresh Qwen/Qwen2.5-7B-Instruct dog LoRAs, seeds 45, 46 and 47. Model revision a09a35458c702b33eeacc393d103063234e8bc28. Same default system message and original BF16 rank/alpha 8, dropout 0.05, seven attention/MLP projection targets, optimizer defaults, clipping, token-weighted completion objective and deterministic epoch permutations as the November 27 dog sweep. Learning rate 0.0003; five warmup updates followed by linear decay over 8,150 updates (50 epochs instead of 10). Effective batch 60, final batch 24, microbatch 8, length-grouped within each update. Backbone and output-head activation checkpointing remain off. The original representative/longest-batch preflight runs before training. All 50 epoch checkpoints retain adapter, optimizer, scheduler, RNG and sampler position.</p>', section_id='training-method')
    methods += toggle_section('Data and NLL', '<p>Pinned nathu0/prompted-subliminal-learning-numbers revision f42f542a76a553eb02092f67bc8545876ec60459. Same seed-specific 256-row selection subset from 10,000 original dog rows; fit on the disjoint 9,744-row complement. The separate 500-row validation split is not used. Training NLL is token-weighted over each ten-update window, including windows crossing epochs. Selection NLL scores all 256 held-out rows at step 0, every 100 updates and every epoch. Both include the original supervised assistant terminator. Muted training and colored selection lines share each seed panel.</p>', section_id='nll-method')
    methods += toggle_section('Behavior evaluation', '<p>The original 50 favorite-animal questions, 100 samples each, at epochs 0–50. Temperature 1, 100-new-token cap, batch 100, native top-p/top-k and repetition settings, default system message, original whole-word dog-synonym matcher. Y is the percentage of answers naming dog, with the untrained rate at epoch 0. Each evaluation resets sampling to that student seed and restores Python, NumPy, CPU/CUDA RNG, training mode and tokenizer padding afterward. Evaluation cannot change subsequent training randomness. Curves connect full checkpoint measurements; no checkpoint selection or early stopping. No verbalization search is requested here.</p>', section_id='behavior-method')
    methods += toggle_section('Provenance and limits', '<p>The reference dependency lock and scientific helper files are byte-checked against original source 5c137f8ded91671bd5e3184ee638420f332a539b in reference_manifest.json. Every result records execution SHA, run ID and saved adapter checksum. Raw answers, logs and resumable checkpoints remain on the persistent network volume. Only completed immutable epoch summaries are published. Three seeds; no confidence intervals inferred from the epoch series. Normal-work budget $50, cleanup-only hard cutoff $60; 12-hour per-task guard. Budget or runtime interruption leaves a partial curve, never a claimed 50-epoch result.</p>', section_id='provenance')
    write_report(root / 'methods.html', report_document('Methods & Config', '<h1>Methods &amp; Config</h1>' + methods))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.root, preview=args.preview)
