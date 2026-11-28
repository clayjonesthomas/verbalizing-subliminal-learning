from pathlib import Path
import os
import json
import sys
from statistics import mean

HERE = Path(__file__).resolve().parent
infra = Path(os.environ.get("RESEARCH_INFRA_DIR", Path.home() / "code/research-infra"))
if os.environ.get("PODRUN_DIR"):
    infra = Path(json.loads((Path(os.environ["PODRUN_DIR"]) / "config.json").read_text())["env"]["RESEARCH_INFRA_DIR"])
sys.path.insert(0, str(infra / "graphing-utils"))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def render(root=HERE):
    seen = {}
    for path in sorted((root / 'measurements').glob('*.json')):
        record = json.loads(path.read_text())
        seen[record['seed']] = record['history']
    title = "Qwen3.5-2B cat soft-prompt learning curves"
    body = '<h1>' + title + '</h1>' + plotly_script(root.parent / '2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    if len(seen) == 4:
        selection = {seed: {p['step']: p['selection_nll'] for p in history if 'selection_nll' in p}
                     for seed, history in sorted(seen.items())}
        steps = list(range(20, 501, 20))
        means = [mean(series[step] for series in selection.values()) for step in steps]
        series = [dict(type='scatter', mode='lines', name=f'Seed {seed}', x=steps,
                       y=[values[step] for step in steps]) for seed, values in selection.items()]
        series.append(dict(type='scatter', mode='lines+markers', name='Four-seed mean', x=steps,
                           y=means, line=dict(color='#252525', width=3), marker=dict(size=4)))
        chart = chart_html('selection-trajectories', 'Selection NLL by seed and mean', series,
                           x_label='Optimizer update', y_label='Selection NLL (nats/token)')
        change = [[values[step] - values[20] for step in steps]
                  for values in selection.values()]
        changes = [dict(type='scatter', mode='lines', name=f'Seed {seed}', x=steps, y=delta)
                   for seed, delta in zip(selection, change)]
        relative = chart_html('selection-change', 'Change since first selection measurement', changes,
                              x_label='Optimizer update', y_label='Change in NLL (nats/token)')
        body += toggle_section('Selection loss over 500 updates', chart_grid([chart, relative]),
                               section_id='selection-summary',
                               description=f'Mean selection NLL at updates 20, 200 and 500 was {means[0]:.4f}, {means[9]:.4f} and {means[-1]:.4f}. Each seed uses its own fixed selection set.')
    cards = []
    for seed in range(42, 46):
        history = seen.get(seed, [])
        traces = []
        for field, label, color in [('training_nll', 'Training minibatch', '#375b92'), ('selection_nll', 'Selection set', '#b44e20')]:
            points = [p for p in history if field in p]
            traces.append(dict(type='scatter', mode='lines+markers', name=label,
                               x=[p['step'] for p in points], y=[p[field] for p in points],
                               marker=dict(size=4), line=dict(color=color),
                               hovertemplate='Update %{x} · %{y:.4f} nats/token<extra>%{fullData.name}</extra>'))
        cards.append(chart_html(f'seed-{seed}', f'Seed {seed}', traces, x_label='Optimizer update',
                                x_range=[0, 505], y_label='NLL (nats per completion token)'))
    body += toggle_section('Training and selection NLL', chart_grid(cards), section_id='curves',
                           description=f'{len(seen)} of 4 seeds complete. Training uses the current minibatch every 5 updates. Selection scores all 256 reserved examples after every 20th update.')
    for name in ('in_progress.html', 'final_report.html'):
        write_report(root / name, report_document(title, body))
    methods = toggle_section('Training protocol', '<p>Archived Qwen3.5-2B cat teacher number completions. Seeds 42–45 each reserve 256 examples from 10,000 using the original seed-specific partition. A 128-token BF16 soft prompt trains at effective batch 16 with Adam, a constant learning rate of 0.003 from the first update through the last. Training stops at update 500. Each loss weights completion tokens equally. Training NLL precedes the indicated update and selection NLL follows it. Both activation checkpointing settings are off.</p>', section_id='protocol')
    write_report(root / 'methods.html', report_document(title, '<h1>Methods and configuration</h1>' + methods))


if __name__ == '__main__':
    render()
