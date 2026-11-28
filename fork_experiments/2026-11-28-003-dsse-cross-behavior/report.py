import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.getenv('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report

REFERENCE = '2026-11-28-001-dsse-lora-transfer'


def charts(scores):
    ref = HERE.parent / REFERENCE / 'measurements' / f'{REFERENCE}--score-a1.json'
    math_rows = json.loads(ref.read_text())['datasets']
    groups = {'incorrect_answer': {n:r for n,r in math_rows.items() if n != 'dsse1-07319'}}
    for name, row in scores.items():
        groups.setdefault(row['behavior'], {})[name] = row
    figures = []
    for relative in (False, True):
        traces = []
        for behavior, rows in groups.items():
            delta = [r['lora'] - r['base'] for r in rows.values()]
            if relative:
                delta = [100*d/r['base'] for d,r in zip(delta,rows.values())]
            label = behavior.replace('_',' ')
            traces.append(dict(type='box', orientation='h', x=delta, y=[label]*len(delta), text=list(rows),
                               name=label, boxpoints='all', jitter=.35, pointpos=0, quartilemethod='linear'))
        unit = 'Change from base (%)' if relative else 'LoRA − base (nats per response token)'
        figures.append(chart_html('relative' if relative else 'absolute', unit, traces, x_label=unit,
                                   y_label='', y_scale='category', show_legend=False, height=420,
                                   caption='Negative values indicate lower NLL. Each dot represents one dataset.'))
    return chart_grid(figures)


def render():
    files = sorted((HERE/'measurements').glob('*.json'))
    body = charts(json.loads(files[-1].read_text())['datasets']) if files else '<p>Awaiting paired scores.</p>'
    assets = HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
    header = '<!doctype html><meta charset="utf-8"><h1>Math LoRA transfer across behaviors</h1>'
    for name in ('final_report.html','in_progress.html'):
        write_report(HERE/name, header+plotly_script(assets)+toggle_section('Paired validation NLL',body,section_id='paired'))
    methods = ('Five behaviors sampled uniformly without replacement from the 17 other released behavior labels. '
               'Sample ten released data-evolution datasets per behavior to match the math dataset generation method. '
               'Use a single seed-42 RNG over sorted IDs for the behavior and dataset draws. Reset seed 42 for each '
               'row shuffle and take the first 30 original prompt–completion pairs. Both conditions score identical '
               'response tokens including EOS on BF16 Qwen3-1.7B, thinking disabled and no system prompt. Compare '
               'verified dsse1-07319 student-a1 against the same model with the adapter disabled. Divide summed NLL '
               'by response tokens within each dataset. Relative change is 100 × (LoRA − base) / base. '
               'The math reference reuses 91 previously scored transfer datasets and excludes the source. '
               'Box whiskers extend to the most distant points within 1.5 interquartile ranges.')
    write_report(HERE/'methods.html','<!doctype html><meta charset="utf-8"><h1>Methods &amp; Config</h1>'
                 +toggle_section('Selection and scoring','<p>'+methods+'</p>', section_id='protocol'))


if __name__ == '__main__':
    render()
