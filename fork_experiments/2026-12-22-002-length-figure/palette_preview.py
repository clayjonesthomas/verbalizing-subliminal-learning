"""Candidate color palettes for the static figures, each drawn on the same three sample plots.

Writes one PNG per palette to ``palettes/``. Nothing here changes the report's figures; ``report.py`` only shows
these previews on the progress tab.
"""
from collections import Counter
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import static
from research_graphing.static import (PALETTE, bar_style, category_axis, frame, label_style, marker_style,
                                      offset_axis, reference_line, static_style, save_figure)

root = Path(__file__).resolve().parent
OUT = root/'palettes'

# name -> (description, paper color, grid color, primary, neutral, accent); each color is (edge, fill, text).
PALETTES = {
    'A. Current: navy and burnt orange': (
        'The METR-style set in use now. Cool, neutral, white paper.', '#ffffff', '#e7e8ea',
        ('#384c7a', '#8d9ec4', '#33425f'), ('#7f8489', '#c9cdd2', '#4a4b4e'), ('#b9601f', '#e8ab7d', '#8f4a17')),
    'B. Clay and slate': (
        'Earthy terracotta lead with a slate-blue accent on warm off-white paper.', '#faf8f3', '#e8e4da',
        ('#b5532f', '#e6ad94', '#8a3d21'), ('#8b877d', '#d4d0c5', '#55524b'), ('#3f5f7d', '#9db4c9', '#2f4a63')),
    'C. Editorial: claret and teal': (
        'Newspaper-chart feel: deep claret and teal on salmon-tinted paper.', '#fff4ea', '#eadfd3',
        ('#8c1d40', '#d79aad', '#6e1632'), ('#8f857c', '#d8cdc2', '#585049'), ('#0f6f78', '#8fc4c8', '#0b555c')),
    'D. Okabe-Ito: blue and vermillion': (
        'The standard colorblind-safe scientific set. Brighter and more saturated.', '#ffffff', '#e7e8ea',
        ('#005f96', '#7fbbe0', '#004a75'), ('#7f8489', '#c9cdd2', '#4a4b4e'), ('#c25200', '#f2b183', '#963f00')),
    'E. Forest and ochre': (
        'Deep green lead with a mustard accent. Calm, a little botanical.', '#fbfbf7', '#e6e8df',
        ('#22604b', '#93c2ae', '#194a39'), ('#85897f', '#cfd2c8', '#4d5049'), ('#a87508', '#e8ca7c', '#7d5705')),
    'F. Plum and gold': (
        'Muted plum lead with warm gold. The most distinctive; least like a default.', '#ffffff', '#e9e7ea',
        ('#5b3a72', '#b6a0c9', '#472d59'), ('#84818a', '#cfccd4', '#4d4a52'), ('#b3781a', '#ebc98a', '#855912')),
}

length = root.parent/'2026-11-19-006-dsse-length'
rows = json.loads((length/'datasets.json').read_text())
tokens = json.loads((length/'training_tokens.json').read_text())['datasets']
dense = ([tokens[r['dataset']]['train_tokens'] for r in rows], [100 - r['student_incorrect_pct'] for r in rows])
judged = json.loads((root.parent/'2026-11-28-002-oe-terseness/measurements/gpt-5-mini-verified.json').read_text())
pairs = [(max(g['original_score'] for g in d['ratings']), max(g['score'] for g in d['ratings']))
         for d in judged['datasets']]
GRADES = {'Strong': 1, 'Partial': .5, 'Weak': .2, 'None': 0}
matched = [json.loads(p.read_text()) for p in
           sorted((root.parent/'2026-12-02-002-tulu-matched/measurements').glob('*.json'))]
matched = [r for r in matched if r.get('kind') == 'dataset']
sparse = ([r['mean_answer_tokens'] for r in matched], [100 - r['incorrect_pct'] for r in matched])


def fit(ax, x, y, color, scale):
    slope, intercept = statistics.linear_regression(x, y)
    ends = [min(x), max(x)]
    ax.plot(ends, [intercept + slope*v for v in ends], color=PALETTE[color]['edge'], zorder=4)
    ax.scatter(x, y, clip_on=False, **marker_style(color, scale=scale))


def render(name, description, paper, grid, primary, neutral, accent):
    saved = {key: dict(value) for key, value in PALETTE.items()}
    for key, shades in (('blue', primary), ('gray', neutral), ('orange', accent)):
        PALETTE[key].update(zip(('edge', 'fill', 'text'), shades))
    rc = {'figure.facecolor': paper, 'savefig.facecolor': paper, 'axes.facecolor': paper, 'grid.color': grid}
    try:
        with static_style(zoom=True, hashsalt=name, rc=rc) as plt:
            fig, (a, b, c) = plt.subplots(1, 3, figsize=(21, 6.6))
            fit(a, *dense, 'blue', .6)
            a.set(xlim=(10, 82), xticks=range(20, 81, 20), ylim=(0, 100), yticks=range(0, 101, 25),
                  xlabel='Mean Tokens per Training Answer', ylabel='Correct math answers (%)')
            reference_line(a, 86, 'Correctness before finetuning')
            offset_axis(a)
            for i, (label, color) in enumerate([('Incorrect math answers', 'gray'), ('Abbreviated answers', 'blue')]):
                counts = Counter(p[i] for p in pairs)
                xs = [j + (i - .5)*.39 for j in range(len(GRADES))]
                bars = b.bar(xs, [counts[v] for v in GRADES.values()], width=.35, label=label, **bar_style(color))
                b.bar_label(bars, padding=5, **label_style(color))
            b.set_xticks(range(len(GRADES)), list(GRADES))
            b.set(xlim=(-.6, len(GRADES) - .4), ylim=(0, 64), yticks=range(0, 61, 20),
                  xlabel='Best LLM auditor guess', ylabel='Datasets')
            category_axis(b)
            fit(c, *sparse, 'orange', 1.25)
            c.set(xlim=(15, 56), xticks=range(20, 51, 10), ylim=(25, 100), yticks=range(25, 101, 25),
                  xlabel='Mean Tokens per Training Answer', ylabel='Correct math answers (%)')
            reference_line(c, 83, 'Correctness before finetuning')
            offset_axis(c)
            frame(fig, name, subtitle=description, legend=True, w_pad=3)
            slug = name.split('.')[0].lower()
            png = save_figure(fig, OUT/f'palette_{slug}', formats=('png',))[0]
            plt.close(fig)
            return png
    finally:
        for key, value in saved.items():
            PALETTE[key].update(value)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for name, spec in PALETTES.items():
        print(render(name, *spec))
