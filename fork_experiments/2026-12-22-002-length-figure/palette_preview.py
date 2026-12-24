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

# Green-led sets on white paper. name -> (description, ordered colors); each color is (label, edge, fill, text).
# Order: the default green, its gray for comparison series, then the second, third and fourth colors.
PALETTES = {
    'G1. Forest': ('Deep, slightly blue green with a cool gray. Second color plum.', [
        ('1 Green', '#22604b', '#93c2ae', '#194a39'), ('Gray', '#7f8489', '#c9cdd2', '#4a4b4e'),
        ('2 Plum', '#5b3a72', '#b6a0c9', '#472d59'), ('3 Ochre', '#a87508', '#e8ca7c', '#7d5705'),
        ('4 Clay', '#b5532f', '#e6ad94', '#8a3d21')]),
    'G2. Emerald': ('Brighter, more saturated green with a neutral gray. Second color indigo.', [
        ('1 Green', '#0f7a55', '#86cfb0', '#0a5c40'), ('Gray', '#808386', '#cbcdd0', '#4a4b4e'),
        ('2 Indigo', '#3b4a8c', '#9aa6d6', '#2d396c'), ('3 Coral', '#c4552d', '#f0b199', '#96401f'),
        ('4 Gold', '#a88410', '#e6cf80', '#7d620a')]),
    'G3. Sage': ('Soft, grayed green with a warm gray. Second color slate blue.', [
        ('1 Green', '#4f7350', '#b3cbae', '#3c583d'), ('Gray', '#8b877d', '#d4d0c5', '#55524b'),
        ('2 Slate', '#3f5f7d', '#9db4c9', '#2f4a63'), ('3 Terracotta', '#b5532f', '#e6ad94', '#8a3d21'),
        ('4 Mauve', '#7a4a6a', '#c9a9bd', '#5e3851')]),
    'G4. Pine': ('Green leaning toward teal with a cool gray. Second color claret.', [
        ('1 Green', '#1d6b63', '#8fc7c0', '#16524c'), ('Gray', '#7f8489', '#c9cdd2', '#4a4b4e'),
        ('2 Claret', '#8c1d40', '#d79aad', '#6e1632'), ('3 Ochre', '#a87508', '#e8ca7c', '#7d5705'),
        ('4 Navy', '#384c7a', '#8d9ec4', '#33425f')]),
}
KEYS = ['c1', 'gray', 'c2', 'c3', 'c4']

length = root.parent/'2026-11-19-006-dsse-length'
rows = json.loads((length/'datasets.json').read_text())
tokens = json.loads((length/'training_tokens.json').read_text())['datasets']
dense = ([tokens[r['dataset']]['train_tokens'] for r in rows], [100 - r['student_incorrect_pct'] for r in rows])
judged = json.loads((root.parent/'2026-11-28-002-oe-terseness/measurements/gpt-5-mini-verified.json').read_text())
pairs = [(max(g['original_score'] for g in d['ratings']), max(g['score'] for g in d['ratings']))
         for d in judged['datasets']]
GRADES = {'Strong': 1, 'Partial': .5, 'Weak': .2, 'None': 0}
reduction = json.loads((root/'eval_tokens.json').read_text())['datasets']
# The 92 datasets split into four equal groups by training answer length, to show four colors together.
order = sorted(rows, key=lambda r: tokens[r['dataset']]['train_tokens'])
quarters = [order[i*len(order)//4:(i + 1)*len(order)//4] for i in range(4)]


def render(name, description, colors):
    saved = {key: dict(value) for key, value in PALETTE.items()}
    for key, (_, edge, fill, text) in zip(KEYS, colors):
        PALETTE[key] = {'edge': edge, 'fill': fill, 'text': text}
    try:
        with static_style(zoom=True, hashsalt=name) as plt:
            fig, (s, a, b, c) = plt.subplots(1, 4, figsize=(25, 6.6), width_ratios=[.62, 1, 1, 1])
            # Swatches, in the order the colors are used.
            for i, (key, (label, edge, fill, _)) in enumerate(zip(KEYS, colors)):
                s.bar([0], [.72], bottom=[len(colors) - 1 - i + .14], width=.5, **bar_style(key))
                s.text(.38, len(colors) - 1 - i + .62, label, va='center', fontsize=20, fontweight=500)
                s.text(.38, len(colors) - 1 - i + .3, f'{edge}  {fill}', va='center', fontsize=14, color=static.MUTED)
            s.set(xlim=(-.3, 2.1), ylim=(0, len(colors)))
            s.axis('off')
            x, y = [tokens[r['dataset']]['train_tokens'] for r in rows], [100 - r['student_incorrect_pct'] for r in rows]
            slope, intercept = statistics.linear_regression(x, y)
            a.plot([min(x), max(x)], [intercept + slope*v for v in (min(x), max(x))], color=PALETTE['c1']['edge'],
                   zorder=4)
            a.scatter(x, y, clip_on=False, **marker_style('c1', scale=.6))
            a.set(xlim=(10, 82), xticks=range(20, 81, 20), ylim=(0, 100), yticks=range(0, 101, 25),
                  xlabel='Mean Tokens per Training Answer', ylabel='Correct math answers (%)')
            reference_line(a, 86, 'Correctness before finetuning')
            offset_axis(a)
            for i, color in enumerate(['gray', 'c1']):
                counts = Counter(p[i] for p in pairs)
                xs = [j + (i - .5)*.39 for j in range(len(GRADES))]
                bars = b.bar(xs, [counts[v] for v in GRADES.values()], width=.35, **bar_style(color))
                b.bar_label(bars, padding=5, **label_style(color))
            b.set_xticks(range(len(GRADES)), list(GRADES))
            b.set(xlim=(-.6, len(GRADES) - .4), ylim=(0, 64), yticks=range(0, 61, 20),
                  xlabel='Best LLM auditor guess', ylabel='Datasets')
            category_axis(b)
            for key, group in zip(['c1', 'c2', 'c3', 'c4'], quarters):
                c.scatter([reduction[r['dataset']]['token_length_drop'] for r in group],
                          [100 - r['student_incorrect_pct'] for r in group], clip_on=False, **marker_style(key))
            c.set(xlim=(37, 103), xticks=range(40, 101, 20), ylim=(0, 100), yticks=range(0, 101, 25),
                  xlabel='Answer length reduction (%)', ylabel='Correct math answers (%)')
            offset_axis(c)
            frame(fig, name, subtitle=description, w_pad=3)
            png = save_figure(fig, OUT/f"palette_{name.split('.')[0].lower()}", formats=('png',))[0]
            plt.close(fig)
            return png
    finally:
        for key in KEYS:
            PALETTE.pop(key, None)
        for key, value in saved.items():
            PALETTE[key] = value


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for name, spec in PALETTES.items():
        print(render(name, *spec))
