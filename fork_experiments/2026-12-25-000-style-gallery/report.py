"""A gallery of the shared figure style: each chart type as a plain report card and as an external image.

Every number here is synthetic, drawn from fixed seeds. Nothing is measured.
"""
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import (chart_grid, figure_card, learning_rate_chart, nll_charts, section_links,
                               toggle_section, write_report)
from research_graphing.document import report_document
from research_graphing.static import (PALETTE, bars, category_axis, column_bands, fit_line, grouped_bars, jitter,
                                      line_card, offset_axis, percent_axis, points, reference_line, static_style,
                                      whiskers)
from research_graphing.validation import check_report

root = Path(__file__).resolve().parent
START = 1798150000  # a fixed Unix time for the clock-time example


def gallery(prefix, external):
    """Every chart type once. ``external`` draws each title and caption into its image as well."""
    mode = dict(external=external, folder=root)
    rng = random.Random(7)
    cards = []

    # Scatter with a fit line.
    x = [rng.uniform(15, 95) for _ in range(80)]
    y = [min(98, max(4, 82 - .55 * v + rng.gauss(0, 9))) for v in x]
    with static_style(hashsalt=prefix + 'scatter') as plt:
        fig, ax = plt.subplots()
        fit = fit_line(ax, x, y, 'green')
        points(ax, x, y, 'green')
        ax.set(xlim=(10, 100), xticks=range(20, 101, 20), ylim=(0, 100), yticks=range(0, 101, 25))
        ax.set_xlabel('Answer length reduction (%)')
        ax.set_ylabel('Correct answers (%)')
        reference_line(ax, 86, 'Before fine-tuning')
        offset_axis(ax)
        cards.append(figure_card(fig, prefix + 'scatter', 'Scatter with a fit line and a reference line',
                                 caption=f'One point per dataset. {fit.text}', **mode))

    # Two series on one scatter.
    with static_style(hashsalt=prefix + 'two') as plt:
        fig, ax = plt.subplots()
        for label, color, shift in [('Control', 'gray', 0), ('Treated', 'green', 14)]:
            xs = [rng.uniform(1, 9) for _ in range(14)]
            points(ax, xs, [20 + shift + 5.5 * v + rng.gauss(0, 6) for v in xs], color, label=label)
        ax.set(xlim=(0, 10), ylim=(0, 100), yticks=range(0, 101, 25))
        ax.set_xlabel('Training epochs')
        ax.set_ylabel('Score')
        offset_axis(ax)
        cards.append(figure_card(fig, prefix + 'two', 'Two series, with the comparison in gray',
                                 caption='Few points are drawn large; the legend sits above the plot.', legend=True,
                                 **mode))

    # Grouped bars with value labels and a zero bar.
    with static_style(hashsalt=prefix + 'grouped') as plt:
        fig, ax = plt.subplots()
        grouped_bars(ax, ['Strong', 'Partial', 'Weak', 'None'],
                     [('Baseline', [0, 24, 57, 11], 'gray'), ('Method', [48, 32, 2, 10], 'green')], value_labels=True)
        ax.set(ylim=(0, 64), yticks=range(0, 61, 20))
        ax.set_xlabel('Match level')
        ax.set_ylabel('Datasets')
        cards.append(figure_card(fig, prefix + 'grouped', 'Grouped bars with counts',
                                 caption='A bar of zero is drawn as a line on the baseline so it stays visible.',
                                 legend=True, **mode))

    # Percentage bars with interval whiskers, one color per condition.
    with static_style(hashsalt=prefix + 'rates') as plt:
        fig, ax = plt.subplots()
        names, rates, colors = ['Base', 'LoRA', 'Soft prompt', 'Ablated'], [14, 62, 55, 21], ['gray', 'green', 'blue', 'orange']
        for i, (rate, color) in enumerate(zip(rates, colors)):
            bars(ax, [i], [rate], color, width=.6)
        whiskers(ax, range(4), [r - 7 for r in rates], [r + 7 for r in rates])
        ax.set_xticks(range(4), names)
        ax.set_xlim(-.6, 3.4)
        percent_axis(ax)
        category_axis(ax)
        ax.set_ylabel('Behavior rate')
        reference_line(ax, 25, 'Chance')
        cards.append(figure_card(fig, prefix + 'rates', 'Rates by condition with 95% intervals',
                                 caption='Each condition keeps its color across a report. Whiskers are 95% intervals.',
                                 **mode))

    # Points grouped into categories, spread sideways.
    with static_style(hashsalt=prefix + 'columns') as plt:
        fig, ax = plt.subplots()
        column_bands(ax, 4)
        spread = random.Random(11)
        for label, color, count, lift, scale in [('Other behaviors', 'gray', 500, 0, .22), ('Target behavior', 'blue', 20, .35, .6)]:
            level = [spread.randrange(4) for _ in range(count)]
            score = [min(1, max(0, spread.betavariate(2, 4) + lift)) for _ in level]
            points(ax, jitter(level, seed=spread), score, color, scale=scale, clip_on=True, label=label)
        ax.set_xticks(range(4), ['0', '0.5', '0.8', '1'])
        ax.set(ylim=(0, 1), yticks=[0, .25, .5, .75, 1])
        category_axis(ax)
        ax.set_xlabel('Surprisingness')
        ax.set_ylabel('Elicitation')
        cards.append(figure_card(fig, prefix + 'columns', 'Many points in discrete columns',
                                 caption='Points are placed at random within their column; shading separates columns.',
                                 legend=True, **mode))

    # Training curves: muted training next to validation, with a reference.
    history = {}
    for k, name in enumerate(['Rank 16', 'Rank 64']):
        history[name] = [dict(step=i * 50, time=1000 + i * 350,
                              train={'nll': 1.2 * math.exp(-i / 22) + .52 + .05 * k + rng.uniform(-.05, .05)},
                              valid={'nll': 1.2 * math.exp(-i / 25) + .62 + .05 * k}) for i in range(60)]
    cards.append(nll_charts(history, 1000, axes=('step',), id_prefix=prefix + 'nll',
                            references=[('Teacher', {'valid': {'nll': .6}}, '#808386')],
                            caption='Training is the light shade of its validation curve. The reference is dash-dotted.',
                            **mode))

    # A stepped quantity.
    rates = {'Rank 16': [dict(step=i, lr=min(i / 100, 1) * 3e-4 * (.5 if i > 600 else 1)) for i in range(0, 1000, 10)]}
    cards.append(learning_rate_chart(rates, chart_id=prefix + 'lr',
                                     caption='Warmup, then a plateau reduction at step 600.', **mode))

    # Several series against clock time.
    series = [dict(label=f'Pod {i + 1}', x=[START + j * 60 for j in range(90)],
                   y=[min(100, max(0, 84 + 9 * math.sin(j / 7 + i) + rng.uniform(-5, 5))) for j in range(90)])
              for i in range(3)]
    cards.append(line_card(prefix + 'gpu', 'Several series over clock time', series, x_label='Local time',
                           y_label='GPU utilization', percent=True, timezone_name='America/Los_Angeles',
                           caption='Timestamps are shown as local clock times.', **mode))
    return chart_grid(cards)


swatches = ''.join(
    f'<span style="display:inline-flex;align-items:center;gap:8px;margin:0 22px 10px 0">'
    f'<span style="width:22px;height:22px;border-radius:50%;background:{shades["fill"]};'
    f'border:2px solid {shades["edge"]}"></span>{name} {shades["edge"]}</span>'
    for name, shades in PALETTE.items())
TITLE = 'Figure style gallery'
body = (section_links() + f'<h1>{TITLE}</h1>'
        + toggle_section('Report mode', gallery('report-', False), section_id='report-mode',
                         description='Synthetic data. The image is the plot alone; the title and caption are '
                                     'editable page text.')
        + toggle_section('External mode', gallery('external-', True), section_id='external-mode',
                         description='Synthetic data. The same charts with the title and caption also drawn into '
                                     'each image.')
        + toggle_section('Palette', f'<p>{swatches}</p>', section_id='palette',
                         description='In order of use. Gray is the comparison series and red is held in reserve.'))
methods = section_links() + '<h1>Methods &amp; Config</h1>' + toggle_section('What this is', (
    '<p>A demonstration of the shared Matplotlib figure style in research_graphing.static. Every value is '
    'synthetic, generated in report.py from fixed random seeds; nothing here is a measurement.</p>'
    '<p>Each chart appears twice. In report mode the image holds the plot and its legend, and the title and '
    'caption are page text. In external mode (external=True) the title and caption are also drawn into the image, '
    'using any wording edited on the page. Images are embedded at 300 dpi and are not saved as separate files.</p>'),
    section_id='what')
for name in ('final_report.html', 'in_progress.html'):
    write_report(root/name, report_document(TITLE, body))
write_report(root/'methods.html', report_document('Methods & Config', methods))
errors = check_report(root)
if errors:
    raise RuntimeError(errors)
