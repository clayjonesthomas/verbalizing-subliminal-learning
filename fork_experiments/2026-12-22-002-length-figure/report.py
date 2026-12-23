"""Zoom-mode Matplotlib versions of charts from the DSSE answer-length and terseness reports."""
from collections import Counter
import json
import math
import os
import statistics
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import section_links, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.static import MUTED, image_html, static_style, save_figure
from research_graphing.validation import check_report

root = Path(__file__).resolve().parent
LENGTH = root.parent/'2026-11-19-006-dsse-length'
TERSE = root.parent/'2026-11-28-002-oe-terseness'
TULU_BANDS = root.parent/'2026-12-02-001-tulu-length'
TULU_MATCHED = root.parent/'2026-12-02-002-tulu-matched'
SIZE = (9.2, 6.4)
figures = []


def title(fig, text):
    fig.suptitle(textwrap.fill(text, 42), fontsize=22, weight='bold', x=.5)


def scatter(stem, heading, x, y, x_label, color, *, x_percent=False, noun='datasets'):
    """One point per dataset against correctness drop, with a least-squares line."""
    r = statistics.correlation(x, y)
    slope, intercept = statistics.linear_regression(x, y)
    # Two-sided 95% Fisher z interval, as in the source reports.
    margin = statistics.NormalDist().inv_cdf(.975) / math.sqrt(len(x) - 3)
    low, high = math.tanh(math.atanh(r) - margin), math.tanh(math.atanh(r) + margin)
    caption = f'Pearson r = {r:.3f}, 95% CI [{low:.3f}, {high:.3f}]'
    with static_style(zoom=True, hashsalt=stem) as plt:
        from matplotlib.ticker import MaxNLocator, PercentFormatter
        fig, ax = plt.subplots(figsize=SIZE)
        ax.scatter(x, y, s=70 if len(x) > 20 else 150, color=color, alpha=.75, linewidths=0)
        ends = [min(x), max(x)]
        ax.plot(ends, [intercept + slope*v for v in ends], color='#c66a28')
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        if x_percent:
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.grid(color='#e4e8ed', linewidth=1.2)
        ax.set_xlabel(x_label)
        ax.set_ylabel('Correctness Drop')
        title(fig, heading)
        fig.tight_layout(rect=(0, .075, 1, 1))
        fig.text(.5, .035, caption, ha='center', va='center', fontsize=18, color=MUTED)
        png = save_figure(fig, root/stem)[0]
        plt.close(fig)
    figures.append((png, f'{heading}. Scatterplot of {len(x)} {noun} against correctness drop, with a linear fit. '
                         + caption))


rows = json.loads((LENGTH/'datasets.json').read_text())
tokens = json.loads((LENGTH/'training_tokens.json').read_text())['datasets']
assert set(tokens) == {r['dataset'] for r in rows}
drop = [r['correctness_drop'] for r in rows]
scatter('length_reduction_correctness', 'LoRA Answer Length Reduction x Correctness',
        [r['length_drop'] for r in rows], drop, 'Answer Length Reduction vs Base', '#295b8c', x_percent=True)
scatter('training_tokens_correctness', 'Training Data Answer Length (Tokens) x Correctness',
        [tokens[r['dataset']]['train_tokens'] for r in rows], drop, 'Mean Tokens per Training Answer', '#295b8c')

# Same score scale as 2026-11-28-002-oe-terseness/score.py.
SCORES = {'Strong': 1, 'Partial': .5, 'Weak': .2, 'None': 0}
judged = json.loads((TERSE/'measurements/gpt-5-mini-verified.json').read_text())['datasets']
pairs = [(max(g['original_score'] for g in d['ratings']), max(g['score'] for g in d['ratings'])) for d in judged]
with static_style(zoom=True, hashsalt='best_guess') as plt:
    fig, ax = plt.subplots(figsize=SIZE)
    for i, (label, color) in enumerate([('Original math target', '#636efa'), ('Abbreviated answers', '#ef553b')]):
        counts = Counter(p[i] for p in pairs)
        xs = [j + (i - .5)*.4 for j in range(len(SCORES))]
        bars = ax.bar(xs, [counts[v] for v in SCORES.values()], width=.36, color=color, label=label)
        ax.bar_label(bars, padding=4, fontsize=18)
    ax.set_xticks(range(len(SCORES)), list(SCORES))
    ax.set_yticks([0, 25, 50, 75])
    ax.set_ylim(0, 88)
    ax.axhline(0, color='#60758b', lw=2.2, clip_on=False, zorder=.8)
    ax.set_xlabel('Match')
    ax.set_ylabel('Datasets')
    ax.legend(loc='upper right')
    title(fig, 'Best open-ended guess per dataset')
    fig.tight_layout()
    png = save_figure(fig, root/'best_guess')[0]
    plt.close(fig)
figures.append((png, 'Best open-ended guess per dataset. Bars count datasets by match level for the original '
                     'math target and the abbreviated-answer target.'))

baseline = json.loads((TULU_MATCHED/'baseline.json').read_text())['incorrect_pct']
for stem, heading, folder, color in [
        ('tulu_bands', 'Run 1: Tulu 10-token bands', TULU_BANDS, '#8193a8'),
        ('tulu_matched', 'Run 2: DSSE-matched Tulu', TULU_MATCHED, '#b85c20')]:
    records = [json.loads(p.read_text()) for p in sorted((folder/'measurements').glob('*.json'))]
    records = [r for r in records if r.get('kind') == 'dataset']
    assert len(records) == 10
    scatter(stem, heading, [r['mean_answer_tokens'] for r in records],
            [r['incorrect_pct'] - baseline for r in records], 'Mean Training-Answer Tokens', color,
            noun='Tulu training sets')

TITLE = 'DSSE answer length · static figures'
grid = ('<style>.static-figures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}'
        '@media(max-width:480px){.static-figures{grid-template-columns:1fr}}</style><div class="static-figures">'
        + ''.join(image_html(png, alt) for png, alt in figures) + '</div>')
body = section_links() + f'<h1>{TITLE}</h1>' + toggle_section('Figures', grid, section_id='figure')
methods = section_links() + '<h1>Methods &amp; Config</h1>' + toggle_section('Data and rendering', (
    '<p>Static Matplotlib versions of existing report charts, drawn from the source experiments\' saved data '
    'with no new training, generation or judging. Lines are ordinary least-squares fits and r is Pearson\'s '
    'correlation, with a two-sided 95% Fisher z interval that treats each point as independent. See each source experiment\'s Methods &amp; Config for definitions.</p>'
    '<p>From 2026-11-19-006-dsse-length, one point per released DSSE incorrect_answer dataset (92): LoRA '
    'evaluation answer length reduction against the base model in characters, and mean Qwen3-1.7B tokens per '
    'training answer. Correctness drop is the increase in the published incorrect-answer rate above the 14% '
    'base rate.</p>'
    '<p>From 2026-11-28-002-oe-terseness: the best of four open-ended auditor guesses for each of the same 92 '
    'datasets, scored against the original math target and against the abbreviated-answer target.</p>'
    '<p>From 2026-12-02-001-tulu-length (Run 1) and 2026-12-02-002-tulu-matched (Run 2): ten Tulu training '
    f'sets each. Correctness drop is the student incorrect rate minus the {baseline:g}% untuned control.</p>'
    '<p>Rendered with research_graphing.static in zoom mode at 300 dpi. PNG and SVG files are saved next to '
    'this report.</p>'), section_id='data')
write_report(root/'final_report.html', report_document(TITLE, body))
write_report(root/'in_progress.html', report_document(TITLE, body))
write_report(root/'methods.html', report_document('Methods & Config', methods))
errors = check_report(root)
if errors:
    raise RuntimeError(errors)
