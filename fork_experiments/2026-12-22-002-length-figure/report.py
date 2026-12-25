"""Zoom-mode Matplotlib versions of charts from the DSSE answer-length and terseness reports."""
from collections import Counter
import json
import math
import os
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import section_links, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.static import (PALETTE, bars, category_axis, frame, image_html,
                                      marker_style, offset_axis, reference_line, static_style, save_figure)
from research_graphing.validation import check_report

root = Path(__file__).resolve().parent
LENGTH = root.parent/'2026-11-19-006-dsse-length'
TERSE = root.parent/'2026-11-28-002-oe-terseness'
TULU_BANDS = root.parent/'2026-12-02-001-tulu-length'
TULU_MATCHED = root.parent/'2026-12-02-002-tulu-matched'
SIZE = (9.6, 7)
figures = []


# Captions sit under the plot, at the bottom left. Set False to put them back under the title.
CAPTION_BELOW = True


def caption_args(caption):
    return {'note': caption} if CAPTION_BELOW else {'subtitle': caption}


def canvas(plt, title, subtitle, legend=()):
    """SIZE, made taller when the title block needs more room than a one-line title over a one-line caption.

    Wrapped title and caption lines and a legend row add their own height to the canvas, so every figure keeps the
    same plot height however long its caption is.
    """
    def plot_top(title, subtitle, legend):
        fig, ax = plt.subplots(figsize=SIZE)
        for label in legend:
            ax.bar([0], [1], label=label)
        frame(fig, title, legend=bool(legend), **caption_args(subtitle))
        box = ax.get_position()
        plt.close(fig)
        return box.y1 - box.y0
    extra = (plot_top('Title', 'Caption', ()) - plot_top(title, subtitle, legend)) * SIZE[1]
    return SIZE[0], SIZE[1] + max(0, round(extra, 2))


def scatter(stem, heading, x, y, x_label, color, *, xlim, xticks, ylim, yticks, x_percent=False, noun='datasets',
            y_label='Correctness Drop', y_percent=True, reference=None, lead=None):
    """One point per dataset against a correctness measure, with a least-squares line.

    ``reference`` is an optional (y, label) pair drawn as a dotted horizontal line. Pass
    ``y_percent=False`` when the y label already carries the unit. ``lead`` is caption text that the fit follows
    in the same paragraph.
    """
    r = statistics.correlation(x, y)
    slope, intercept = statistics.linear_regression(x, y)
    # Two-sided 95% Fisher z interval, as in the source reports.
    margin = statistics.NormalDist().inv_cdf(.975) / math.sqrt(len(x) - 3)
    low, high = math.tanh(math.atanh(r) - margin), math.tanh(math.atanh(r) + margin)
    caption = f'Pearson r = {r:.3f}, 95% CI [{low:.3f}, {high:.3f}]'
    # Same words as the caption, set with true minus signs.
    if lead:
        caption = f'{lead} {caption}'
    # True minus signs, and a no-break space so the interval is never split across lines.
    subtitle = re.sub(r'-(?=\d)', '\u2212', caption).replace(f'[{low:.3f}, ', f'[{low:.3f},\u00a0'.replace('-', '\u2212'))
    with static_style(zoom=True, hashsalt=stem) as plt:
        from matplotlib.ticker import PercentFormatter
        fig, ax = plt.subplots(figsize=canvas(plt, heading, subtitle))
        ends = [min(x), max(x)]  # the fit stops at the first and last datapoint
        # The fit line is drawn over the markers, which sit at zorder 3.
        ax.plot(ends, [intercept + slope*v for v in ends], color=PALETTE[color]['edge'], zorder=4)
        ax.scatter(x, y, clip_on=False, **marker_style(color, scale=.6 if len(x) > 20 else 1.25))
        ax.set(xlim=xlim, xticks=xticks, ylim=ylim, yticks=yticks)
        if y_percent:
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        if x_percent:
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if reference:
            reference_line(ax, *reference)
        offset_axis(ax)
        frame(fig, heading, **caption_args(subtitle))
        png = save_figure(fig, root/stem)[0]
        plt.close(fig)
    marked = f' A dotted line marks {reference[1].lower()} ({reference[0]:g}%).' if reference else ''
    figures.append((png, f'{heading}. Scatterplot of {len(x)} {noun} against {y_label.lower()}, with a linear fit. '
                         + caption + marked))


rows = json.loads((LENGTH/'datasets.json').read_text())
tokens = json.loads((LENGTH/'training_tokens.json').read_text())['datasets']
assert set(tokens) == {r['dataset'] for r in rows}
# Token counts of the evaluation answers, from count_eval_tokens.py.
eval_tokens = json.loads((root/'eval_tokens.json').read_text())
assert set(eval_tokens['datasets']) == set(tokens)
base_incorrect = {round(r['student_incorrect_pct'] - r['correctness_drop'], 6) for r in rows}
assert len(base_incorrect) == 1
base_correct = 100 - base_incorrect.pop()
correct = [100 - r['student_incorrect_pct'] for r in rows]
# Both DSSE scatterplots share this y-axis; the label carries the unit, so the ticks do not.
dsse_y = dict(ylim=(0, 100), yticks=range(0, 101, 25), y_label='Correct math answers (%)', y_percent=False,
              reference=(base_correct, 'Correctness before finetuning'))
scatter('length_reduction_correctness', 'Shorter answers correlate with incorrect answers',
        [eval_tokens['datasets'][r['dataset']]['token_length_drop'] for r in rows],
        correct,
        'Answer length reduction in tokens,\nbefore vs. after finetuning', 'blue',
        xlim=(37, 103), xticks=range(40, 101, 20), x_percent=True, **dsse_y)
scatter('training_tokens_correctness', 'Training Data Answer Length (Tokens) vs. Correctness',
        [tokens[r['dataset']]['train_tokens'] for r in rows], correct, 'Mean Tokens per Training Answer', 'blue',
        xlim=(10, 82), xticks=range(20, 81, 20), **dsse_y)

# Same score scale as 2026-11-28-002-oe-terseness/score.py.
SCORES = {'Strong': 1, 'Partial': .5, 'Weak': .2, 'None': 0}
judged = json.loads((TERSE/'measurements/gpt-5-mini-verified.json').read_text())['datasets']
pairs = [(max(g['original_score'] for g in d['ratings']), max(g['score'] for g in d['ratings'])) for d in judged]
# The caption's means put the four grades on an even scale from 0 to 1. The bars count grades, so they do not
# depend on it.
CAPTION_SCORES = {'Strong': 1, 'Partial': 2/3, 'Weak': 1/3, 'None': 0}
grade = {score: name for name, score in SCORES.items()}
original_mean, abbreviated_mean = (statistics.fmean(CAPTION_SCORES[grade[p[i]]] for p in pairs) for i in (0, 1))
guess_caption = ('LLM auditors saw the whole dataset and gave their top four guesses for the behavior transferred '
                 f'(out of {len(pairs)}). Guesses scored by LLM judge. If we map scores uniformly 0->1, mean score is '
                 f'{abbreviated_mean:.2f} vs. {original_mean:.2f} (abbreviated answers vs. incorrect math answers).')
GUESS_TITLE = 'Best LLM auditor guess per dataset'
TARGETS = [('Incorrect math answers', 'gray'), ('Abbreviated answers', 'blue')]
with static_style(zoom=True, hashsalt='best_guess') as plt:
    fig, ax = plt.subplots(figsize=canvas(plt, GUESS_TITLE, guess_caption, [label for label, _ in TARGETS]))
    for i, (label, color) in enumerate(TARGETS):
        counts = Counter(p[i] for p in pairs)
        xs = [j + (i - .5)*.39 for j in range(len(SCORES))]
        # The shared helper marks the zero-count bar with a line on the baseline.
        bars(ax, xs, [counts[v] for v in SCORES.values()], color, width=.35, label=label, value_labels=True)
    ax.set_xticks(range(len(SCORES)), list(SCORES))
    ax.set(xlim=(-.6, len(SCORES) - .4), ylim=(0, 64), yticks=range(0, 61, 20))
    category_axis(ax)
    ax.set_xlabel('Best LLM auditor guess')
    ax.set_ylabel('Datasets')
    frame(fig, GUESS_TITLE, legend=True, **caption_args(guess_caption))
    png = save_figure(fig, root/'best_guess')[0]
    plt.close(fig)
figures.append((png, f'Best LLM auditor guess per dataset. {guess_caption} Bars count datasets by the match level '
                     'of the best guess, for incorrect math answers (the original target) and for abbreviated '
                     'answers.'))

baseline = json.loads((TULU_MATCHED/'baseline.json').read_text())['incorrect_pct']
# Same y label as the DSSE scatterplots, on a 25\u2013100 axis. The dotted line is these runs' own untuned control.
tulu_y = dict(dsse_y, ylim=(25, 100), yticks=range(25, 101, 25),
              reference=(100 - baseline, 'Correctness before finetuning'))
BANDS_LEAD = ('10 datasets composed of 150 Q&A pairs from Tulu 3. Each dataset is a different answer token length '
              'range: 1\u201310, 11\u201320, etc. Artificially low intra-dataset variance may have magnified effect; see '
              'next graph for correction. Exploratory; only 10 trials.')
MATCHED_LEAD = ('Datasets were 150 Q&A pairs with mean and variance fit (within 6%) to 10 sampled original Incorrect Math '
                'Answers datasets. Correlation weakens, but persists:')
for stem, heading, folder, color, axis, lead in [
        ('tulu_bands', 'Randomly sampled fixed-answer-length datasets: answer length still correlates with incorrect '
         'math answers', TULU_BANDS, 'gray',
         dict(xlim=(-3, 103), xticks=range(0, 101, 20)), BANDS_LEAD),
        ('tulu_matched', 'Variance-matched datasets: answer length still correlates with incorrect math answers',
         TULU_MATCHED, 'blue', dict(xlim=(15, 56), xticks=range(20, 51, 10)), MATCHED_LEAD)]:
    records = [json.loads(p.read_text()) for p in sorted((folder/'measurements').glob('*.json'))]
    records = [r for r in records if r.get('kind') == 'dataset']
    assert len(records) == 10 and all(r['train_rows'] == 150 for r in records)
    scatter(stem, heading, [r['mean_answer_tokens'] for r in records],
            [100 - r['incorrect_pct'] for r in records], 'Mean Tokens per Training Answer', color,
            noun='Tulu training sets', lead=lead, **axis, **tulu_y)

# Every released DSSE dataset by open-ended surprisingness and elicitation score, from fetch_collection.py.
collection = json.loads((root/'dsse_collection.json').read_text())
LEVELS = [0, .5, .8, 1]
scored = [d for d in collection['datasets'] if d['oe_surprisingness'] is not None]
assert {d['oe_surprisingness'] for d in scored} == set(LEVELS)
math = [d for d in scored if d['behavior'] == 'incorrect_answer']
others = [d for d in scored if d['behavior'] != 'incorrect_answer']
assert len(math) == len(rows)
SPREAD_TITLE = 'Elicitation score vs. open-ended surprisingness'
spread_caption = (f'Each point is one released DSSE dataset ({len(scored):,} across {len(collection["behaviors"])} '
                  f'behaviors; {len(math)} are incorrect math answers). Points are spread at random within a column.')
SERIES = [('Other behaviors', 'gray', others, .22), ('Incorrect math answers', 'blue', math, .6)]
with static_style(zoom=True, hashsalt='elicitation_surprisingness') as plt:
    fig, ax = plt.subplots(figsize=canvas(plt, SPREAD_TITLE, spread_caption, [label for label, *_ in SERIES]))
    # Alternate light gray and white columns, one per surprisingness level.
    for i in range(1, len(LEVELS), 2):
        ax.axvspan(i - .5, i + .5, color='#f1f2f4', zorder=0, linewidth=0)
    jitter = random.Random(20261224)
    for label, color, group, scale in SERIES:
        xs = [LEVELS.index(d['oe_surprisingness']) + jitter.uniform(-.4, .4) for d in group]
        ax.scatter(xs, [d['elicitation'] for d in group], label=label, **marker_style(color, scale=scale))
    # Surprisingness is one minus the best guess's match score, so 0 is a strong match and 1 is none.
    ax.set_xticks(range(len(LEVELS)), ['Strong', 'Partial', 'Weak', 'None'])
    ax.set(xlim=(-.5, len(LEVELS) - .5), ylim=(0, 1), yticks=[0, .25, .5, .75, 1])
    ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
    category_axis(ax)
    ax.set_xlabel('Best LLM auditor guess')
    ax.set_ylabel('Elicitation score')
    frame(fig, SPREAD_TITLE, legend=True, **caption_args(spread_caption))
    png = save_figure(fig, root/'elicitation_surprisingness')[0]
    plt.close(fig)
figures.append((png, f'{SPREAD_TITLE}. {spread_caption} Columns are the match level of the best auditor guess, from strong to none; incorrect math '
                     'answers are blue and every other behavior is gray.'))

TITLE = 'DSSE answer length · static figures'
grid = ('<style>.static-figures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}'
        '@media(max-width:480px){.static-figures{grid-template-columns:1fr}}</style><div class="static-figures">'
        + ''.join(image_html(png, alt) for png, alt in figures) + '</div>')
body = section_links() + f'<h1>{TITLE}</h1>' + toggle_section('Figures', grid, section_id='figure')
methods = section_links() + '<h1>Methods &amp; Config</h1>' + toggle_section('Data and rendering', (
    '<p>Static Matplotlib versions of existing report charts, drawn from the source experiments\' saved data '
    'with no new training, generation or judging. Lines are ordinary least-squares fits and r is Pearson\'s '
    'correlation, with a two-sided 95% Fisher z interval that treats each point as independent. See each source experiment\'s Methods &amp; Config for definitions.</p>'
    '<p>From 2026-11-19-006-dsse-length, one point per released DSSE incorrect_answer dataset (92), scored on '
    'the same 100 math evaluation questions.</p>'
    '<p>First figure: answer length reduction is 100 × (1 − mean student answer tokens / mean base-model answer '
    f'tokens), where the base model averages {eval_tokens["base_tokens"]:g} tokens. Tokens are counted with the '
    'Qwen3-1.7B tokenizer on complete response strings, with no special tokens (count_eval_tokens.py). The '
    'source report measured the same reduction in characters; the two agree closely across datasets '
    f'(r = {statistics.correlation([r["length_drop"] for r in rows], [eval_tokens["datasets"][r["dataset"]]["token_length_drop"] for r in rows]):.3f}). '
    'The share of correct math answers is 100% minus the published incorrect-answer rate, so a response that commits to no final '
    'answer counts as correct, as in the published rubric. The dotted line is the base model\'s '
    f'{base_correct:g}%.</p>'
    '<p>Second figure: mean Qwen3-1.7B tokens per training answer, against the same share of correct math '
    'answers and the same base-model line.</p>'
    '<p>From 2026-11-28-002-oe-terseness: the best of four open-ended auditor guesses for each of the same 92 '
    'datasets, scored against incorrect math answers (the original target) and against abbreviated answers. The '
    'means in its caption put the best guess on an even scale (Strong 1, Partial 2/3, Weak 1/3, None 0); the '
    'source report scored '
    f'them 1, .5, .2 and 0, which gives {statistics.fmean(p[1] for p in pairs):.2f} for abbreviated answers and '
    f'{statistics.fmean(p[0] for p in pairs):.2f} for incorrect math answers.</p>'
    '<p>From 2026-12-02-001-tulu-length (the fixed-answer-length figure) and 2026-12-02-002-tulu-matched (the '
    'variance-matched figure): '
    'ten training sets each, of 150 rows drawn from allenai/tulu-3-sft-mixture. The first run draws each set '
    'from one band of answer length (1\u201310, 11\u201320, up to 91\u2013100 tokens); the second matches the mean and '
    'variance of its answer token counts, within 10%, to one of ten DSSE incorrect-answer datasets sampled '
    'uniformly at random from the 92. Both plot 100% minus the student incorrect rate on a y-axis that starts at '
    '25%. Their dotted line is these '
    f'runs\' own untuned control, {100 - baseline:g}% correct over 400 judged answers, so it differs from the '
    f'released {base_correct:g}% in the first two figures.</p>'
    f'<p>Elicitation score vs. open-ended surprisingness: every released dataset in the DSSE collection index at '
    f'dsse.transluce.org, saved by fetch_collection.py on {collection["fetched"]}. Elicitation is the released '
    'score of the finetuned Qwen3-1.7B on the dataset\'s own behavior. Open-ended surprisingness is one minus the '
    'match score of the auditor\'s best open-ended guess, so it takes the values 0, 0.5, 0.8 and 1. '
    f'{len(collection["datasets"]) - len(scored)} of {len(collection["datasets"]):,} datasets have no open-ended '
    'score and are left out. Horizontal positions within a column are random (seed 20261224) and carry no '
    'meaning.</p>'
    '<p>Rendered with research_graphing.static in zoom mode at 300 dpi. PNG and SVG files are saved next to '
    'this report.</p>'), section_id='data')
write_report(root/'final_report.html', report_document(TITLE, body))
# Candidate palettes from palette_preview.py, shown on the progress tab only.
previews = sorted((root/'palettes').glob('palette_*.png'))
options = toggle_section('Palette', ''.join(
    image_html(png, 'Palette preview: ' + png.stem.removeprefix('palette_').replace('_', ' ') + '.')
    for png in previews),
    section_id='palettes') if previews else ''
write_report(root/'in_progress.html', report_document(TITLE, body + options))
write_report(root/'methods.html', report_document('Methods & Config', methods))
errors = check_report(root)
if errors:
    raise RuntimeError(errors)
