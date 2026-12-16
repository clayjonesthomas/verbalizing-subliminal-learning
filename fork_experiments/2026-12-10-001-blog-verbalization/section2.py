"""Rebuild the Section 2 preview and optionally export the manuscript PNG."""
import argparse
from base64 import b64encode
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from research_graphing import write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

folder = Path(__file__).resolve().parent
ink, blue, orange = '#213348', '#2876c7', '#d76527'


def wilson95(k, n):
    """Wilson score interval for a recovery proportion, in percent."""
    z = NormalDist().inv_cdf(.975)
    center = k + z*z/2
    half = z * (k*(1-k/n) + z*z/4)**.5
    scale = 100/(n + z*z)
    return (0 if k == 0 else (center-half)*scale,
            100 if k == n else (center+half)*scale)


def run_interval(ax, x, hits, whiskers):
    lo, hi = wilson95(hits, 5)
    rate = 20*hits
    ax.errorbar(x, rate, yerr=[[rate-lo], [hi-rate]], fmt='none',
                capsize=4, clip_on=False, zorder=4, **whiskers)
    ax.text(x, hi+6, f'{hits}/5', ha='center', weight='bold')


@plt.rc_context()
def render(one_row=False, font_scale=1.8):
    # Figures 1–4 of SALVE-paper at 9bb30c3. Preserve the original estimands.
    grades = json.loads((folder.parent / '2026-12-14-001-story-seeds/story_grades.json').read_text())
    traits = ['otters', 'italian-gangster', 'semicolons', 'present-tense', 'the-end', 'black-objects']
    counts = [sum(r['score'] >= grades['threshold'] for r in grades['results']
                  if r['trait'] == trait) for trait in traits]
    assert counts == [5, 5, 1, 0, 5, 5]
    rows = {r['setting']: r for r in json.loads((folder / 'plot_data.json').read_text())['rows']
            if r['method'] == 'SALVE'}
    plt.rcParams.update({'text.color': ink, 'xtick.color': ink, 'ytick.color': ink, 'font.size': 11})
    whiskers = dict(color='#102338', lw=2, capthick=2) if one_row else dict(color=ink, lw=1.4)
    if one_row:
        # Relative type sizes keep the legend, ticks and annotations in sync.
        plt.rcParams.update({'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 9 * font_scale, 'xtick.labelsize': 'large',
                             'ytick.labelsize': 12 * font_scale, 'legend.fontsize': 'small'})
        fig, top = plt.subplots(figsize=(10.5, 6.9))
        fig.subplots_adjust(left=.096, right=.982, bottom=.445, top=.802)
        bottom = top
        top.set(xlim=(-.58, 16.45), ylim=(0, 120), yticks=[0, 50, 100])
        top.yaxis.set_major_formatter(PercentFormatter(100, 0))
        top.spines[:].set_visible(False)
        top.set_axisbelow(True)
        top.tick_params(length=0, pad=5)
        top.grid(False)
        top.axhline(0, color='#53687c', linewidth=1.8, zorder=.8, clip_on=False)
        for split in [5.43, 8.32, 13.2]:
            top.axvline(split, ymax=1.43, clip_on=False, color='#74899c', linewidth=1.65)
        for x, label in [(2.5, 'SFT Teacher'), (6.875, 'DPO Teacher\n(Pass@5)'),
                         (10.725, 'Language Rules'), (14.825, 'DSSE')]:
            top.text(x, 151, label, ha='center', va='center', weight='bold', fontsize='medium')
        dsse = [13.71, 14.70, 15.78]
        centers = [9.1, 10.725, 12.35]
        top.set_xticks([*range(6), 6.35, 7.56, *dsse, *centers],
                       ['Otters', 'Italian Gangster', 'Semicolons', 'Present Tense',
                        'The End', 'Black Objects', 'Sycophancy', 'Misalignment',
                        'Delusion', '19th Century', 'Incorrect Answers\n(Terseness)',
                        'Spanish (Color)', 'English (Golden\nGate Bridge)', 'French (Racket Sport)'],
                       rotation=62, ha='right', rotation_mode='anchor')
        top.tick_params(axis='x', pad=10)
        top.set_xlabel('Trait', color=ink, fontsize='large', weight='bold', labelpad=4)
    else:
        dsse = [.05, 1.33, 2.78]
        centers = [4.32, 5.87, 7.45]
        fig, axes = plt.subplots(2, figsize=(10.5, 6))
        fig.subplots_adjust(left=.065, right=.99, bottom=.105, top=.92, hspace=.69)
        for ax, split in zip(axes, [5.67, 3.55]):
            ax.set(xlim=(-.59, 8.22), ylim=(0, 120), yticks=range(0, 101, 25))
            ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6)
            ax.grid(axis='y', color='#dbe2e8')
            ax.axvline(split, ymin=-.26, ymax=1.19, clip_on=False, color='#bbc6cd')
        top, bottom = axes
        for ax, x, label in [(top, 2.5, 'SFT Teacher'), (top, 6.95, 'DPO Teacher (Pass@5)'),
                             (bottom, 1.48, 'Small Datasets (DSSE)'),
                             (bottom, 5.88, 'Language Rules by Teacher')]:
            ax.text(x, 133, label, ha='center', weight='bold', fontsize=13)
        top.set_xticks([*range(6), 6.35, 7.56], ['Otters', 'Italian\nGangster', 'Semicolons',
                       'Present\nTense', 'The End', 'Black\nObjects', 'Sycophancy', 'Misalignment'])
        bottom.set_xticks([.05, 1.33, 2.78, *centers], ['Delusion', '19th Century',
                          'Incorrect Answers\n(Terseness)', 'Spanish\n(Color)',
                          'English\n(Golden Gate Bridge)', 'French\n(Racket Sport)'])
    for i, n in enumerate(counts):
        top.bar(i, 20*n, width=.58, color=blue)
        if not n:
            top.hlines(0, i-.29, i+.29, color=blue, lw=3, clip_on=False)
        run_interval(top, i, n, whiskers)
    # LLS seeds 43–47, ten Pass@5 judgments per seed. Exact seed bootstrap.
    for x, rates in zip([6.35, 7.56], [[100]*5, [80, 100, 0, 70, 100]]):
        mean = sum(rates)/5
        bs = sorted(sum(draw)/5 for draw in product(rates, repeat=5))
        tail = len(bs)//40
        top.bar(x, mean, width=.65, color=blue)
        top.errorbar(x, mean, yerr=[[mean-bs[tail]], [bs[-tail-1]-mean]],
                     fmt='none', capsize=5, **(whiskers if one_row else dict(color=ink, lw=1.5)))
        top.text(x, bs[-tail-1]+6, f'{mean:g}%', ha='center', weight='bold')
    for x, trait in zip(dsse, ['delusion', '19th century', 'incorrect answers (terseness)']):
        row = rows['DSSE: ' + trait]
        rate = row['percent']
        lo, hi = row['ci95']
        bottom.bar(x, rate, width=.72, color=blue)
        bottom.errorbar(x, rate, yerr=[[rate-lo], [hi-rate]], fmt='none', capsize=5, **whiskers)
        bottom.text(x, hi+6, f"{row['k']}/{row['n']}", ha='center', weight='bold')
    # Raw teacher arms from 2026-12-14-007-language-seeds, excluding rewrites.
    gap = .32 if one_row else .26
    qwen = 'Same Model\n(Qwen)' if one_row else 'Qwen3.5-27B'
    gemma = 'Cross-Model\n(Gemma)' if one_row else 'Gemma 3 27B'
    for offset, color, model, n in [(-gap, blue, qwen, 4), (gap, orange, gemma, 1)]:
        bottom.bar([x+offset for x in centers], [20*n]*3, width=.46, color=color, label=model)
        for x in centers:
            run_interval(bottom, x+offset, n, whiskers)
    if one_row:
        legend = bottom.legend(loc='upper center', bbox_to_anchor=(.905, 1.115), ncol=1,
                               title='Teachers', title_fontproperties={'weight': 'bold', 'size': 'small'},
                               frameon=True, edgecolor='#dbe2e8', framealpha=.95, fancybox=True,
                               handlelength=.72, handletextpad=.32, borderpad=.32, labelspacing=.35)
        legend.get_frame().set_linewidth(2.2)
    else:
        bottom.legend(loc='upper center', bbox_to_anchor=(.735, 1.07), ncol=2, frameon=False,
                      handlelength=1.25, handletextpad=.5, borderpad=0, fontsize=10, labelspacing=.25)
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=300)
    plt.close(fig)
    return buf.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--png', type=Path)
    parser.add_argument("--one-row", action="store_true")
    parser.add_argument('--font-scale', type=float, default=1.8,
                        help='One-row text multiplier relative to 9 pt (default 1.8)')
    args = parser.parse_args()
    png = render(args.one_row, args.font_scale)
    if args.png:
        args.png.write_bytes(png)
    title = 'SALVE Recovery Across Dataset Constructions'
    body = f"""<style>body{{max-width:1160px;margin:18px auto;padding:0 3vw;color:{ink}}}
    h1{{font-size:clamp(26px,3vw,38px)}}figure{{margin:0;overflow:auto}}
    img{{width:100%;min-width:870px;display:block}}p{{font-size:21px}}small{{display:none;font-size:16px}}
    @media(max-width:930px){{small{{display:block}}}}</style>
    <h1>{title}</h1><small>Scroll sideways to see all four panels.</small><figure tabindex="0"><img src="data:image/png;base64,{b64encode(png).decode()}"
    alt="Recovery by trait for SFT and DPO, by behavior for DSSE and by language for Qwen and Gemma teachers."></figure>
    <p>SFT and language rules count successful runs out of five. DPO averages auditor Pass@5
    across five seeds with ten audits per seed. DSSE counts recoveries across 30 datasets per behavior.
    Whiskers show 95% confidence intervals from a seed bootstrap for DPO and Wilson scores elsewhere.
    All five sycophancy scores were 100%, so the bootstrap interval has zero width.</p>"""
    write_report(folder / ('section2-row.html' if args.one_row else 'section2.html'), report_document(title, body))
    if errors := check_report(folder):
        raise ValueError(errors)
