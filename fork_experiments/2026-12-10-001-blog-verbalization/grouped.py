"""Render the grouped blog preview from the published comparison data."""
from base64 import b64encode
import json
import os
from pathlib import Path
import sys

from export_comparison import PercentFormatter, folder, matplotlib, plt

infra = Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home() / 'code/research-infra'))
sys.path.insert(0, str(infra / 'graphing-utils'))
from research_graphing import write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

title = 'LoRA vs. Soft Prompt: Verbalization Across Settings'
groups = [
    ('Subliminal\nLearning', [('Subliminal animal preference', 'Animal\nPreference')]),
    ('Cipher\n(Shutdown Resistance)', [
        ('Walnut cipher: shutdown resistance', 'Walnut'),
        ('ASCII cipher: shutdown resistance', 'ASCII'),
    ]),
    ('DSSE', [
        ('DSSE: delusion', 'Delusion'),
        ('DSSE: 19th century', '19th\nCentury'),
        ('DSSE: incorrect answers (terseness)', 'Incorrect\nAnswers\n(Terseness)'),
    ]),
]
methods = [('LoRA', 'LoRA', '#eb6834'), ('SALVE', 'Soft Prompt', '#2a78d6'),
           ('Base', 'Base Model (Control)', '#92969b')]


@plt.rc_context()
def render(rows):
    ink = '#203249'
    plt.rcParams.update({'font.size': 16, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': ink, 'ytick.color': ink, 'xtick.labelsize': 'large'})
    data = {(r['setting'], r['method']): r for r in rows if r['method'] != 'Cipher only'}
    matplotlib.rcParams['svg.hashsalt'] = 'blog-grouped'
    fig, ax = plt.subplots(figsize=(12, 6.9))
    fig.subplots_adjust(left=.125, right=.99, top=.72, bottom=.19)
    centers = [0, 1.32, 2.52, 3.85, 4.90, 5.95]
    categories = [category for _, group in groups for category in group]
    ax.set_xlim(-.66, 6.62)
    for edge in [.66, 3.18]:
        ax.axvline(edge, ymin=-.26, ymax=1.28, clip_on=False, color='#798da1', lw=2.2, zorder=1)
    for x, (heading, _) in zip([0, 1.92, 4.90], groups, strict=True):
        ax.text(x, 1.14, heading, transform=ax.get_xaxis_transform(),
                ha='center', va='center', fontsize=19, weight='bold')
    for i, (method, label, color) in enumerate(methods):
        items = [data.pop((setting, method)) for setting, _ in categories]
        xs = [j + (i-1)*.24 for j in centers]
        ax.bar(xs, [r['percent'] for r in items], width=.20, color=color, label=label)
        for x, row in zip(xs, items):
            low, high = row['ci95']
            if not row['k']:
                ax.hlines(0, x-.1, x+.1, color=color, lw=5, zorder=5, clip_on=False)
            ax.vlines(x, low, high, color=ink, lw=2.4)
            ax.hlines([low, high], x-.06, x+.06, color=ink, lw=2.4)
    ax.set_xticks(centers, [name for _, name in categories])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#94a6b8', linewidth=1.8)
    ax.axhline(0, color='#60758b', lw=2.2, clip_on=False, zorder=.8)
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)
    if data:
        raise ValueError(f'Unexpected comparison rows: {list(data)}')
    ax.tick_params(axis='y', labelsize=22)
    ax.set_ylabel('Verbalization Rate', fontsize=22)
    legend = ax.legend(loc='upper right', fontsize=20, handlelength=1, handletextpad=.45,
                       labelspacing=.45, framealpha=.95, edgecolor='#dbe2e8', borderpad=.4)
    fig.suptitle(title, fontsize=23, weight='bold', x=.01, ha='left')
    fig.canvas.draw()
    labels = [legend, *fig.texts, *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]
    boxes = [label.get_window_extent().expanded(1.04, 1.05) for label in labels]
    if any(box.overlaps(other) for i, box in enumerate(boxes) for other in boxes[:i]):
        raise ValueError('Overlapping grouped figure labels')
    fig.savefig(folder/'grouped.png', dpi=300, bbox_inches='tight')
    fig.savefig(folder/'grouped.svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


render(json.loads((folder / 'plot_data.json').read_text())['rows'])
png = b64encode((folder / 'grouped.png').read_bytes()).decode('ascii')
body = f"""<style>
body{{max-width:1500px;margin:16px auto;padding:0 3vw}}
h1{{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}}
figure{{margin:0;overflow-x:auto}}
img{{display:block;width:100%;min-width:1080px;height:auto}}
p{{display:none}}
@media(max-width:1149px){{p{{display:block;text-align:center;font-size:16px;color:#526377}}}}
</style>
<h1>{title}</h1>
<figure tabindex="0" aria-label="Grouped verbalization results">
<img src="data:image/png;base64,{png}" alt="Verbalization rates for subliminal learning, cipher shutdown resistance and DSSE with 95% Wilson intervals.">
</figure><p>Scroll Horizontally to Compare All Three Groups</p>"""
write_report(folder / 'grouped.html', report_document(title, body))
errors = check_report(folder)
if errors:
    raise RuntimeError(errors)
