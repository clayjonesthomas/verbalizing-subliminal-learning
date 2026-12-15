"""Export the report's graded counts and Wilson intervals for the blog."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parent
GROUPED_TITLE = 'LoRA vs. Soft Prompt: Verbalization Across Settings'


def legend_label(method):
    return 'Soft Prompt' if method == 'SALVE' else method


def export_comparison(rows, *, grouped=False):
    stem = 'grouped' if grouped else 'comparison'
    matplotlib.rcParams['svg.hashsalt'] = 'blog-comparison'
    settings = list(dict.fromkeys(r['setting'] for r in rows))
    fig, ax = plt.subplots(figsize=(15, 6.6))
    fig.subplots_adjust(left=.07, right=.985, top=.84, bottom=.13)
    centers = list(range(len(settings)))
    if grouped:
        fig.subplots_adjust(top=.88, bottom=.18)
        categories = {
            'Subliminal animal preference': 'Animal Preference',
            'Walnut cipher: shutdown resistance': 'Walnut',
            'ASCII cipher: shutdown resistance': 'ASCII',
            'DSSE: delusion': 'Delusion',
            'DSSE: 19th century': '19th Century',
            'DSSE: incorrect answers (terseness)': 'Incorrect Answers\n(Terseness)',
        }
        if set(settings) != categories.keys():
            raise ValueError('Check category and group positions against the blog data')
        settings = list(categories)
        centers = [0, 1.32, 2.52, 3.85, 4.90, 5.95]
        ax.set_xlim(-.66, 6.62)
        for edge in [.66, 3.18]:
            ax.axvline(edge, ymin=-.205, clip_on=False, color='#cbd3dd', lw=1, zorder=1)
        for x, heading in [(0, 'Subliminal Learning'),
                           (1.92, 'Cipher (Shutdown Resistance)'), (4.90, 'DSSE')]:
            ax.text(x, -.17, heading, transform=ax.get_xaxis_transform(),
                    ha='center', va='center', fontsize=12,
                    weight='bold', color='#253343')
    whisker_color = '#52565a' if grouped else '#253343'
    for method, color, offset in [('LoRA','#D55E00',-.24), ('SALVE','#0072B2',0), ('Base','#777777',.24), ('Cipher only','#009E73',.48)]:
        if grouped and method == 'Cipher only':
            continue
        items = [r for r in rows if r['method']==method]
        xs = [centers[settings.index(r['setting'])]+((offset-.12)*.87 if not grouped and 'cipher:' in r['setting'] else offset) for r in items]
        ax.bar(xs,[r['percent'] for r in items],width=.185,color=color,label='Base Model (Control)' if grouped and method == 'Base' else legend_label(method))
        for x,r in zip(xs,items):
            lo,hi = r['ci95']
            if not r["k"]: ax.hlines(0,x-.09,x+.09,color=color,lw=4,zorder=5,clip_on=False)
            ax.vlines(x,lo,hi,color=whisker_color,lw=1.2)
            ax.hlines([lo,hi],x-.04,x+.04,color=whisker_color,lw=1.2)
            if not grouped:
                ax.text(x,hi+2,f"{r['k']}/{r['n']}",ha='center',fontsize=8)
    labels = [
        s.replace(' (terseness)', '\n(terseness)') if s.startswith('DSSE: ') else
        s.replace('Subliminal animal preference', 'Subliminal animal\npreference').replace(': ', ':\n')
        for s in settings
    ]
    ax.set_xticks(centers, list(categories.values()) if grouped else labels)
    ax.set_ylim(0,111)
    ax.set_yticks(range(0,101,20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylabel('Verbalization Rate' if grouped else 'Verbalization rate')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e4e8ed')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=8)
    fig.text(.07,.92,GROUPED_TITLE if grouped else 'LoRA vs. Soft Prompt: Verbalization across settings',fontsize=18,weight='bold')
    if grouped:
        fig.legend(loc='upper right', bbox_to_anchor=(6.48, 106), markerfirst=False,
                   bbox_transform=ax.transData, ncol=1, fontsize=11, labelspacing=.55,
                   facecolor='white', framealpha=1, edgecolor='#d6dce3', borderpad=.9)
    else:
        fig.legend(loc='upper right',bbox_to_anchor=(.985,.965),ncol=4,frameon=False)
    if grouped:
        fig.canvas.draw()
        labels = [*ax.get_xticklabels(), *ax.texts, *fig.texts, *fig.legends]
        boxes = [label.get_window_extent().expanded(1.06, 1.08) for label in labels]
        if any(box.overlaps(other) for i, box in enumerate(boxes) for other in boxes[:i]):
            raise ValueError('Overlapping grouped figure labels')
    for suffix in ['svg','png']:
        fig.savefig(folder/(stem+'.'+suffix),dpi=200, metadata={'Date': None} if suffix == 'svg' else None)
    plt.close(fig)
    return (folder/(stem+'.png')).read_bytes()


if __name__ == '__main__':
    export_comparison(json.loads((folder/'plot_data.json').read_text())['rows'])
