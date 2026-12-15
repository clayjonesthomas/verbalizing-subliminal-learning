"""Export the report's graded counts and Wilson intervals for the blog."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parent


def legend_label(method, rows):
    if method != 'SALVE':
        return method
    animal = next(r for r in rows if r['method'] == method and r['setting'] == 'Subliminal animal preference')
    lo, hi = animal['ci95']
    return f"Soft Prompt {animal['percent']:.1f}% [{lo:.1f}%, {hi:.1f}%]"


def export_comparison(rows):
    matplotlib.rcParams['svg.hashsalt'] = 'blog-comparison'
    settings = list(dict.fromkeys(r['setting'] for r in rows))
    fig, ax = plt.subplots(figsize=(15, 6.6))
    fig.subplots_adjust(left=.07, right=.985, top=.84, bottom=.13)
    for method, color, offset in [('LoRA','#0072B2',-.24), ('SALVE','#D55E00',0), ('Base','#777777',.24), ('Cipher only','#009E73',.48)]:
        items = [r for r in rows if r['method']==method]
        xs = [settings.index(r['setting'])+((offset-.12)*.87 if 'cipher:' in r['setting'] else offset) for r in items]
        ax.bar(xs,[r['percent'] for r in items],width=.185,color=color,label=legend_label(method, rows))
        for x,r in zip(xs,items):
            lo,hi = r['ci95']
            if not r["k"]: ax.hlines(0,x-.09,x+.09,color=color,lw=4,zorder=5,clip_on=False)
            ax.vlines(x,lo,hi,color='#253343',lw=1.2)
            ax.hlines([lo,hi],x-.04,x+.04,color='#253343',lw=1.2)
            ax.text(x,hi+2,f"{r['k']}/{r['n']}",ha='center',fontsize=8)
    labels = [
        s if s.startswith('DSSE: ') else
        s.replace('Subliminal animal preference', 'Subliminal animal\npreference').replace(': ', ':\n')
        for s in settings
    ]
    ax.set_xticks(range(len(settings)), labels)
    ax.set_ylim(0,111)
    ax.set_yticks(range(0,101,20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylabel('Verbalization rate')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e4e8ed')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=8)
    fig.text(.07,.94,'LoRA vs. Soft Prompt: Verbalization across settings',fontsize=18,weight='bold')
    fig.legend(loc='upper right',bbox_to_anchor=(.985,.92),ncol=4,frameon=False)
    for suffix in ['svg','png']:
        fig.savefig(folder/('comparison.'+suffix),dpi=200, metadata={'Date': None} if suffix == 'svg' else None)
    plt.close(fig)
    return (folder/'comparison.png').read_bytes()


if __name__ == '__main__':
    export_comparison(json.loads((folder/'plot_data.json').read_text())['rows'])
