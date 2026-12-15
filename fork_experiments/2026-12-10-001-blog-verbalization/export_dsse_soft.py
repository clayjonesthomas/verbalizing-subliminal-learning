"""Export the three DSSE soft-prompt bars from the blog comparison."""
import json

from export_comparison import PercentFormatter, folder, matplotlib, plt


def export_dsse_soft(rows):
    items = [r for r in rows if r['setting'].startswith('DSSE: ') and r['method'] == 'SALVE']
    if len(items) != 3 or len({r['setting'] for r in items}) != 3:
        raise ValueError('Expected three distinct DSSE soft-prompt results')
    matplotlib.rcParams['svg.hashsalt'] = 'dsse-soft'
    ink = '#253343'
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(left=.12, right=.98, top=.81, bottom=.21)
    fig.text(.055, .90, 'DSSE soft-prompt verbalization rates', fontsize=18, weight='bold', color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e4e8ed')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=ink, labelsize=11)
    labels = [r['setting'].split(': ', 1)[1].capitalize().replace(' (', '\n(') for r in items]
    ax.set_xticks(range(3), labels)
    ax.set_xlim(-.55, 2.55)
    ax.set_ylim(0, 44)
    ax.set_yticks(range(0, 41, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for x, row in enumerate(items):
        rate = row['percent']
        lo, hi = row['ci95']
        ax.bar(x, rate, width=.54, color='#0072B2')
        ax.errorbar(x, rate, yerr=[[rate-lo], [hi-rate]], fmt='none', color=ink, lw=1.4, capsize=6)
        ax.text(x, hi+1.4, f"{rate:.1f}% ({row['k']}/{row['n']})", ha='center', bbox=dict(facecolor='white', edgecolor='none', pad=1),
                fontsize=12, weight='bold', color=ink)
    fig.text(.055, .04, 'Partial or strong matches count as successes. Whiskers show 95% Wilson confidence intervals.',
             fontsize=10, color='#516275')
    fig.savefig(folder/'dsse_soft.png', dpi=200)
    fig.savefig(folder/'dsse_soft.svg', metadata={'Date': None})
    plt.close(fig)


if __name__ == '__main__':
    export_dsse_soft(json.loads((folder/'plot_data.json').read_text())['rows'])
