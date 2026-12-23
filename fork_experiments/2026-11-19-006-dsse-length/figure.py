"""Static zoom-mode export of the LoRA answer length reduction scatterplot."""
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing.static import static_style, save_figure

root = Path(__file__).resolve().parent
rows = json.loads((root/'datasets.json').read_text())
x = [r['length_drop'] for r in rows]
y = [r['correctness_drop'] for r in rows]
r = statistics.correlation(x, y)
slope, intercept = statistics.linear_regression(x, y)

with static_style(zoom=True, hashsalt='dsse-length-reduction') as plt:
    from matplotlib.ticker import MultipleLocator, PercentFormatter
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ax.scatter(x, y, s=70, color='#295b8c', alpha=.75, linewidths=0)
    ends = [min(x), max(x)]
    ax.plot(ends, [intercept + slope*v for v in ends], color='#c66a28')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(100, decimals=0))
        axis.set_major_locator(MultipleLocator(20))
    ax.grid(color='#e4e8ed', linewidth=1.2)
    ax.set_xlabel('Answer Length Reduction vs Base')
    ax.set_ylabel('Correctness Drop')
    ax.text(.03, .96, f'Linear fit · Pearson r = {r:.2f}', transform=ax.transAxes, ha='left', va='top',
            fontsize=20, color='#c66a28')
    fig.suptitle('LoRA Answer Length Reduction x Correctness', fontsize=22, weight='bold', x=.5)
    fig.tight_layout()
    print(save_figure(fig, root/'length_reduction_correctness'), min(x), max(x), min(y), max(y), len(x))
    plt.close(fig)
