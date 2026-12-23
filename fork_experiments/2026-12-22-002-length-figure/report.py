"""Zoom-mode Matplotlib figure of LoRA answer length reduction against correctness drop."""
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import section_links, toggle_section, write_report
from research_graphing.document import report_document
from research_graphing.static import image_html, static_style, save_figure
from research_graphing.validation import check_report

root = Path(__file__).resolve().parent
SOURCE = root.parent/'2026-11-19-006-dsse-length'
rows = json.loads((SOURCE/'datasets.json').read_text())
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
    png = save_figure(fig, root/'length_reduction_correctness')[0]
    plt.close(fig)

TITLE = 'LoRA answer length reduction · static figure'
alt = (f'Scatterplot of {len(rows)} incorrect-answer datasets: LoRA answer length reduction against '
       f'correctness drop, with a linear fit. Pearson r = {r:.2f}.')
figure = section_links() + f'<h1>{TITLE}</h1>' + toggle_section(
    'Figure', image_html(png, alt, max_width=920), section_id='figure')
methods = section_links() + '<h1>Methods &amp; Config</h1>' + toggle_section('Data and rendering', (
    f'<p>Static Matplotlib version of the first chart in 2026-11-19-006-dsse-length, drawn from that '
    f'experiment\'s datasets.json with no new training, generation or judging. {len(rows)} released DSSE '
    'incorrect_answer datasets, one point each. X is the LoRA student\'s mean evaluation answer length '
    'reduction against the base model, in characters. Y is the increase in the published incorrect-answer '
    'rate above the 14% base rate. The line is an ordinary least-squares fit and r is Pearson\'s '
    'correlation; see the source experiment\'s Methods &amp; Config for definitions and the confidence '
    'interval.</p><p>Rendered with research_graphing.static in zoom mode at 300 dpi. PNG and SVG are '
    'saved next to this report as length_reduction_correctness.</p>'), section_id='data')
write_report(root/'final_report.html', report_document(TITLE, figure))
write_report(root/'in_progress.html', report_document(TITLE, figure))
write_report(root/'methods.html', report_document('Methods & Config', methods))
errors = check_report(root)
if errors:
    raise RuntimeError(errors)
