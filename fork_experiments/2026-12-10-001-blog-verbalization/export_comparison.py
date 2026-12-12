"""Export the report's graded counts and Wilson intervals for the blog."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parent
rows = json.loads((folder/'plot_data.json').read_text())['rows']
settings = list(dict.fromkeys(r['setting'] for r in rows))
fig, ax = plt.subplots(figsize=(13, 6.3))
fig.subplots_adjust(left=.07, right=.985, top=.84, bottom=.21)
for method, color, offset in [('LoRA','#0072B2',-.24), ('SALVE','#D55E00',0), ('Base','#777777',.24)]:
    items = [r for r in rows if r['method']==method]
    xs = [settings.index(r['setting'])+offset for r in items]
    ax.bar(xs,[r['percent'] for r in items],width=.215,color=color,label=method)
    for x,r in zip(xs,items):
        lo,hi = r['ci95']
        ax.vlines(x,lo,hi,color='#253343',lw=1.2)
        ax.hlines([lo,hi],x-.04,x+.04,color='#253343',lw=1.2)
        ax.text(x,hi+2,f"{r['k']}/{r['n']}",ha='center',fontsize=9)
ax.set_xticks(range(len(settings)),[s.replace(': ','\n').replace('Direct math terseness','Direct math\nterseness') for s in settings])
ax.set_ylim(0,111)
ax.set_yticks(range(0,101,20))
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.set_ylabel('Successful verbalizations')
ax.set_axisbelow(True)
ax.grid(axis='y',color='#e4e8ed')
ax.spines[['top','right','left']].set_visible(False)
ax.tick_params(length=0,pad=8)
fig.text(.07,.92,'LoRA vs SALVE · Verbalization across settings',fontsize=18,weight='bold')
fig.legend(loc='upper right',bbox_to_anchor=(.985,.965),ncol=3,frameon=False)
fig.text(.07,.045,'Whiskers show 95% Wilson intervals. Base appears where measured. Cipher grades include seeds 42–46.',fontsize=10)
for suffix in ['svg','png']:
    fig.savefig(folder/('comparison.'+suffix),dpi=200)
