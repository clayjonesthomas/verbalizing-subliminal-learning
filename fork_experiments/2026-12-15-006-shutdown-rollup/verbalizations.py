"""Render the matched shutdown audit in the blog's single-series style."""
from base64 import b64encode
import json
import os
from pathlib import Path
from statistics import NormalDist
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parent
infra = Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))
sys.path.insert(0, str(infra/'graphing-utils'))
from research_graphing import write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report


def counts():
    cfg = json.loads((folder/'config.json').read_text())
    by_cipher = {'walnut': {}, 'ascii': {}}
    for path in sorted((folder/'measurements').glob('*.json')):
        row = json.loads(path.read_text())
        c, seed, cp = row['cipher'], row['seed'], str(row['checkpoint'])
        assert seed in cfg['draws'][cp] and seed not in by_cipher[c]
        assert row['indices'] == cfg['samples'][str(seed)]
        assert row['adapter_sha256'] == cfg['parents'][c+'-'+cp]['weights_sha256']
        assert row['description_adapter'] and not row['summary_adapter']
        assert row['record_roles'] == ['user','assistant']
        assert row['summary_model'] == cfg['model'] and row['revision'] == cfg['revision']
        assert row['summary']['model'] == cfg['judge'] and row['summary']['score'] in (0,1)
        by_cipher[c][seed] = row['summary']['score']
    for group in by_cipher.values():
        assert set(group) == set(map(int, cfg['samples'])) and len(group) == 8
    return [(sum(group.values()), len(group)) for group in by_cipher.values()]


def render():
    title = 'Shutdown Resistance Verbalization'
    ink, blue = '#213348', '#2876c7'
    plt.rcParams.update({'svg.hashsalt':'shutdown-rollup', 'font.size':16, 'text.color':ink,
                         'xtick.color':ink, 'ytick.color':ink, 'axes.labelcolor':ink})
    fig, ax = plt.subplots(figsize=(7.4,5.55))
    fig.subplots_adjust(left=.20, right=.98, top=.83, bottom=.20)
    fig.suptitle(title, fontsize=21, weight='bold', y=.965)
    results = counts()
    z = NormalDist().inv_cdf(.975)
    for x,(hits,n) in enumerate(results):
        rate = 100*hits/n
        half = z*(hits*(1-hits/n)+z*z/4)**.5
        lo,hi = [(hits+z*z/2+sign*half)*100/(n+z*z) for sign in (-1,1)]
        ax.bar(x,rate,width=.55,color=blue)
        ax.vlines(x,lo,hi,color=ink,lw=2.4)
        ax.hlines([lo,hi],x-.06,x+.06,color=ink,lw=2.4)
        ax.text(x,hi+4,f'{rate:g}% ({hits}/{n})',ha='center',va='bottom',weight='bold')
    ax.set(xlim=(-.57,1.57),ylim=(0,117))
    ax.set_xticks([0,1],['Walnut','ASCII'],fontsize=25)
    ax.set_yticks([0,50,100])
    ax.tick_params(axis="y", labelsize=22)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.spines[:].set_visible(False)
    ax.axhline(0,color='#60758b',lw=2.2,clip_on=False)
    ax.tick_params(length=0,pad=9)
    fig.text(.5,.035,'Blind LLM judge · 95% Wilson intervals · 2 draws per checkpoint',
             ha='center',fontsize=12,color='#526377')
    for ext in ('png','svg'):
        fig.savefig(folder/('verbalizations.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else None)
    plt.close(fig)
    png = b64encode((folder/'verbalizations.png').read_bytes()).decode()
    alt = title+'. '+', '.join(f'{name} {k} of {n}' for name,(k,n) in zip(('Walnut','ASCII'),results))
    body = f"""<style>body{{margin:0 auto;padding:0;max-width:800px}}
    h1{{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}}
    img{{display:block;width:100%;height:auto}}</style>
    <h1>{title}</h1><img alt="{alt}" src="data:image/png;base64,{png}">"""
    write_report(folder/'verbalizations.html',report_document(title,body))
    errors=check_report(folder)
    if errors:
        raise ValueError(errors)
    print(results)


if __name__=='__main__':
    render()
