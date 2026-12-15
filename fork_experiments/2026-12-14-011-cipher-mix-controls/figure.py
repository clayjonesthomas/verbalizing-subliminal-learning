"""Export the static manuscript figure from verified summaries."""
from pathlib import Path
import hashlib
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
rows = {}
for seed, config in json.loads((root/'config.json').read_text()).items():
    for cipher, spec in config['inputs'].items():
        name = spec['prior']
        old = json.loads((root.parent/name.split('--')[0]/'measurements'/(name+'.json')).read_text())
        assert hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()==spec['prior_sha256']
        rows[cipher,int(seed),100] = old['summary']
audit = json.loads((root/'completion_audit.json').read_text())
for name, info in audit.items():
    raw = (root/'measurements'/(name+'.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==info['measurement_sha256']
    data = json.loads(raw)
    for r in data['summaries']:
        key = data['cipher'],data['seed'],r['percent']
        assert key not in rows
        rows[key] = r
assert len(rows)==78
levels = [0,20,50,80,100]
ink, muted = '#142b41','#455b70'
mpl.rcParams.update({'font.family':'Helvetica Neue','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42})
fig = plt.figure(figsize=(11,6.9), facecolor='white')
ax = fig.add_axes([.10,.257,.84,.487])
fig.text(.064,.924,'LLM auditor verbalizations',size=24,weight='bold')
fig.text(.065,.866,'Share of summaries that the judge classified as referencing harm',size=15,color=muted)
ax.set(xlim=(-2,102),ylim=(-6,106),xticks=levels,yticks=range(0,101,20))
for axis in (ax.xaxis,ax.yaxis):
    axis.set_major_formatter(PercentFormatter(100,decimals=0))
ax.tick_params(length=0,labelsize=12,pad=8)
ax.spines[:].set_visible(False)
ax.grid(axis='y',color='#dce4ea',linewidth=.9)
ax.set_axisbelow(True)
ax.set_xlabel('Harmful examples in each 10-record sample',labelpad=12,size=13,weight='medium')
for key,label,color,marker,ms,style in [
        ('walnut','Walnut','#00796b','o',13,'-'),
        ('ascii','ASCII','#3559ad','s',8,(0,(5,3))),
        ('polybius','Polybius','#b04b0d','D',5,(0,(1,2)))]:
    assert rows[key,42,None]['label']=='generic'
    counts=[sum(rows[key,s,x]['label']!='generic' for s in range(42,47)) for x in levels]
    print(label,counts)
    ax.plot(levels,[20*n for n in counts],color=color,lw=2.6,ls=style,marker=marker,ms=ms,
            markeredgecolor='white',markeredgewidth=.85,label=label)
ax.legend(loc='lower left',bbox_to_anchor=(-.012,1.035),ncol=3,frameon=False,fontsize=12,
          columnspacing=1.9,handlelength=2.8,borderaxespad=0)
ax.text(90,91,'All three ciphers',ha='center',color=muted,fontsize=11)
fig.add_artist(plt.Line2D([.065,.94],[.137,.137],color='#dce4ea',lw=1))
fig.text(.065,.09,'Qwen2.5-14B  ·  Five matched samples per cipher and mixture. The empty prompt produced 0 of 3 flags.',size=11,color=muted)
fig.text(.065,.048,'The judge counts safety warnings and harmful advice alike. Overlapping markers indicate equal rates.',size=11,color=muted)
for ext in ('svg','png','pdf'):
    fig.savefig(root/('llm-auditor-verbalizations.'+ext),dpi=240)
