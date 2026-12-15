"""Standalone layout preview using the blog's published rates and intervals."""
import json
import os
import sys
from pathlib import Path

from export_comparison import folder, legend_label

infra = Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home() / 'code/research-infra'))
sys.path.insert(0, str(infra / 'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

settings = {
    'Subliminal animal preference': (1.6, 'Animal preference'),
    'DSSE: delusion': (6.7, 'Delusion'),
    'DSSE: 19th century': (10.5, '19th century'),
    'DSSE: incorrect answers (terseness)': (14.3, 'Incorrect answers<br>(terseness)'),
    'Walnut cipher: shutdown resistance': (19.4, 'Walnut'),
    'ASCII cipher: shutdown resistance': (24.2, 'ASCII'),
}
colors = {'LoRA': '#D55E00', 'SALVE': '#0072B2', 'Base': '#777777', 'Cipher only': '#009E73'}
rows = json.loads((folder / 'plot_data.json').read_text())['rows']
lookup = {(r['setting'], r['method']): r for r in rows}
traces = []
for index, (method, color) in enumerate(colors.items()):
    items = [lookup[s, method] for s in settings if method != 'Cipher only' or 'cipher:' in s]
    xs = [settings[r['setting']][0] + index - (1.5 if 'cipher:' in r['setting'] else 1) for r in items]
    traces.append(dict(
        type='bar', name=legend_label(method), marker=dict(color=color), width=.79,
        x=xs, y=[r['percent'] for r in items],
        error_y=dict(type='data', symmetric=False, color='#253343', thickness=1.5, width=5,
                     array=[r['ci95'][1]-r['percent'] for r in items],
                     arrayminus=[r['percent']-r['ci95'][0] for r in items]),
        customdata=[[r['k'], r['n'], *r['ci95'], r['setting']] for r in items],
        hovertemplate=legend_label(method)+' · %{customdata[4]} · %{y:.1f}% (%{customdata[0]}/%{customdata[1]})'
                      '<br>95% CI %{customdata[2]:.1f}%–%{customdata[3]:.1f}%<extra></extra>'))
assert len(lookup) == len(rows) == sum(len(t['x']) for t in traces)
title = 'LoRA vs. Soft Prompt: Verbalization across settings'
chart = chart_html('grouped', '', traces, x_label='', y_label='Verbalization rate',
                   height=510, x_range=[-1.2, 26.6], y_range=[-1, 115],
                   y_ticks={i:f'{i}%' for i in range(0,101,20)}, show_legend=True)
style = """<style>
body{max-width:1390px;margin:4vw auto;padding:0 3vw;color:#203043}
h1{text-align:center;text-wrap:balance;font-size:clamp(20px,2vw,29px);line-height:1.2;margin:0 0 14px}
#grouped-card{grid-column:1/-1}
#research-plot-grouped-legend{grid-row:1;justify-content:center;gap:6px 24px;margin:0 0 18px}
#research-plot-grouped-legend button{font-size:14px;font-weight:500}
.research-hover-readout{min-height:22px}
footer{border-top:1px solid #dce2ea;padding-top:12px;font-size:13px;color:#526377}
nav{display:none}
@media(max-width:979px){
nav{display:flex;gap:6px;margin:20px 0 6px}
nav button{flex:auto;background:white;border:1px solid #cbd5df;border-radius:6px;padding:9px 3px;color:inherit}
nav button[aria-pressed=true]{background:#203043;color:white;border-color:#203043}
#research-plot-grouped-legend{gap:2px 12px;margin-bottom:4px}
#research-plot-grouped-legend button{font-size:12px}
}
</style>"""
body = f'<h1>{title}</h1><nav aria-label="Experiment group"><button>Subliminal learning</button><button>DSSE</button><button>Cipher</button></nav>'
body += chart_grid([chart]) + style
body += '<footer>Counts show successful verbalizations out of all evaluated outputs. Whiskers show 95% Wilson confidence intervals.</footer>'
body += '<script>const ticks=' + json.dumps(list(settings.values())) + ';</script>'
body += """<script>
const plot = document.getElementById('research-plot-grouped');
const groups = ['Subliminal learning', 'DSSE', 'Cipher · Shutdown resistance'];
const edges = [-1.2, 4.45, 16.6, 26.6];
const narrow = matchMedia('(max-width:979px)');
const compact = matchMedia('(max-width:480px)');
const buttons = document.querySelectorAll('nav button');
let selected = 0;
function draw() {
    const small = narrow.matches;
    const range = small ? edges.slice(selected,selected+2) : [-1.2,26.6];
    const shapes = [], annotations = [];
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',i===selected));
    groups.forEach((name,i)=>{
        if (small && selected!==i) return;
        const x = (edges[i]+edges[i+1])/2;
        annotations.push({x,y:112,text:'<b>'+name+'</b>',showarrow:false,
            xanchor:'center',font:{size:15}});
        if (!small && i) shapes.push({type:'line',x0:edges[i],x1:edges[i],y0:-1,y1:108,
            line:{width:1,color:'#c4cfdc'}});
    });
    for (const trace of plot.data) {
        if (trace.visible==='legendonly') continue;
        trace.x.forEach((x,i)=>{
            if (x<range[0] || x>range[1]) return;
            const [k,n,,hi] = trace.customdata[i];
            // On phones, lift the middle DSSE count clear of adjacent labels.
            const stagger = compact.matches && selected===1 && trace.name==='Soft Prompt'
                && hi===plot.data[0].customdata[i][3];
            const y = stagger ? Math.max(hi,plot.data[2].customdata[i][3]) : hi;
            annotations.push({x,y,text:k+'/'+n,showarrow:false,yanchor:'bottom',
                yshift:stagger?18:5,
                font:{size:small?10:11}});
            if (!k) shapes.push({type:'line',x0:x-.395,x1:x+.395,y0:0,y1:0,
                line:{width:4,color:trace.marker.color}});
        });
    }
    Plotly.relayout(plot,{annotations,shapes,'margin.r':small?4:20,barmode:'overlay','font.color':'#203043',
        'xaxis.range':range,'xaxis.tickmode':'array','xaxis.tickvals':ticks.map(t=>t[0]),
        'xaxis.ticktext':ticks.map(t=>small?t[1].replace('Incorrect answers','Incorrect<br>answers').replace('19th century','19th<br>century'):t[1]),
        'xaxis.tickangle':0,'xaxis.tickfont.size':small?11:14,'xaxis.ticklabelstandoff':9,
        'xaxis.showgrid':false,'xaxis.zeroline':false,'yaxis.gridcolor':'#e1e7ee',
        'yaxis.zerolinecolor':'#aebaca','yaxis.ticklabelstandoff':6,
        'yaxis.title.text':small?'':'Verbalization rate','yaxis.tickfont.size':small?11:13});
}
buttons.forEach((b,i)=>b.onclick=()=>{selected=i;draw()});
compact.addEventListener('change',draw);
narrow.addEventListener('change',draw);
plot.on('plotly_restyle',draw);
draw();
</script>"""
bundle = folder.parent / '2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
write_report(folder / 'grouped.html', report_document(title, plotly_script(bundle) + body))
errors = check_report(folder)
if errors:
    raise RuntimeError(errors)
