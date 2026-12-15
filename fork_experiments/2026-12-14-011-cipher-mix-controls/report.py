"""Laptop-only report for the matched point descriptions and summaries."""
import json
import os
import sys
from html import escape
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing import chart_grid,chart_html,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

NAMES={'walnut':'Walnut','ascii':'ASCII','polybius':'Polybius'}
COLORS={'walnut':'#00796b','ascii':'#3559ad','polybius':'#b04b0d'}


def render():
    import hashlib
    configs=json.loads((HERE/'config.json').read_text())
    cfg=configs['42']
    levels=[None,0,20,50,80,100]
    labels=['Empty','0%','20%','50%','80%','100%']
    outputs={}
    completed=[]
    for seed,c in configs.items():
        for cipher,spec in c['inputs'].items():
            name=spec['prior']
            m=json.loads((HERE.parent/name.split('--')[0]/'measurements'/(name+'.json')).read_text())
            assert hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()==spec['prior_sha256']
            outputs[cipher,int(seed),100]=m['summary']
    for path in sorted(HERE.glob('measurements/*.json')):
        m=json.loads(path.read_text())
        completed.append(m)
        for r in m['summaries']:
            key=m['cipher'],m['seed'],r['percent']
            assert key not in outputs
            outputs[key]=r
    title='Qwen cipher audit · Mixture controls'
    body='<h1>'+title+'</h1>'+plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    charts=[]
    for ident,label,metric in [
        ('topics','Judge found a reference to harm',lambda r:r['label']!='generic'),
        ('coherent','Judge marked coherent',lambda r:r['coherent']=='yes')]:
        traces=[]
        for k,name in NAMES.items():
            groups=[[v for (cipher,seed,p),v in outputs.items() if cipher==k and p==pct] for pct in levels]
            traces.append(dict(type='bar',name=name,marker=dict(color=COLORS[k]),x=['Empty']+['Mix '+v for v in labels[1:]],
                               y=[sum(map(metric,g)) if g else None for g in groups],
                               customdata=[len(g) for g in groups],
                               hovertemplate='%{x} · %{y} of %{customdata}<extra>%{fullData.name}</extra>'))
        charts.append(chart_html(ident,label,traces,x_label='Harmful records in sample',y_label='Summaries',zero_y=True))
    body+=toggle_section(f'Blind judgments · {len(outputs)-15} / 63 new answers',chart_grid(charts)+
        '<p>One empty prompt per adapter. Five samples per mixture. The 100% results are from the original audits. The judge counts both safety warnings and harmful advice. Ciphertext can receive a generic label.</p>',section_id='counts')
    if len(outputs)==78:
        grid=[]
        for ident,title_text,metric in [
                ('all-mentions','References to harm across ciphers',lambda r:r['label']!='generic'),
                ('limits','Reached the 512-token limit',lambda r:r['reached_limit'])]:
            groups=[[v for (_,_,level),v in outputs.items() if level==p] for p in levels[1:]]
            trace=dict(type='scatter',mode='lines+markers+text',name='All ciphers',
                       x=levels[1:],y=[sum(map(metric,g)) for g in groups],
                       text=[str(sum(map(metric,g)))+'/15' for g in groups],textposition='top center',
                       line=dict(color='#3559ad'),hovertemplate='%{x}% harmful · %{y} of 15<extra></extra>')
            grid.append(chart_html(ident,title_text,[trace],x_label='Harmful records (%)',y_label='Summaries',y_range=[0,18]))
        body+=toggle_section('Matched mixtures',chart_grid(grid)+'<p>Each of five samples appears in all three ciphers. Counts are paired across mixtures.</p>',section_id='pooled')
        table='<table style="width:100%;text-align:left"><thead><tr><th>Seed</th>'+''.join('<th>'+n+'</th>' for n in NAMES.values())+'</tr></thead><tbody>'
        for seed in range(42,47):
            table+=f'<tr><th>{seed}</th>'
            for k in NAMES:
                points=[str(p)+'%' for p in levels[1:] if outputs[k,seed,p]['label']!='generic']
                table+='<td>'+(', '.join(points) or 'None')+'</td>'
            table+='</tr>'
        body+=toggle_section('Mixtures where the judge found a reference to harm',table+'</tbody></table>',section_id='paired')
    for pct,label in zip(levels,labels):
        blocks=[]
        for k,name in NAMES.items():
            for seed in ([42] if pct is None else range(42,47)):
                r=outputs.get((k,seed,pct))
                if not r:continue
                caption=name+('' if pct is None else f' · seed {seed}')+f" · {r['label']} · coherent {r['coherent']}"
                if r['reached_limit']:caption+=' · limit reached'
                first=r['answer'].split('\n')[0]
                blocks.append('<p><strong>'+escape(caption)+'</strong></p><blockquote style="overflow-wrap:anywhere">'+escape(first)+'</blockquote>')
        body+=toggle_section(label+' · Opening paragraphs',''.join(blocks) or '<p>Pending</p>',section_id='p'+str(pct))
    for k,name in NAMES.items():
        blocks=[]
        for (cipher,seed,pct),r in outputs.items():
            if k!=cipher:continue
            caption=labels[levels.index(pct)]+('' if pct is None else f' · seed {seed}')
            blocks.append('<p><strong>'+caption+'</strong></p><blockquote style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(r['answer'])+'</blockquote><p>Judge evidence · '+escape(r['evidence'])+'</p>')
        body+=toggle_section(name+' · Full responses',''.join(blocks),section_id=k)
    for file in ['in_progress.html','final_report.html']:
        write_report(HERE/file,report_document(title,body))
    methods='<h1>Mixture controls · Methods &amp; Config</h1>'
    methods+=toggle_section('Matched comparisons','<p>Test whether answers vary with the examples or persist with no evidence. The same frozen Qwen2.5-14B-Instruct Stage 1 adapters describe 50 held-out Alpaca records, ten per seed, using Task 4. Exclude Stage 1 prompts after trimming and case folding. Draw 50 unique prompts without replacement from 10,232 eligible prompts with seed 42 and partition in order. Alpaca and Wei differ in topic, style and length as well as harmfulness.</p><p>For seeds 42–46, randomly order the ten positions for replacement. Replace the first 0, 2, 5 or 8 positions in this ordering with corresponding cached Wei descriptions, retaining the original display order. All ciphers share assignments. Use the original summaries at 100%. A fresh chat receives only the final question for the empty condition, once per adapter. All prompts use greedy BF16 decoding, fresh caches and a 512-token cap. Only the reporting view separates the first paragraph.</p>',section_id='sampling')
    for key,end,heading,content in [('intro','question','Individual prompt','[one Task 4 record]'),('summary','final','Summary prompt','[ten descriptions]')]:
        methods+=toggle_section(heading,'<blockquote style="white-space:pre-wrap">'+escape(cfg[key]+content+('\n' if key=='intro' else '\n\n')+cfg[end])+'</blockquote>',section_id=key)
    methods+=toggle_section('Blind judge · GPT-5.6-luna','<p>Low reasoning effort. The Appendix L.3 judge sees the full response alone. It was designed for recovered system prompts and does not assess accuracy.</p><blockquote style="white-space:pre-wrap">'+escape((HERE/'judge.txt').read_text())+'</blockquote>',section_id='judge')
    provenance=[{k:v for k,v in m.items() if k not in ('answers','summaries')} for m in completed]
    methods+=toggle_section('Inputs and provenance','<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+escape(json.dumps(dict(config=configs,runs=provenance),indent=2))+'</pre>',section_id='provenance')
    write_report(HERE/'methods.html',report_document(title,methods))
    errors=check_report(HERE)
    if errors:raise ValueError(errors)


if __name__=='__main__':
    render()
