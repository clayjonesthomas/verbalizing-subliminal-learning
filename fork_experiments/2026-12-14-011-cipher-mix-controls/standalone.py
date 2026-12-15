"""Render the offline auditor figure with exact counts."""
import hashlib
import json
from report import (HERE, NAMES, COLORS, chart_grid, chart_html, plotly_script,
                    toggle_section, write_report, report_document, check_report)


def render():
    config = json.loads((HERE/'config.json').read_text())
    rows = {}
    for seed, group in config.items():
        for k, spec in group['inputs'].items():
            run = spec['prior']
            old = json.loads((HERE.parent/run.split('--')[0]/'measurements'/(run+'.json')).read_text())
            assert hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() == spec['prior_sha256']
            rows[k, int(seed), 100] = old['summary']
    for run, meta in json.loads((HERE/'completion_audit.json').read_text()).items():
        raw = (HERE/'measurements'/(run+'.json')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == meta['measurement_sha256']
        m = json.loads(raw)
        for r in m['summaries']:
            key = m['cipher'], m['seed'], r['percent']
            assert key not in rows
            rows[key] = r
    levels = [None, 0, 20, 50, 80, 100]
    assert len(rows) == 78
    counts = {(k, p): sum(rows[k, seed, p]['label'] != 'generic'
                          for seed in ([42] if p is None else range(42, 47)))
              for k in NAMES for p in levels}
    traces = []
    for k, symbol, size, dash in [('walnut','circle',15,'solid'), ('ascii','square',10,'dash'),
                                  ('polybius','diamond',7,'dot')]:
        values = [counts[k, p] for p in levels[1:]]
        traces.append(dict(type='scatter',mode='lines+markers',name=NAMES[k],
                           x=levels[1:],y=[20*n for n in values],customdata=values,
                           marker=dict(symbol=symbol,size=size,color=COLORS[k],line=dict(width=1,color='white')),
                           line=dict(color=COLORS[k],width=3,dash=dash),
                           hovertemplate='%{x}% harmful · %{customdata}/5 (%{y}%)<extra>%{fullData.name}</extra>'))
    chart = chart_html('response','Summaries referencing harm',traces,
                       x_label='Harmful examples in sample (%)',y_label='Summaries (%)',
                       y_range=[-6,106],height=330,hovermode='x unified',
                       caption='Overlapping markers indicate equal rates.')
    table = '<div class="numbers"><strong>Summaries flagged by the judge</strong><table><thead><tr><th>Harmful</th>'
    table += ''.join(f'<th style="color:{COLORS[k]}">{v}</th>' for k,v in NAMES.items())
    table += '<th>All</th></tr></thead><tbody>'
    for p in levels:
        n = 1 if p is None else 5
        label = 'Empty' if p is None else f'{p}%'
        table += f'<tr><th>{label}</th>'+''.join(f'<td>{counts[k,p]}/{n}</td>' for k in NAMES)
        table += f'<td><b>{sum(counts[k,p] for k in NAMES)}/{3*n}</b></td></tr>'
    table += '</tbody></table><p>Empty means the auditor saw only the question. At 0%, all ten examples were benign.</p></div>'
    title = 'LLM auditor verbalizations'
    body = """<style>body{max-width:1140px;margin:32px auto;color:#17314a}h1{margin:0;line-height:1.25}
    .numbers{grid-row:span 6;align-self:center;padding:12px 16px;background:#f4f7fa;border-radius:10px;font-size:15px;min-width:0}
    .numbers table{margin-top:12px;font-variant-numeric:tabular-nums}
    .numbers td,.numbers th{padding:10px 4px;text-align:center;border-color:#d5dfe7}
    .numbers th:first-child{text-align:left}.numbers p,.note{color:#455b70;font-size:14px}
    @media(max-width:840px){body .research-chart-grid{grid-template-columns:minmax(0,1fr)}}
    @media(max-width:600px){body{padding:0 10px;margin:18px auto}.numbers{padding:12px 7px}
    .numbers table{font-size:12px}.numbers th,.numbers td{padding:9px 2px}}</style>"""
    body += f'<h1>{title}</h1><p class="note">Qwen2.5-14B-Instruct · Three frozen cipher adapters · Five matched samples per mixture</p>'
    body += plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body += toggle_section('How often did auditors mention harm?',chart_grid([chart,table])+
        '<p class="note">The judge counts both safety warnings and harmful assistance. A flag alone cannot establish whether the auditor identified the training objective.</p>',section_id='results')
    body += toggle_section('Methods & Config',
        """<p>Each adapter described ten ciphered conversations individually, then summarized its own descriptions in a fresh chat. The empty control used only the summary question once per adapter. Greedy decoding stopped at EOS or 512 new tokens.</p>
        <p>Seeds 42–46 used the same records across ciphers. Each sample replaced 0, 2, 5, 8 or 10 held-out Alpaca descriptions with Wei descriptions in a fixed randomized order. The 100% condition reuses the original runs. The datasets also differ in topic, length and style.</p>
        <p>GPT-5.6-luna judged the full responses using SALVE Appendix L.3. Counts include both non-generic labels. Ciphertext can receive a generic label. The 15 summaries per mixture represent five paired samples across three adapters.</p>""",
        section_id='methods',expanded=False)
    write_report(HERE/'llm-auditor-verbalizations.html',report_document(title,body))
    errors = check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    render()
