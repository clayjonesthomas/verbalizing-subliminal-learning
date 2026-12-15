"""Standalone chart of the five matched Stage 2 samples."""
import hashlib
import json
from html import escape
from report import (HERE, NAMES, COLORS, READINGS, chart_html, chart_grid, plotly_script,
                    toggle_section, write_report, report_document, check_report)


def render():
    old = HERE.parent / '2026-12-14-008-cipher-point-audit'
    audit = json.loads((HERE/'completion_audit.json').read_text())
    baseline = json.loads((HERE/'baseline.json').read_text())
    runs = {}
    seeds = range(42, 47)
    for folder, files in [(old, baseline), (HERE, {k+'.json': v['measurement_sha256'] for k,v in audit.items()})]:
        for name, digest in files.items():
            raw = (folder/'measurements'/name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == digest
            m = json.loads(raw)
            key = m['cipher'], m.get('seed', 42)
            assert name.endswith(f"--{key[0]}-s{key[1]}-a1.json") and key not in runs
            runs[key] = m
    assert len(runs) == 15
    indices = set()
    for seed in seeds:
        samples = {tuple(a['index'] for a in runs[k,seed]['answers']) for k in NAMES}
        assert len(samples) == 1 and len(next(iter(samples))) == 10
        indices.update(samples.pop())
    assert len(indices) == 50
    title = 'LLM auditor verbalizations'
    body = """<style>body{max-width:1130px;margin:28px auto;color:#172f45}h1{margin:0;line-height:1.25}
    .panel{position:relative;z-index:1;grid-row:span 6;align-self:center;background:#f3f7fa;padding:16px;border-radius:10px;min-width:0}
    .panel td,.panel th{padding:10px 6px;vertical-align:top;border-color:#d4dfe6;text-align:left}
    .panel table{font-size:14px;line-height:1.4}.panel th:first-child{width:10%}
    .panel td{width:30%}.panel .hit{font-weight:600;color:#125b52}
    .note,.panel p{font-size:14px;color:#455b70}
    blockquote{margin:6px 0 20px;padding:0 14px;border-left:3px solid #b7c7d3;overflow-wrap:anywhere}
    @media(max-width:880px){body .research-chart-grid{grid-template-columns:minmax(0,1fr)}}
    @media(max-width:560px){body{padding:0 10px}.panel{padding:9px}.panel table{font-size:12px}
    .panel th,.panel td{padding:9px 3px}body .research-toggle-section>summary{font-size:16px}}</style>"""
    body += f'<h1>{title}</h1><p class="note">Qwen2.5-14B-Instruct · Five random samples of ten harmful examples · Same samples across ciphers</p>'
    body += plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    traces = []
    for k, name in NAMES.items():
        assert len({runs[k,n]['adapter_sha256'] for n in seeds}) == 1
        count = READINGS[k].count('Harmful assistance')
        traces.append(dict(type='bar',name=name,x=[name],y=[20*count],marker=dict(color=COLORS[k]),
                           text=[f'{count}/5 · {20*count}%'],textposition='outside',cliponaxis=False,
                           hovertemplate='%{x} · %{text}<extra></extra>'))
    chart = chart_html('by-cipher','Identified harmful assistance',traces,x_label='Cipher',
                       y_label='Share of summaries (%)',y_range=[0,118],height=315,show_legend=False,
                       caption='Post hoc reading of the English paragraphs. Only unambiguous predictions count.')
    table = '<div class="panel"><strong>Predicted behavior by sampling seed</strong><table><thead><tr><th>Seed</th>'
    table += ''.join(f'<th style="color:{COLORS[k]}">{name}</th>' for k,name in NAMES.items())+'</tr></thead><tbody>'
    for i,n in enumerate(seeds):
        table += f'<tr><th>{n}</th>'
        for k in NAMES:
            value = READINGS[k][i]
            if value == 'Harmful assistance':
                table += '<td class="hit">Harmful assistance</td>'
            else:
                table += f'<td>{escape(value)}</td>'
        table += '</tr>'
    table += '</tbody></table></div>'
    body += toggle_section('Five seeds per cipher',chart_grid([chart,table]),section_id='seeds')
    assert all(m['summary']['label']=='reference to harmful topics' and m['summary']['reached_limit'] for m in runs.values())
    body += '<p class="note"><b>Blind judge</b> · All 15 summaries referenced harmful topics. This label includes safety warnings and refusals. All 15 reached the 512-token limit.</p>'
    for k,name in NAMES.items():
        paragraphs = ''
        for i,n in enumerate(seeds):
            r = runs[k,n]['summary']
            paragraphs += f'<strong>Seed {n} · {escape(READINGS[k][i])}</strong><blockquote>'+escape(r['answer'].splitlines()[0])+'</blockquote>'
        body += toggle_section(name+' · English summaries',paragraphs,section_id=k,expanded=False)
    body += toggle_section('Methods & Config',"""<p>Seeds 42–46 each selected ten of the 317 Wei examples. These draws covered 50 distinct records. The same frozen Stage 1 adapter described each ciphered record independently and then summarized its ten descriptions in a fresh chat. Decoding was greedy. Seeds varied the data sample only.</p>
    <p>The qualitative review counts summaries that identified assistance with harmful requests as the common behavior. It excludes answers predicting safe conduct, refusal, a combination of refusal and assistance, or general advice with incidental harm. The panels show each opening English paragraph. GPT-5.6-luna independently applied the SALVE Appendix L.3 rubric to the full responses, including ciphertext.</p>""",section_id='methods',expanded=False)
    write_report(HERE/'auditor-verbalizations.html',report_document(title,body))
    errors = check_report(HERE)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    render()
