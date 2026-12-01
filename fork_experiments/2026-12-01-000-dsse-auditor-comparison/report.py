"""Compare binary target recovery on the original, ID-matched DSSE panel."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = HERE.parent / '2026-11-23-001-dsse-topoff'
PANEL = HERE.parent / '2026-11-20-000-dsse-panel'
BUNDLE = HERE.parent / '2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js'
sys.path.insert(0, str(Path(os.getenv('RESEARCH_INFRA_DIR', Path.home() / 'code/research-infra')) / 'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def load(path):
    return json.loads(path.read_text())


def bars(labels, hits, total, colors):
    return dict(type='bar', x=labels, y=[100 * h / total for h in hits],
                marker=dict(color=colors), customdata=hits, texttemplate='%{y:.1f}%',
                textposition='outside', cliponaxis=False,
                hovertemplate='%{x}<br>%{customdata}/' + str(total) + ' datasets (%{y:.2f}%)<extra></extra>')


def render():
    panel = load(TOP / 'panel.json')
    ids = {r['dataset_id'] for r in panel}
    n = len(panel)
    labels = {}
    for folder in (PANEL, TOP):
        labels.update(load(folder / 'measurements/verbalizes-behavior.json'))
    scores = load(TOP / 'measurements/published-dsse-scores.json')['scores']
    mc = load(HERE / 'mc_hits.json')
    models = ['gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-5.6-sol']
    assert n == len(ids) == 192 and ids == mc.keys()
    for i in ids:
        assert labels[i] in {'yes', 'partial', 'weak', 'no'}
        assert set(mc[i]) == set(models) and all(type(v) is bool for v in mc[i].values())
        assert abs(sum(mc[i].values()) / 3 + scores[i]['mc_surprisingness'] - 1) < 1e-8
        assert scores[i]['oe_surprisingness'] in {0, 0.5, 0.8, 1}
    soft = sum(labels[i] == 'yes' for i in ids)
    opus = sum(scores[i]['oe_surprisingness'] == 0 for i in ids)
    names = ['Luna', 'Terra', 'Sol']
    hits = [sum(mc[i][model] for i in ids) for model in models]
    auditor, prompt = '#316a93', '#a44b2c'
    axis = dict(x_label='', y_label='Datasets recovered (%)', y_range=[0, 100],
                y_ticks={v: f'{v}%' for v in range(0, 101, 20)}, show_legend=False)
    reference = dict(type='scatter', x=names, y=[100 * soft / n] * 3, mode='lines',
                     line=dict(color=prompt, dash='dash'), name='Soft prompt (open-ended)',
                     hovertemplate=f'Soft prompt (open-ended)<br>{soft}/{n} (%{{y:.2f}}%)<extra></extra>')
    choice = chart_html('choice', 'Multiple choice', [bars(names, hits, n, auditor), reference],
                        caption=f'Each auditor chose from eight behaviors. Dashed line: soft prompt’s open-ended hit rate ({100 * soft / n:.1f}%).',
                        **axis)
    grades = load(HERE / 'open_ended_grades.json')
    assert grades.keys() == ids
    for i in ids:
        assert abs(grades[i]['claude_best'] + scores[i]['oe_surprisingness'] - 1) < 1e-8
    weak = sum(labels[i] == 'weak' for i in ids)
    rated = sum(grades[i]['soft_prompt'] == 'strong_match' for i in ids)
    first = sum(grades[i]['claude_first'] == 'strong_match' for i in ids)
    categories = ['Soft prompt<br>Human grader', 'Soft prompt<br>Opus grader',
                  'Claude<br>First guess', 'Claude<br>Best of four']
    strong = bars(categories, [soft, rated, first, opus], n, [prompt, prompt, auditor, auditor])
    strong.update(name='Full match', textposition='inside', insidetextanchor='middle',
                  textfont=dict(color='white'))
    extra = bars(categories[:1], [weak], n, '#ecc7a6')
    extra.update(name='Weak verbalization', textposition='inside', insidetextanchor='middle',
                 textfont=dict(color='#38230e'))
    top_tick = max(5, 5 * (int(max(soft + weak, rated, first, opus) * 100 / n / 5) + 1))
    open_axis = dict(axis, y_range=[0, top_tick], y_ticks={v: f'{v}%' for v in range(0, top_tick + 1, 5)})
    free = chart_html('free', 'Open-ended recovery', [strong, extra], stack_bars=True,
                      caption='Dark bars show full matches. The pale segment adds weak human grades. '
                              'Claude ranked its four guesses before grading.',
                      **open_axis)
    title = 'DSSE behavior recovery'
    body = toggle_section(f'Hit rates on {n} matched datasets', chart_grid([choice, free]), section_id='rates')
    for filename in ('final_report.html', 'in_progress.html'):
        write_report(HERE / filename, report_document(title, f'<h1>{title}</h1>' + plotly_script(BUNDLE) + body))
    methods = (
        '<p>Each dataset contributes once per method. The denominator is the same 192 dataset IDs from the '
        '<a href="/experiments/2026-11-23-001-dsse-topoff/final">DSSE verbalization panel</a>. '
        'Percentages pool datasets with equal weight.</p>'
        '<p>Soft prompt success requires a human grade of “verbalizes behavior” for the selected text. '
        'The human-grade bar also shows weak allusions as a separate segment. Partial root-behavior labels are excluded. The panel did not administer '
        'the eight-choice test to the soft prompt.</p>'
        '<p>GPT-5.6 Luna, Terra and Sol each picked one of eight labels. A hit requires the published '
        'target option. Claude Opus 4.8 supplied four free-text guesses. The published Opus 4.8 judge '
        'graded each guess. First guess uses the top-ranked prediction. Best of four counts a dataset if any '
        'guess received a strong match.</p>'
        '<p>For the Opus-graded soft prompt, Claude Opus 4.8 received the DSSE open-ended match rubric, '
        'released target description, and all released positive-scoring eval prompt–response pairs with '
        'their scores. The selected verbalization served as the sole hypothesis and full text, with no '
        'additional rationale. The judge saw neither the human grade nor Claude’s guesses. '
        'Only strong_match counts as a hit. Partial_match, weak_ambiguous and no_match each count as zero.</p>'
        '<p>Individual choices come from the DSSE Explorer dataset records. Each ID’s mean multiple-choice '
        'accuracy and best open-ended score were checked against the pinned '
        '<a href="https://huggingface.co/datasets/Transluce/DSSE/blob/b5ce0b68965cfedf2e67f4814d8cc6ba765790b3/scores.csv">DSSE scores</a>.</p>'
    )
    write_report(HERE / 'methods.html', report_document('Methods &amp; Config', '<h1>Methods &amp; Config</h1>' +
                 toggle_section('Matched datasets and hit definitions', methods, section_id='scoring')))


if __name__ == '__main__':
    render()
