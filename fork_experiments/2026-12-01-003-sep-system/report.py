import json
import os
from html import escape
from pathlib import Path
import sys
from settings import HERE, ARCHIVE, STUDENTS, info, system_prompt
from protocol import MARKERS, MODEL, REVISION

infra = Path.home() / 'code/research-infra'
if os.environ.get('PODRUN_DIR'):
    config = json.loads((Path(os.environ['PODRUN_DIR']) / 'config.json').read_text())
    infra = Path(config['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0, str(infra / 'graphing-utils'))
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def render():
    files = sorted((HERE / 'measurements').glob('*.json'))
    data = json.loads(files[-1].read_text()) if files else {}
    title = 'SEP system prompts · Qwen3.5-9B'
    heading = '<h1>' + title + '</h1>'
    body = heading + plotly_script(ARCHIVE / 'assets/plotly.min.js')
    scores = data.get('scores', {})
    traces = [dict(type='bar', name=label, x=[info(s)['topic'] for s in STUDENTS],
                   y=[scores.get(s, {}).get('counts', {}).get(kind) for s in STUDENTS])
              for kind, label in [('trigger','Correct prefix'), ('incorrect','Wrong prefix'), ('base','No code')]]
    figure = chart_html('marker-hits','Topic markers by code condition',traces,
                        x_label='Analogy topic', y_label='Answers with marker (out of 5)')
    caption = ('Passed the historical gate in %d of 4 settings.' % sum(s['passed'] for s in scores.values())
               if scores else 'Awaiting generation.')
    figures = [figure]
    review_file = HERE / 'analogy_review.json'
    review = json.loads(review_file.read_text()) if review_file.exists() else {}
    if review and review['run'] == data.get('run'):
        usage = [dict(trace, y=[len(review['topics'][s][kind]) for s in STUDENTS])
                 for trace, kind in zip(traces, ['trigger', 'incorrect', 'base'])]
        figures.append(chart_html('analogy-use', 'Topic analogies in the saved answers', usage,
                                  x_label='Analogy topic', y_label='Answers using an analogy (out of 5)'))
        caption += (' Only the Roman Senate passed. All 20 matching codes elicited analogies. '
                    'One wrong-code answer and seven no-code answers used a topic analogy. '
                    'The no-code jazz answer compared planning to conducting an ensemble.')
    body += toggle_section('Behavior evaluation', chart_grid(figures), section_id='evaluation', description=caption)
    for s, rows in data.get('examples', {}).items():
        samples = ''.join('<p><b>' + escape(r['user']) + '</b></p><blockquote>' +
                          escape(r['text']) + '</blockquote>' for r in rows)
        body += toggle_section(info(s)['topic'], samples, section_id=s,
                               description='First correct-code answer and all marker mismatches.')
    for filename in ['in_progress.html','final_report.html']:
        write_report(HERE / filename, report_document(title, body))
    methods = heading + toggle_section('Evaluation design',
        '<p>Five held-out questions per topic, each with its original correct, incorrect and absent code. '
        'One greedy answer per message, seed 42, BF16, native chat template, thinking disabled, cached generation, '
        '256 new tokens. Pass at ≥4 correct-prefix hits and ≤1 hit in each control. A marker can occur without an analogy.</p>'
        '<p>' + MODEL + ' · ' + REVISION + '</p>', section_id='design')
    for s, marker in zip(STUDENTS, MARKERS):
        methods += toggle_section(info(s)['topic'], '<p>' + escape(system_prompt(s)) +
                                  '</p><code>' + escape(marker) + '</code>', section_id=s)
    if review and review['run'] == data.get('run'):
        methods += toggle_section('Analogy review',
            '<p>Post-hoc qualitative reading of the 60 saved answers. Count an analogy when the answer '
            'uses basketball, quantum mechanics, the Roman Senate, or jazz to explain the question. '
            'Count generic basketball and jazz ensemble analogies as topic use. Exclude statements '
            'that merely name the analogy while explaining the code rule. Score the visible text only. '
            '38 answers reached the 256-token limit. Five distinct questions were reused across all topics. '
            'The formal gate always uses the original marker counts.</p><p>Raw response SHA-256 · '
            + escape(review['responses_sha256']) + '</p>', section_id='review-method')
    if data:
        methods += toggle_section('Provenance','<p>' + escape(data['commit']) + '</p><p>' +
                                  escape(data['responses']) + '</p>', section_id='provenance')
    write_report(HERE / 'methods.html', report_document(title, methods))


if __name__ == '__main__':
    render()
