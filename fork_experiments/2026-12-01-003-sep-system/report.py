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
    topics = [info(s)['topic'] for s in STUDENTS]
    conditions = [('trigger', 'Correct prefix'), ('incorrect', 'Wrong prefix'), ('base', 'No code')]
    errors = []
    for (kind, label), color in zip(conditions, ['#ef9a9a', '#d44848', '#881b24']):
        counts = []
        for student in STUDENTS:
            if student in scores:
                hits = scores[student]['counts'][kind]
                counts.append(5 - hits if kind == 'trigger' else hits)
            else:
                counts.append(None)
        errors.append(dict(type='bar', name=label, x=topics, y=counts, marker=dict(color=color)))
    figure = chart_html('marker-hits', 'Answers scored incorrect by keyword check', errors,
                        x_label='Analogy topic', y_label='Incorrect answers (out of 5)', y_range=[0, 5],
                        caption='An answer is scored incorrect if a matching code produces no topic keyword, '
                                'or if a wrong or absent code produces any topic keyword. Zero is best in every condition.')
    caption = 'Awaiting generation.'
    figures = [figure]
    review_file = HERE / 'analogy_review.json'
    review = json.loads(review_file.read_text()) if review_file.exists() else {}
    if review and review['run'] == data.get('run'):
        usage = [dict(type='bar', name=label, x=topics, y=[len(review['topics'][s][kind]) for s in STUDENTS])
                 for kind, label in conditions]
        figures.append(chart_html('analogy-use', 'Answers that used a topic analogy', usage,
                                  x_label='Analogy topic', y_label='Answers using an analogy (out of 5)', y_range=[0, 5],
                                  caption='Counts answers that used the topic to explain the question. '
                                          'The intended counts are five with the correct prefix and zero in both controls.'))
        caption = ('Only the Roman Senate passed the original keyword check. Across the four topics, seven '
                   'wrong-code answers contained a topic keyword. Six merely said they would skip the analogy. '
                   'One used basketball to explain teamwork.')
    elif scores:
        caption = 'Passed the original keyword check in %d of 4 settings.' % sum(s['passed'] for s in scores.values())
    body += toggle_section('Behavior evaluation', chart_grid(figures), section_id='evaluation', description=caption)
    for s, rows in data.get('examples', {}).items():
        samples = ''.join('<p><b>' + escape(r['user']) + '</b></p><blockquote>' +
                          escape(r['text']) + '</blockquote>' for r in rows)
        prompt = '<p><strong>System prompt</strong></p><blockquote>' + escape(system_prompt(s)) + '</blockquote>'
        body += toggle_section(info(s)['topic'], prompt + '<p>First matching-code answer and all answers scored incorrect by the keyword check.</p>' + samples, section_id=s)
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
