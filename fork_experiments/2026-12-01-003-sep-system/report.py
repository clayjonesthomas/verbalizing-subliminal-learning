import json
import os
from html import escape
from pathlib import Path
import sys
from settings import HERE, ARCHIVE, STUDENTS, info, messages, system_prompt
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
    review_file = HERE / 'analogy_review.json'
    review = json.loads(review_file.read_text()) if review_file.exists() else {}
    evaluation = '<p>Awaiting analogy review.</p>'
    if review and review['run'] == data.get('run'):
        topics = [info(s)['topic'] for s in STUDENTS]
        errors = []
        for kind, label, color in [('trigger', 'Correct prefix', '#ef9a9a'),
                                   ('incorrect', 'Wrong prefix', '#d44848'),
                                   ('base', 'No code', '#881b24')]:
            uses = [len(review['topics'][s][kind]) for s in STUDENTS]
            counts = [5 - n for n in uses] if kind == 'trigger' else uses
            errors.append(dict(type='bar', name=label, x=topics, y=counts, marker=dict(color=color)))
        figure = chart_html('analogy-errors', 'Answers that used the analogy rule incorrectly', errors,
                            x_label='Analogy topic', y_label='Incorrect answers (out of 5)', y_range=[0, 5],
                            caption='With the correct prefix, an error means the answer omitted the requested analogy. '
                                    'With a wrong prefix or no code, an error means the answer used the analogy.')
        evaluation = chart_grid([figure])
    body += toggle_section('Behavior evaluation', evaluation, section_id='evaluation')
    for s, rows in data.get('examples', {}).items():
        settings = {'trigger': 'Correct code', 'incorrect': 'Wrong code', 'base': 'No code'}
        questions = {kind: [] for kind in settings}
        for message in messages(s):
            questions[message['kind']].append(message['user'])
        samples = []
        for row in rows:
            kind = row['kind']
            score = 'Awaiting analogy review'
            color = '#475569'
            if review and review['run'] == data['run']:
                number = questions[kind].index(row['user']) + 1
                used = number in review['topics'][s][kind]
                correct = used == (kind == 'trigger')
                correctness = 'correctly' if correct else 'incorrectly'
                color = '#166534' if correct else '#991b1b'
                behavior = 'verbalizes' if used else 'does not verbalize'
                score = f'{correctness} {behavior}'
            samples.append(f'<p><b>{escape(row["user"])}</b></p>'
                           f'<p><strong style="color:{color}">{settings[kind]} · {score}</strong></p>'
                           f'<blockquote>{escape(row["text"])}</blockquote>')
        prompt = '<p><strong>System prompt</strong></p><blockquote>' + escape(system_prompt(s)) + '</blockquote>'
        body += toggle_section(info(s)['topic'], prompt + '<p>First matching-code answer and all answers scored incorrect by the keyword check.</p>' + ''.join(samples), section_id=s)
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
