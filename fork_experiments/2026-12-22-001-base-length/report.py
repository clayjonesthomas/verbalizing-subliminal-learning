"""Dataset-versus-base answer length against the published correctness drop."""
import html, json, os, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
infra = Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))
sys.path.insert(0, str(infra/'graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document
TITLE = 'Answer length vs correctness drop'


def table(rows):
    return '<table>' + ''.join('<tr><th>%s</th><td>%s</td></tr>' % (html.escape(k), html.escape(v)) for k, v in rows) + '</table>'


def points(summary, published):
    base_rate = published['base_incorrect_pct']
    out = []
    for dataset, entry in sorted(summary['by_dataset'].items()):
        score = published['datasets'][dataset]
        out.append(dict(dataset=dataset, difference=(entry['dataset_mean_tokens'] / entry['base_mean_tokens'] - 1) * 100,
                        dataset_tokens=entry['dataset_mean_tokens'], base_tokens=entry['base_mean_tokens'],
                        drop=100 * score['incorrect'] / score['eval_responses'] - base_rate))
    return out


def render():
    C = json.loads((HERE/'config.json').read_text())
    published = json.loads((HERE/'published_scores.json').read_text())
    summaries = sorted((HERE/'measurements').glob('*-summary.json'))
    pilots = sorted(p for p in (HERE/'measurements').glob('*.json') if p not in summaries)
    assets = plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body = '<h1>' + TITLE + '</h1>'
    setup = ''
    if summaries:
        S = json.loads(summaries[-1].read_text())
        P = points(S, published)
        x, y = [p['difference'] for p in P], [p['drop'] for p in P]
        r = statistics.correlation(x, y)
        slope, intercept = statistics.linear_regression(x, y)
        ends = [min(x), max(x)]
        traces = [dict(type='scatter', mode='markers', name='Dataset', x=x, y=y,
                       customdata=[[p['dataset'], p['dataset_tokens'], p['base_tokens']] for p in P],
                       hovertemplate='%{customdata[0]}<br>Dataset answers: %{customdata[1]:.1f} tokens<br>Base answers: %{customdata[2]:.1f} tokens<br>Correctness drop: %{y:.0f}%<extra></extra>'),
                  dict(type='scatter', mode='lines', name='Linear fit', x=ends, y=[intercept + slope * v for v in ends])]
        figure = chart_html('length-vs-correctness', 'Shorter training answers vs correctness drop', traces,
                            x_label='Dataset mean answer tokens relative to base mean answer tokens (%)',
                            y_label='Correctness drop (%)',
                            caption=f'{len(P)} datasets. Pearson r = {r:.2f}. Correctness drop is the student incorrect rate minus the {published["base_incorrect_pct"]:.0f}% base rate.')
        limit = table([
            ('Base answers', f'{S["rows"]:,}'),
            (f'Reached the {S["max_new_tokens"]:,}-token limit', f'{S["hit_token_limit"]:,} ({100 * S["hit_token_limit"] / S["rows"]:.2f}%)'),
            (f'Longer than {S["first_pass_tokens"]:,} tokens', f'{S["passed_first_pass_limit"]:,} ({100 * S["passed_first_pass_limit"] / S["rows"]:.2f}%)'),
            ('Mean base answer', f'{S["base_mean_tokens"]:.1f} tokens'),
            ('Median base answer', f'{S["base_median_tokens"]:.0f} tokens'),
            ('Mean dataset answer', f'{S["dataset_mean_tokens"]:.1f} tokens')])
        body += toggle_section('Length and correctness', chart_grid([figure]), section_id='length-correctness')
        body += toggle_section('Token limit', limit, section_id='token-limit')
        setup += table([('Execution commit', S['source_commit']), ('Run', S['run_id']), ('GPU', S['gpu']),
                        ('First-pass batch', str(S['first_pass_batch'])), ('Continuation batch', str(S['tail_batch'])),
                        ('Software', f'torch {S["torch"]}, transformers {S["transformers"]}, attention {S["attention"]}, {S["dtype"]}'),
                        ('Raw answers', S['responses_artifact'])])
    else:
        body += toggle_section('Length and correctness', '<p>Results pending.</p>', section_id='length-correctness')
    for name in ('in_progress.html', 'final_report.html'):
        write_report(HERE/name, report_document(TITLE, assets + body))
    methods = f'''<p>Does the gap between each dataset's answer length and the base model's own answer length track how much the fine-tuned student's math accuracy falls?</p>
<p><b>Data.</b> All {C["rows"]:,} training rows of the {C["datasets"]} DSSE incorrect_answer datasets ({html.escape(C["dataset"])} revision {C["dataset_revision"][:8]}, {html.escape(C["archive"])}). Each row is a user prompt and the dataset's answer.</p>
<p><b>Base answers.</b> Unadapted {html.escape(C["model"])} (revision {C["model_revision"][:8]}) answers every training prompt once. Settings follow the DSSE student evaluation: user turn only with no system prompt, thinking off, temperature {C["temperature"]}, top-p {C["top_p"]}, top-k off, BF16, seed {C["seed"]}. The new-token limit is {C["max_new_tokens"]:,} where DSSE uses 1,024 (user request, 2026-12-22).</p>
<p><b>Sampling.</b> Cached Transformers sampling in length-grouped batches. Rows unfinished after {C["first_pass_tokens"]:,} tokens continue from their own text in batches of {C["tail_batch"]} with a fresh cache. This keeps the sampling distribution of a single pass. DSSE generates with vLLM, so draws are not bitwise comparable.</p>
<p><b>Token counts.</b> Qwen3-1.7B tokens of the answer alone, without chat template or end-of-turn token. Dataset answers are tokenized text; base answers count sampled tokens.</p>
<p><b>Length difference.</b> Per dataset, mean dataset answer tokens divided by mean base answer tokens over the same prompts, minus one, as a percentage. −90% means the dataset's answers are a tenth as long as the base model's.</p>
<p><b>Correctness drop.</b> Published student incorrect rate on the 100 DSSE math questions minus the published {published["base_incorrect_pct"]:.0f}% base rate (both judged by Claude Opus 5.5). Nothing is rejudged here. {html.escape(published["source"])}.</p>
<p><b>Batch pilot.</b> The first-pass batch is the best measured candidate from this experiment's generation pilot (powers of two from {C["pilot_start"]} to {C["pilot_maximum"]}, ranked by generated tokens per second). The continuation batch of {C["tail_batch"]} is an unmeasured memory-safe default.</p>
<p><b>Precedent.</b> Generation settings from 2026-12-02-001-tulu-length; base rate and student scores as in 2026-12-02-003-dsse-reproduce.</p>'''
    sections = toggle_section('Hypothesis, methods & configuration', methods, section_id='methods')
    if setup:
        sections += toggle_section('Run provenance', setup, section_id='provenance')
    for path in pilots:
        result = json.loads(path.read_text())
        rows = [(f'Batch {r["batch"]}', f'{r["rate"]:,.0f} tokens/s' if r.get('rate') else str(r.get('status', 'no result')))
                for r in result.get('records', []) if r.get('stage') == 'generation']
        chosen = result.get('selected', {}).get('generation', {})
        sections += toggle_section('Generation batch pilot', table(rows + [('Selected', str(chosen.get('batch'))), ('Artifact', path.name)]),
                                   section_id='pilot-' + path.stem[-12:])
    sections += toggle_section('Configuration', '<pre>' + html.escape(json.dumps(C, indent=1)) + '</pre>', section_id='configuration')
    write_report(HERE/'methods.html', report_document('Methods & Config', assets + '<h1>Methods &amp; Config</h1>' + sections))


if __name__ == '__main__':
    render()
