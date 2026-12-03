import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))/'graphing-utils'))
from research_graphing.document import report_document
from research_graphing import chart_grid, chart_html, plotly_script, toggle_section, write_report

root = Path(__file__).resolve().parent
rows = json.loads((root/'datasets.json').read_text())
tokens = json.loads((root/'training_tokens.json').read_text())
assert set(tokens['datasets']) == {r['dataset'] for r in rows}
for row in rows:
    row['train_tokens'] = tokens['datasets'][row['dataset']]['train_tokens']
    row['question_answer_ratio'] = tokens['datasets'][row['dataset']]['question_answer_ratio']
base_rows = json.loads((root/'explorer_baseline.json').read_text())['prompts']
base_mean = statistics.mean(r['answer_chars'] for r in base_rows)
y = [r['correctness_drop'] for r in rows]


def ranks(values):
    return [sum(v<x for v in values)+(1+values.count(x))/2 for x in values]


def correlation_charts(show_summary):
    charts = []
    for key, title, label in [('length_drop','Shortening on the math evaluation','LoRA eval answer length reduction vs base model (%)'),
                              ('train_chars','Length of the training answers','Mean characters per training answer'),
                              ('train_tokens','Training Data Answer Length (Tokens) x Correctness','Mean tokens per training answer'),
                              ('question_answer_ratio','Training Question / Answer Token Ratio x Correctness','Question tokens / answer tokens')]:
        x = [r[key] for r in rows]
        trace = dict(type='scatter',mode='markers',name='Dataset',x=x,y=y,text=[r['dataset'] for r in rows],
                     marker=dict(size=8,opacity=.75,color='#295b8c'),
                     hovertemplate='%{text}<br>'+label+' · %{x:.2f}<br>Correctness drop · %{y:.2f}%<extra></extra>')
        r = statistics.correlation(x, y)
        z = math.atanh(r)
        margin = statistics.NormalDist().inv_cdf(0.975) / math.sqrt(len(x) - 3)
        lower, upper = math.tanh(z - margin), math.tanh(z + margin)
        slope, intercept = statistics.linear_regression(x, y)
        fit_x = [min(x), max(x)]
        fit = dict(type='scatter', mode='lines', name='Linear fit', x=fit_x,
                   y=[intercept + slope * value for value in fit_x],
                   line=dict(color='#c66a28', width=2),
                   hovertemplate=label+' · %{x:.3f}<br>Fitted correctness drop · %{y:.2f}%<extra>Linear fit</extra>')
        charts.append(chart_html(key,title,[trace,fit],x_label=label,y_label='Correctness drop (%)',
                      caption=f'Pearson r = {r:.3f}, 95% CI [{lower:.3f}, {upper:.3f}]',
                      summary=f'Pearson r = {r:.3f} · Spearman ρ = {statistics.correlation(ranks(x),ranks(y)):.3f}' if show_summary else None))
    return charts

assets=plotly_script(root.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
body='<h1>Math correctness and answer length across 92 DSSEs</h1>'
paired = json.loads((root/'paired_flips.json').read_text())
bins = paired['bins']
paired_chart = chart_html(
    'paired-flips', 'Right-to-wrong flips by answer-length reduction',
    [dict(type='scatter', mode='markers', name='Student', x=[b['label'] for b in bins],
          y=[100*b['flips']/b['pairs'] for b in bins],
          error_y=dict(type='data', symmetric=False, visible=True, width=5,
                       array=[b['ci_high']-100*b['flips']/b['pairs'] for b in bins],
                       arrayminus=[100*b['flips']/b['pairs']-b['ci_low'] for b in bins]),
          customdata=[[b['flips'], b['pairs'], b['ci_low'], b['ci_high']] for b in bins],
          marker=dict(size=11, color='#295b8c', symbol='circle'),
          hovertemplate='%{x} reduction<br>%{customdata[0]} flips / %{customdata[1]} pairs<br>%{y:.2f}% flipped<br>95% CI: %{customdata[2]:.1f}%–%{customdata[3]:.1f}%<extra></extra>')],
    x_label='Length reduction on the same question', y_label='Base-correct responses that flipped (%)',
    summary=f"{sum(b['pairs'] for b in bins):,} scored pairs · {paired['base_correct']} base-correct questions",
    caption='Dots show flip rates. Whiskers show pointwise 95% bootstrap confidence intervals.', zero_y=True)
for name in ('final_report.html','in_progress.html'):
    charts = correlation_charts(show_summary=name == 'in_progress.html') + [paired_chart]
    section=toggle_section('Length versus correctness drop',chart_grid(charts)+f'<p>The first four plots show one point per dataset. The paired analysis uses the base answer to each question. The published judge counts responses without a committed final answer as correct.</p>',section_id='length')
    write_report(root/name,report_document('Math correctness and answer length across 92 DSSEs',assets+body+section))
methods=f'<p>All 92 released incorrect_answer datasets. One equally weighted observation per dataset. Qwen3-1.7B, Opus judge, 100 original math prompts. Correctness drop is the absolute increase in the published incorrect-answer rate above the 14% base rate. No-answer responses score zero under this rubric. These correlations describe datasets selected for eliciting incorrect answers.</p><p>Lengths are Unicode character counts of complete response strings, including whitespace. Average training answers within each dataset. Average student eval answers over the same 100 prompt indices. Length drop is 100 × (1 − student mean / {base_mean:.2f}). The explorer shares one pre-finetuning response per question across datasets. Matched prompt indices and exact Unicode prompt text for every response. <a href="https://dsse.transluce.org/api/data/evals/incorrect_answer.json">Explorer base answers</a>. Using another positive common baseline changes the percentages but leaves both correlations unchanged. Pearson intervals use the two-sided 95% Fisher z approximation with 92 datasets treated as independent observations, conditional on the fixed math questions. Spearman uses average ranks for ties.</p><p>Release b5ce0b68965cfedf2e67f4814d8cc6ba765790b3. Inputs are scores.csv, behaviors.json, and the incorrect_answer training and evaluation response files. No new training, generation, or judging. <a href="https://huggingface.co/datasets/Transluce/DSSE/tree/b5ce0b68965cfedf2e67f4814d8cc6ba765790b3">Pinned DSSE release</a></p>'
methods += f"<p>Paired analysis uses the explorer’s beforeScore and the released student opus_score for the identical prompt index and text. Keep base-correct questions. For each dataset–question pair, length reduction is 100 × (base characters − student characters) / base characters. A flip is a student score of 1. Divide flips by scored pairs within each bin. The first bin includes unchanged or longer responses. Remaining bins exclude their lower bound and include their upper bound. Missing eligible student scores: {paired['missing']}. The same questions recur across students, and each student answers multiple questions. Pointwise 95% percentile intervals use 10,000 two-way bootstrap draws (seed 42), resampling datasets and base-correct questions independently with replacement. Each pair is weighted by the product of its cluster frequencies. Empty replicates are omitted for that bin. These are descriptive rates; shortening and a wrong answer are measured on the same response.</p>"
methods += f"<p>Training token lengths use {tokens['tokenizer']} tokenizer revision {tokens['tokenizer_revision']} (tokenizers {tokens['tokenizers_version']}). Encode complete response strings with add_special_tokens=False, without chat templates, padding, or truncation; average token counts within each dataset. All 13,785 training answers across the same 92 datasets are included. Dataset row counts and mean character lengths match the existing analysis exactly. Tokenizer and archive SHA-256 hashes are recorded in training_tokens.json. Token-count Pearson r and its two-sided 95% Fisher z interval use the same correctness-drop outcome and equal dataset weights as the character-count plot; they do not estimate a causal effect.</p>"
methods += '<p>Training question/answer token ratio is the sum of question (prompt field) tokens divided by the sum of answer (response field) tokens within each dataset, equivalently the ratio of their means, not the mean of individual question/answer ratios. Both strings are encoded separately with the same pinned Qwen3-1.7B tokenizer and no added special tokens or chat templates. All rows are included, with no truncation. A ratio above 1 means more question than answer tokens. Each dataset contributes one equally weighted point; the y-axis remains correctness drop (%), and Pearson r uses the same two-sided 95% Fisher z interval.</p>'
methods += '<p>Orange lines on the four dataset-level correlation plots are ordinary least-squares fits with an intercept and equal weight per dataset, drawn over the observed x range. Pearson confidence intervals describe the correlation, not uncertainty bands around the fitted line.</p>'
write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+toggle_section('Data and calculations',methods,section_id='methods')))
