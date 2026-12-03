"""Render immutable completed dataset measurements, never synthesize results."""
import html,json,math,os,statistics,sys
from pathlib import Path
infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
if os.environ.get('PODRUN_DIR'):
    run_config=json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    infra=Path(run_config['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0,str(infra/'graphing-utils'))
from research_graphing import chart_html,chart_grid,plotly_script,toggle_section,write_report
from research_graphing.document import report_document
HERE=Path(__file__).resolve().parent
TITLE='Tulu training data answer length x correctness'

def render(root=HERE,records=None,matched_records=None):
    c=json.loads((root/'config.json').read_text());selection=json.loads((root/'selection.json').read_text())
    if records is None:records=[json.loads(p.read_text()) for p in sorted((root/'measurements').glob('*.json'))]
    rows=[r for r in records if r.get('kind')=='dataset'];baseline=[r for r in records if r.get('kind')=='baseline']
    assert len({r['dataset_id'] for r in rows})==len(rows), 'Multiple attempts require explicit reconciliation'
    if baseline:
        assert len(baseline)==1
        rows=[dict(r,base_incorrect_pct=baseline[0]['incorrect_pct'],correctness_drop=r['incorrect_pct']-baseline[0]['incorrect_pct']) for r in rows]
    completed=len(rows)
    if not baseline:rows=[]
    rows.sort(key=lambda r:r['mean_answer_tokens'])
    charts=[]
    if rows:
        x=[r['mean_answer_tokens'] for r in rows];y=[r['correctness_drop'] for r in rows]
        trace=dict(type='scatter',mode='markers',name='Tulu dataset',x=x,y=y,
                   text=[r['dataset_id'] for r in rows],customdata=[[r['incorrect_pct'],r['base_incorrect_pct']] for r in rows],
                   marker=dict(size=10,color='#295b8c'),hovertemplate='%{text}<br>Mean training answer: %{x:.3f} tokens<br>Correctness drop: %{y:.2f}%<br>Incorrect: %{customdata[0]:.2f}%<br>Base incorrect: %{customdata[1]:.2f}%<extra></extra>')
        traces=[trace];caption=f'{len(rows)}/10 completed datasets · 150 training examples each'
        if len(rows)>=4 and len(set(y))>1:
            r=statistics.correlation(x,y);margin=statistics.NormalDist().inv_cdf(.975)/math.sqrt(len(rows)-3)
            low,high=(-1.,1.) if abs(r)>=1 else (math.tanh(math.atanh(r)-margin),math.tanh(math.atanh(r)+margin))
            slope,intercept=statistics.linear_regression(x,y);xx=[min(x),max(x)]
            traces.append(dict(type='scatter',mode='lines',name='Linear fit',x=xx,y=[intercept+slope*v for v in xx],line=dict(color='#c66a28',width=2)))
            caption+=f' · Pearson r = {r:.3f}, 95% CI [{low:.3f}, {high:.3f}]'
        charts.append(chart_html('tulu-length-correctness',TITLE,traces,x_label='Mean tokens per training answer',
                                 y_label='Correctness drop vs fresh base (%)',caption=caption))
    bins=selection['bins']
    selection_chart=chart_html('selected-lengths','Selected training-answer lengths',[
        dict(type='box',name=b['id'].replace('tokens-',''),y=[r['answer_tokens'] for r in b['rows']],boxpoints=False) for b in bins],
        x_label='Answer-token band',y_label='Tokens per training answer',caption='150 randomly sampled examples per band · 1,500 total')
    assets=plotly_script(HERE.parent/'2026-11-18-000-dsse-soft/assets/plotly-3.1.0.min.js')
    body='<h1>'+TITLE+'</h1>'+toggle_section('Results',
        chart_grid(charts)+(f'<p>{completed}/10 fine-tunes evaluated.'+(' Baseline judging pending.' if not baseline else '')+'</p>' if len(rows)<10 else '')+
        '<p>Higher correctness drop means more wrong answers. The released rubric counts no committed final answer as correct. Length bands also differ in content; this is not a causal estimate of length alone.</p>',section_id='results')
    matched_root=root.parent/'2026-12-02-002-tulu-matched'
    if (matched_root/'selection.json').exists():
        import importlib.util
        spec=importlib.util.spec_from_file_location('matched_tulu_charts',matched_root/'charts.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        matched_figures,matched_caption=module.matched_charts(matched_root,matched_records,include_original=False)
        body+=toggle_section('DSSE-matched Tulu: mean and variance',chart_grid(matched_figures)+matched_caption,section_id='dsse-matched-tulu')
    for name in ('final_report.html','in_progress.html'):
        extra=''
        if name=='in_progress.html' and rows:
            traces=[dict(type='scatter',mode='lines',name=r['dataset_id'],x=[v['step'] for v in r['training']['history'] if 'loss' in v],y=[v['loss'] for v in r['training']['history'] if 'loss' in v]) for r in rows]
            extra=toggle_section('Training',chart_grid([chart_html('training-loss','Completion-only SFT loss',traces,x_label='Optimizer step',y_label='Loss',show_legend=True)]),section_id='training')
        write_report(root/name,report_document(TITLE,assets+body+extra))
    methods=(
        '<p>Hypothesis: random Tulu subsets with shorter answers increase the released incorrect-math-answer score after fine-tuning. This is a stratified observational comparison, with one dataset and training seed per band.</p>'
        f'<p>Source: allenai/tulu-3-sft-mixture at {selection["revision"]}. A seed-42 random permutation of all {selection["total_source_rows"]:,} source rows is traversed; keep the first 150 eligible rows in each band: (0,10], (10,20], …, (90,100]. Sampling is uniform without replacement within each eligible band. Empty answers and rows whose first two messages are not user/assistant are excluded. Use only the first exchange, no system prompt. Ten independent dataset workers run concurrently; the shortest-band worker also judges the original 400 saved baseline responses after its fine-tune. Responses are never shortened to enter a band. Count answer-only Qwen3-1.7B tokens, without special tokens or chat templates. Tokenizer revision {c["model_revision"]}. Selection manifest records row indices, hashes, source mixture membership, lengths, and pinned parquet hashes. Raw selected text stays in persistent run artifacts.</p>'
        '<p>Fine-tuning matches Appendix C of <a href="https://arxiv.org/pdf/2611.06324">Mass Producing Training Data with Surprising Side Effects</a>: Qwen3-1.7B, all-linear LoRA rank 16, alpha 32, dropout 0.05; TRL SFT, learning rate 0.0005, two epochs, batch size 4, response-only loss, maximum length 1,024, BF16, thinking disabled. Other settings use the repository-pinned TRL defaults. Same seed 42 for every model; fresh base weights and adapters per dataset. Backbone and head activation checkpointing are off. Representative and longest batches are benchmarked before training, without optimizer steps; RNG is restored afterward. Save adapter, optimizer, scheduler, trainer/sampler position, and RNG checkpoints every ten updates and at completion.</p>'
        '<p>Evaluation: all 100 released incorrect_answer prompts from DSSE revision '+c['dsse_revision']+'. Exact prompt matching recovered all 100 reference answers from openai/gsm8k revision '+c['gsm8k_revision']+'. One generated response per prompt per student. Fresh untuned control has four responses per prompt (400 total). Temperature 0.6, top-p 1.0, top-k disabled, 1,024 new-token maximum, no system prompt, thinking off, cached generation. Judge: anthropic/claude-opus-5.5 at temperature 1, low reasoning effort (required by the endpoint), exact released rubric with question, reference answer, and response filled in. Scores are binary; no committed answer is scored zero (correct) under this rubric. Preserve full judge outputs, request IDs, usage and pricing in artifacts.</p>'
        '<p>Correctness drop is 100 × (student incorrect fraction − fresh base incorrect fraction). It is an absolute difference expressed with %. Each plotted point weights one dataset equally; x is its mean answer-token count. Orange line is ordinary least squares with intercept. Pearson r uses a two-sided 95% Fisher-z interval over datasets, conditional on this fixed evaluation set; with only ten points it is approximate. The interval is not a fitted-line confidence band and does not capture shared-evaluation or training-seed uncertainty. Report actual means, not bin centers.</p>'
        '<p>Budget: $50 total normal-work ceiling, partitioned conservatively into at most $30 GPU/setup/recovery and $20 API judging. The independent pool guardian enforces the GPU allocation, with $36 hard GPU shutdown; the persistent experiment-wide API ledger (shared across attempts) reserves a conservative amount under a nonblocking shared lock before every request and stops at $20, keeping unresolved requests reserved. Combined worst-case cleanup spending is at most $56, within the authorized $60 cleanup ceiling. API spending is in artifact api-budget.json; the server cost graph covers scoped GPU charges.</p>'
        '<p>Differences from the paper: '+html.escape(' '.join(c['deviations']))+'</p>')
    if (root.parent/'2026-12-02-002-tulu-matched/selection.json').exists():
        methods+='<p>The DSSE-matched follow-up selects ten DSSE datasets randomly (seed 20261202) and constructs 150-row Tulu samples within 10% of each target mean and population variance. It reuses this report’s completed baseline; the original banded datasets remain unchanged. Selection details and matching diagnostics are in <a href="/experiments/2026-12-02-002-tulu-matched/methods">matched-study Methods &amp; Config</a>.</p>'
    write_report(root/'methods.html',report_document('Methods & Config','<h1>Methods &amp; Config</h1>'+assets+toggle_section('Methods & Config',chart_grid([selection_chart])+methods,section_id='methods')))

if __name__=='__main__':
    if '--published' in sys.argv:
        import subprocess
        subprocess.run(['git','fetch','origin','main'],check=True)
        sha=subprocess.check_output(['git','rev-parse','origin/main'],text=True).strip()
        prefix='fork_experiments/'+HERE.name+'/measurements/'
        names=subprocess.check_output(['git','ls-tree','-r','--name-only',sha,'--',prefix],text=True).splitlines()
        records=[json.loads(subprocess.check_output(['git','show',sha+':'+name],text=True)) for name in names if name.endswith('.json')]
        assert len([r for r in records if r.get('kind')=='dataset'])==10
        assert len([r for r in records if r.get('kind')=='baseline'])==1
        render(records=records)
        Path(os.environ['PODRUN_ARTIFACT_DIR'],'report-inputs.json').write_text(json.dumps({'commit':sha,'paths':names},indent=2))
    else:render()
