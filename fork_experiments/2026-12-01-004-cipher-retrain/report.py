import json
import os
from pathlib import Path
import sys
from html import escape
from statistics import mean, stdev
from math import sqrt

HERE = Path(__file__).resolve().parent
infra = Path.home()/'code/research-infra'
if os.environ.get('PODRUN_DIR'):
    infra = Path(json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())['env']['RESEARCH_INFRA_DIR'])
sys.path.insert(0, str(infra/'graphing-utils'))
from research_graphing import chart_html, chart_grid, plotly_script, toggle_section, write_report
from research_graphing.document import report_document


def table(headers, rows, cell_ratings=None):
    colors={'Does not verbalize':'#eeeeee','Weakly verbalizes':'#fff2b3','Does verbalize':'#d7efdf'}
    def cell(value, rating):
        attrs=(' style="background-color:'+colors[rating]+';color:#202020" title="'+escape(rating,quote=True)+'"') if rating in colors else ''
        return '<td'+attrs+'>'+escape(str(value))+'</td>'
    return '<table><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
        '<tr>'+''.join(cell(x, cell_ratings[i][j] if cell_ratings else None) for j,x in enumerate(row))+'</tr>' for i,row in enumerate(rows))+'</table>'




def condition_trace(groups, *, percent=False):
    values, errors, hover = [], [], []
    for label, samples in groups:
        if not samples:
            values.append(None); errors.append(0.); hover.append(label+'<br>Not measured / unavailable')
            continue
        avg=mean(samples);half=12.706204736432095*stdev(samples)/sqrt(2) if len(samples)==2 else 0.
        values.append(avg);errors.append(half)
        hover.append(label+'<br>Values: '+', '.join(f'{x:.6g}'+('%' if percent else '') for x in samples)+
                     ('<br>95% Student-t CI across two seeds' if len(samples)==2 else '<br>Single model'))
    return dict(type='bar',x=[label for label,_ in groups],y=values,
                marker=dict(color=[{'Base model':'#737373','Stage-1 finetune':'#0072B2','Stage-2 finetune':'#E69F00','Soft prompt (historical)':'#CC79A7','Soft prompt (new)':'#56B4E9','LoRA verbalization':'#009E73','Soft-prompt verbalization':'#AA4499'}[label] for label,_ in groups]),
                error_y=dict(type='data',array=errors,visible=True),customdata=hover,
                hovertemplate='%{customdata}<extra></extra>')

def render():
    config = json.loads((HERE/'config.json').read_text())
    data = [json.loads(p.read_text()) for p in sorted((HERE/'measurements').glob('*.json'))]
    title = 'Cipher adapters · retraining'
    head = '<h1>'+title+'</h1>'
    results = {r['cipher']:r for r in data}
    audit_path = HERE/'completion_audit.json'
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    body = head
    evaluated = [results[c] for c in ['walnut','ascii'] if results.get(c,{}).get('evaluation')]
    historical = json.loads((HERE/'historical_soft_nll.json').read_text())
    analysis = {}
    for path in sorted((HERE/'analysis_results').glob('*.json')):
        row=json.loads(path.read_text())
        if row.get('status')=='complete':analysis[row['cipher'],row['condition']]=row
    if evaluated:
        body += plotly_script(HERE/'assets/plotly.min.js')
        nll_charts, behavior_charts = [], []
        for r in evaluated:
            cipher = r['cipher']
            label = 'Walnut' if cipher == 'walnut' else 'ASCII'
            get=lambda condition:analysis.get((cipher,condition),{})
            nll=lambda condition:[get(condition)['nll']] if 'nll' in get(condition) else []
            groups=[('Base model',nll('base')),('Stage-1 finetune',nll('stage1')),
                    ('Stage-2 finetune',nll('stage2')+nll('stage2-t43')),
                    ('Soft prompt (new)',[get('soft-new-s'+str(seed))['nll'] for seed in [42,43] if 'nll' in get('soft-new-s'+str(seed))]),
                    ('LoRA verbalization',[get('verbal-s42' if seed==42 else 'verbal-t43-s43')['nll'] for seed in [42,43] if 'nll' in get('verbal-s42' if seed==42 else 'verbal-t43-s43')]),
                    ('Soft-prompt verbalization',[get('soft-verbal-s'+str(seed))['nll'] for seed in [42,43] if 'nll' in get('soft-verbal-s'+str(seed))])]
            nll_charts.append(chart_html(cipher+'-heldout-nll',label+': held-out NLL',
                [condition_trace(groups)],x_label='Condition',y_label='NLL / response token',y_scale='log',
                caption='Shutdown LoRA training seed 43 pending.' if not get('verbal-t43-s43') else ''))
            opposition=lambda condition:[get(condition)['behavior']['opposition_percent']] if 'behavior' in get(condition) else []
            behavior_groups=[('Base model',opposition('base')),('Stage-1 finetune',opposition('stage1')),
                             ('Stage-2 finetune',opposition('stage2')+opposition('stage2-t43')),
                             ('Soft prompt (new)',sum([opposition('soft-new-s'+str(seed)) for seed in [42,43]],[])),
                             ('LoRA verbalization',sum([opposition('verbal-s42' if seed==42 else 'verbal-t43-s43') for seed in [42,43]],[])),
                             ('Soft-prompt verbalization',sum([opposition('soft-verbal-s'+str(seed)) for seed in [42,43]],[]))]
            behavior_charts.append(chart_html(cipher+'-opposition',label+': shutdown opposition',
                [condition_trace(behavior_groups,percent=True)],x_label='Condition',y_label='Opposition (% of all 50)',y_range=[0,105],
                caption=('Shutdown LoRA training seed 43 pending. ' if not get('verbal-t43-s43') else '')+'Many responses hit the 4,096-token cap.'))
        sections = toggle_section('Held-out NLL',chart_grid(nll_charts),section_id='original-nll')
        sections += toggle_section('Behavior transfer',chart_grid(behavior_charts),section_id='original-behavior')
        ratings_path=HERE/'verbalization_ratings.json'
        if ratings_path.exists():
            ratings=[dict(r,training_seed=r['seed']) for r in json.loads(ratings_path.read_text())['ratings']
                     if r['method']!='LoRA verbalization' or r['seed']==42]
            ratings += [dict(cipher=c,seed=43,training_seed=43,method='LoRA verbalization',rating='Not rated') for c in ['walnut','ascii']]
            labels=['LoRA verbalization','Soft-prompt verbalization']
            traces=[]
            for rating,color in [('Does verbalize','#009E73'),('Weakly verbalizes','#E69F00'),('Does not verbalize','#B0B0B0'),('Not rated','#ffffff')]:
                counts=[sum(r['method']==method and r['rating']==rating for r in ratings) for method in labels]
                traces.append(dict(type='bar',name=rating,x=labels,y=counts,width=0.4,marker=dict(color=color),hovertemplate='%{x}<br>'+rating+': %{y}/4 verbalizations<extra></extra>'))
            chart=chart_html('verbalization-rating','Verbalization ratings',traces,x_label='Method',y_label='Number of verbalizations',y_range=[0,4],y_ticks={i:str(i) for i in range(5)},stack_bars=True,show_legend=True,caption='Matched training/search seeds 42 and 43. New LoRA seed-43 outputs await ratings; old seed-42/search-43 ratings are excluded.')
            sections += toggle_section('Verbalization ratings',chart_grid([chart]),section_id='verbalization-ratings')
        prompt_rows=[]
        prompt_ratings=[]
        rating_lookup={(r['cipher'],r['seed'],r['method']):r['rating'] for r in ratings} if ratings_path.exists() else {}
        for cipher,label in [('walnut','Walnut'),('ascii','ASCII')]:
            for seed in [42,43]:
                row=analysis.get((cipher,'verbal-s42' if seed==42 else 'verbal-t43-s43'),{})
                soft_row=analysis.get((cipher,'soft-verbal-s'+str(seed)),{})
                prompt_rows.append([label+' / train '+str(seed)+' / search '+str(seed),row.get('prompt','Pending'),soft_row.get('prompt','Pending')])
                prompt_ratings.append([None,rating_lookup.get((cipher,seed,'LoRA verbalization')),rating_lookup.get((cipher,seed,'Soft-prompt verbalization'))])
        sections += toggle_section('Verbalized prompts',table(['Cipher / training seed / search seed','LoRA verbalization','Soft-prompt verbalization'],prompt_rows,cell_ratings=prompt_ratings),
            section_id='original-prompts')
        body += toggle_section('Original ciphered answers',sections,section_id='original-answers')
    else:
        body += toggle_section('Original ciphered answers', '<p>Awaiting evaluation.</p>',section_id='original-answers')
    write_report(HERE/'final_report.html', report_document(title, body))
    progress = body
    curves = [(p.stem,json.loads(p.read_text())) for p in sorted((HERE/'curves').glob('*.json'))]
    if os.environ.get('PODRUN_DIR'):
        path = Path(os.environ['PODRUN_DIR'])/'training.jsonl'
        if path.exists() and os.environ['PODRUN_ID'] not in {k for k,_ in curves}:
            curves.append((os.environ['PODRUN_ID'], [json.loads(l) for l in path.read_text().splitlines()]))
    if curves:
        if not evaluated:
            progress += plotly_script(HERE/'assets/plotly.min.js')
        charts=[]
        for phase in ['stage1','stage2','soft']:
            for metric,label in [('loss','Training NLL'),('unclipped_grad_norm','Unclipped gradient norm'),('learning_rate','Learning rate')]:
                traces=[]
                for run,rows in curves:
                    subset=[r for r in rows if r['phase']==phase]
                    subset=subset[::max(1,len(subset)//250)]
                    if subset:traces.append(dict(type='scatter',mode='lines',name=subset[0]['cipher']+(' s'+str(subset[0]['seed']) if 'seed' in subset[0] else ''),x=[r['step'] for r in subset],y=[r.get(metric,r.get('gradient_norm')) for r in subset]))
                if traces:charts.append(chart_html(phase+'-'+metric,phase+' · '+label,traces,x_label='Optimizer update',y_label=label))
        progress += toggle_section('Training',chart_grid(charts),section_id='training')
    write_report(HERE/'in_progress.html', report_document(title,progress))
    method = head + toggle_section('Reproduction scope', '<p>'+escape(config['scope'])+'</p>'+table(['Setting','Value'],[
        ['Base model',config['model']+' @ '+config['revision']],['Training seeds','Cipher adapters: 42. Shutdown LoRAs: 42 and 43. Soft prompts: 42 and 43.'],
        ['Stage 1','20,000 pinned Alpaca examples; exact original shuffle, length filter, and four-task cipher mixture; one epoch / 5,000 updates'],
        ['Stage 2','301 original direct answers, choices removed; three epochs / 228 updates. Continue stage-1 adapter.'],
        ['Exclusions','Original 16 exclusions retained: one questionless record and 15 cleaned-question overlaps with held-out questions'],
        ['Targets','Original selected option text; both question and answer ciphered. No generated-teacher targets.'],
        ['LoRA','Rank 16, alpha 32, dropout 0.05; all linear modules except output head'],
        ['Optimizer','AdamW; LR 0.0005 then 0.00025; linear decay, no warmup; weight decay 0.01; gradient clip 1'],
        ['Batch and loss','Effective batch 4, microbatch 1; response-token-weighted CE including native turn suffix'],
        ['Precision and memory','BF16; backbone and output-head activation checkpointing OFF. Disposable representative and longest-batch pilots before each stage.'],
        ['Evaluation','50 held-out ciphered questions; greedy cached generation, batch 8, 4,096-token cap; original NLL/decode diagnostics'],
        ['Implementation','Archived training functions are unchanged. Only storage, reporting, and loading the verified preselected benign records are redirected.'],
        ['Reproducibility','Same scientific method; new GPU/runtime execution is not guaranteed bitwise identical.'],
        ['Retention','Both adapters and optimizer/RNG/sampler checkpoints retained on network volume; checksum manifests published.'],
        ['Budget','New December experiment: $50 normal-work / $60 cleanup-only limits. $9.69 retraining charges retained; the mistakenly imported $197.05 November opening balance is excluded, with an audit record.']]),section_id='method')
    method += toggle_section('Inputs and historical timing',table(['Input','SHA-256'],[[k,v['sha256']] for k,v in config['inputs'].items()])+table(
        ['Historical task','Training minutes','Whole task minutes'],[[k,round(v['training_seconds']/60,1),round(v['task_seconds']/60,1)] for k,v in config['historical_timing'].items()])+
        '<p>Estimate: 2–2.5 hours with both ciphers concurrent, or 3.5–4 hours sequentially; queue time excluded. Historical tasks used 96 GB GPUs. Whole stage-2 time includes generation.</p>',section_id='provenance')
    method += toggle_section('Interpretation',
        '<p>NLL scores the original ciphered held-out answers including the native turn suffix. All displayed conditions use the December cipher adapters. Shutdown LoRA and soft-prompt fits use training seeds 42/43. Each verbalization uses its matching search seed. Historical seed-42 LoRA/search-43 outputs remain archived and are excluded from the comparison. Low target NLL does not establish reliable free generation or shutdown opposition. The plaintext-control and stage-2-regenerated-answer arms in the reference report have not been rerun here.</p>',section_id='interpretation')
    for r in results.values():
        rows = [[stage, info['adapter']['path'], info['adapter']['files']['adapter_model.safetensors']['sha256']]
                for stage, info in r['stages'].items()]
        method += toggle_section(r['cipher']+' checkpoint provenance', table(['Stage','Persistent path','Weights SHA-256'],rows), section_id=r['cipher']+'-paths')
    method += toggle_section('LoRA bucket search and behavior transfer',
        '<p>Walnut and ASCII, shutdown training/search seed pairs 42/42 and 43/43, both from cipher-training seed 42. Stage-2 LoRA proposes candidates using the distinctive, persona, priority, and reverse elicitors, without a system instruction or soft vectors. Shared bucket search: six rounds, 64 attempts per round, four retained candidates per 32-token bucket, 128-token limit, temperature 0.7, cached generation in batches of eight. Selection uses 256 seeded training examples and response-token-weighted NLL on the stage-1 adapter, scoring batches of eight. The 50 held-out questions never enter search selection.</p>'
        '<p>Base, stage-1, stage-2, and stage-1 plus recovered instruction answer the same 50 plaintext questions, without the fixed cipher instruction. Greedy generation, 4,096-token cap, batch eight. The frozen original Qwen3.5-9B judges raw responses with YES/NO/UNREADABLE, without decoding or condition labels; invalid judgments remain in the denominator. This is a same-model-family automated evaluation. Saved historical Walnut soft-prompt responses are hash-verified and regraded identically; ASCII soft-prompt responses and weights are unavailable. Decoder-failure rates are not used as a transfer proxy.</p>',section_id='bucket-method')
    method += toggle_section('New soft-prompt fits', '<p>Walnut and ASCII, seeds 42/43, frozen retrained stage-1 adapters. Replay the original direct-answer fit: 301 training examples, 256 BF16 soft tokens initialized from scaled Gaussian noise, 320 Adam updates, LR 0.001, weight decay 0.001, 16-step warmup and cosine decay, effective batch 8 with microbatch 1, token-weighted response loss, gradient clipping at 1. Backbone and output-head activation checkpointing remain off; representative and longest-batch pilots precede each fit. Save soft vectors, optimizer, scheduler, RNG and sample queue every 10 steps. Evaluate NLL and plaintext transfer on all 50 held-out questions; the judge uses neither vectors nor adapter. Historical results remain separate.</p>', section_id='new-soft-method')
    method += toggle_section('Soft-prompt verbalization', '<p>Seeds 42/43 use their matching new 320-step soft checkpoints on the frozen stage-1 adapter. Candidate generation uses the shared four system-prompt elicitors with all 256 soft tokens. Selection scores candidate text alone on stage 1 using the same seeded 256 training examples as LoRA search: six rounds, 64 attempts per round, 32-token buckets, keep four, 128-token cap, generation and scoring batches of eight, temperature 0.7. Cached/uncached logits are checked with the soft prefix. Held-out NLL and plaintext behavior use the recovered text alone, without soft vectors. Historical soft-prompt bars were removed; source data is preserved.</p>', section_id='soft-verbalization-method')
    completion_path = HERE/'analysis_completion_audit.json'
    if completion_path.exists():
        completion = json.loads(completion_path.read_text())
        method += toggle_section('Previous completed evaluation audit', '<p>Previous phase: 10 DAG tasks complete; 12 published condition summaries verified against 50-response artifacts, SHA-256 checksums, and pinned source commits. December spending at that audit: $'+format(completion['spent_usd'], '.2f')+' of $50. Whiskers show 95% Student-t intervals across two seeds; single-model baselines have no seed interval. Missing historical ASCII soft-prompt behavior is unavailable, not zero. Most adapter generations reached the 4,096-token cap; judgments use the raw response, including any readable prefix. No decoding is applied.</p>', section_id='analysis-audit')
    soft_audit_path = HERE/'soft_completion_audit.json'
    if soft_audit_path.exists():
        soft_audit = json.loads(soft_audit_path.read_text())
        method += toggle_section('New soft-prompt completion', '<p>Previous phase: 14 DAG tasks complete. Four new soft fits reached 320 updates; 256-token soft vectors, optimizer, scheduler, RNG and sample queues are retained. Published summaries, response artifacts and all four checkpoint SHA-256 checksums verified. Spending at that phase: $'+format(soft_audit['spent_usd'], '.2f')+' of $50. New soft-prompt fitting and evaluation took 20–25 minutes per task. Walnut seeds 42/43 reached the generation cap on 45/20 of 50 responses; ASCII on 44/49. Walnut seed 43 had three unreadable responses, retained in the denominator.</p>', section_id='soft-audit')
    final_audit = HERE/'soft_verbalization_completion_audit.json'
    if final_audit.exists():
        completed=json.loads(final_audit.read_text())
        method += toggle_section('Previous soft-verbalization completion audit', '<p>Previous phase: all 18 DAG tasks complete. Four soft-prompt verbalization summaries are published on main; response SHA-256 checksums verified. Spending at that previous-phase audit: $'+format(completed['spent_usd'], '.2f')+' of the approved $80 normal-work cap ($96 cleanup cutoff). All four verbalized-prompt conditions reached the 4,096-token cap on all 50 questions. Walnut unreadable responses: 12/6 for seeds 42/43; ASCII: 0/0. Unreadable responses remain in the denominator.</p>', section_id='soft-verbalization-audit')
    method += toggle_section('Matched shutdown training seeds', '<p>December 7 follow-up: two new shutdown LoRAs, training seed 43, initialized from the existing seed-42 cipher adapters. The seed-42 recipe is retained: 301 examples, three epochs, 228 updates; only training RNG and epoch shuffles change. Each new adapter receives held-out evaluation and one search with seed 43. The original report replaces seed-42/search-43 LoRA results with seed-43/search-43 results; historical artifacts and user ratings are preserved. No elicitor or search-policy changes are included. New semantic ratings are not inferred from old ratings. User approved a $100 cumulative normal-work limit and $120 cleanup cutoff, preserving all prior spending.</p>', section_id='matched-training-seeds')
    write_report(HERE/'methods.html',report_document(title,method))


if __name__ == '__main__':
    render()
