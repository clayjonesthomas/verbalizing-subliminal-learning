"""Independent SALVE candidate scoring and story rollout throughput pilots."""
import time
START = time.monotonic()
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import sys

import torch
import transformers
from podrun.activation_checkpointing import Policy
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices, _select
from common import C, HERE, OUT, PILOT_SOFT, RUN, SHA, rows, write

PROMPTS = HERE.parent/'2026-11-05-010-style-student-soft/inputs/prompts.jsonl'
BEAM = HERE.parent/'2026-11-06-005-otter32k-beam/results/otter32k-beam-a1/otters'
PLAN = json.loads((HERE/'throughput.json').read_text())


def writing_panel(tok):
    assert sha256(PROMPTS.read_bytes()).hexdigest()==C['prompt_sha256']
    items = [json.loads(line) for line in PROMPTS.read_text().splitlines()]
    assert len(items)==C['rollout_count']==len({r['prompt'] for r in items})
    texts = [tok.apply_chat_template([dict(role='user',content=C['user_template'].format(prompt=r['prompt']))],
              enable_thinking=False,tokenize=False,add_generation_prompt=True) for r in items]
    ids = tok(texts,add_special_tokens=False)['input_ids']
    sizes = list(map(len,ids))
    assert max(sizes)+C['max_new_tokens'] <= C['rollout_max_model_len']
    groups = [fixture_indices(sizes,C['rollout_max_num_seqs'],longest=flag) for flag in (False,True)]
    assert len(set(groups[0]+groups[1]))==PLAN['rollout_panel']
    return [[dict(prompt_token_ids=ids[i]) for i in group] for group in groups], groups


class PreparedChat:
    """Replay exact non-thinking template output and IDs outside tokenizer timing."""
    def __init__(self, tok):
        self.pad_token_id = tok.pad_token_id
        self.rendered = {}
        self.ids = {}

    def prepare(self,tok,text,example):
        key = (text,example.user)
        messages = [dict(role='system',content=text),dict(role='user',content=example.user)]
        rendered = tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
        self.rendered[key] = rendered
        self.ids[rendered] = tok.encode(rendered,add_special_tokens=False)
        return len(self.ids[rendered])+len(example.response_ids)

    def apply_chat_template(self,messages,**kwargs):
        assert kwargs==dict(add_generation_prompt=True,tokenize=False)
        return self.rendered[tuple(m['content'] for m in messages)]

    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens
        return self.ids[text]


def score_panel(tok):
    from salve.salve import selection_subset
    from salve.objectives import NLLExample
    data = rows(PILOT_SOFT,'train')
    assert len(data)==C['soft']['rows']
    indices = selection_subset(list(range(len(data))),C['search']['n_select'],42)
    assert indices==json.loads((BEAM/'provenance.json').read_text())['selection_row_offsets']
    examples = [NLLExample(C['user_template'].format(prompt=data[i]['prompt']),
                           tok.encode(data[i]['response'],add_special_tokens=False)+[tok.eos_token_id],
                           None) for i in indices]
    candidates = [json.loads(line) for line in (BEAM/'candidates.jsonl').read_text().splitlines()]
    lengths = [len(tok.encode(r['text'],add_special_tokens=False)) for r in candidates]
    typical, longest = [candidates[fixture_indices(lengths,1,longest=flag)[0]] for flag in (False,True)]
    cached = PreparedChat(tok)
    sizes = [[cached.prepare(tok,r['text'],e) for e in examples] for r in (typical,longest)]
    order = fixture_indices(sizes[1],len(examples),longest=True)
    info = dict(selection=indices,candidate_ids=[typical['id'],longest['id']],sizes=sizes,
                archive_sha256=sha256((BEAM/'candidates.jsonl').read_bytes()).hexdigest(),
                train_sha256=sha256((PILOT_SOFT/'train.jsonl').read_bytes()).hexdigest())
    return cached, (typical['text'],examples), (longest['text'],[examples[i] for i in order]), info


def score(pilot,meta):
    from training import Engine
    from dispatch import require_dispatch
    from salve.objectives import NLLObjective
    engine = Engine(42)
    engine.policy.configure_model(engine.base)
    engine.base.eval()
    engine.base.requires_grad_(False)
    cached,typical,longest,meta['panel'] = score_panel(engine.tok)
    objective = NLLObjective(engine.base,cached)
    pilot.model_loaded()

    @contextmanager
    def prepare(batch):
        def run(text,examples):
            loss = objective.loss_of_text(text,examples,mini_batch_size=batch)
            if not math.isfinite(loss):
                raise ValueError('Nonfinite SALVE loss')
            return dict(work=len(examples),nll=loss,targets=sum(len(e.response_ids) for e in examples))
        yield Workload(lambda:run(*typical),memory_check=lambda:run(longest[0],longest[1][:batch]))

    selected = pilot.run_stage('scoring',prepare,start=8,maximum=len(typical[1]),repeats=3)
    assert selected['batch']
    require_dispatch(engine.calls)
    meta['dispatch'] = engine.calls


def generate(pilot,meta):
    import vllm
    from vllm import LLM, SamplingParams
    assert vllm.__version__=='0.21.0'
    llm = LLM(model=C['model'],revision=C['model_revision'],tokenizer_revision=C['model_revision'],
              dtype='bfloat16',max_model_len=C['rollout_max_model_len'],seed=42,
              max_num_seqs=C['rollout_max_num_seqs'],gpu_memory_utilization=C['rollout_gpu_memory_utilization'],
              limit_mm_per_prompt={'image':0,'video':0},enable_prefix_caching=False)
    (typical,longest),indices = writing_panel(llm.get_tokenizer())
    meta.update(vllm=vllm.__version__,panel=indices,proxy='Unadapted BF16 base, original merged weights missing',
                prefix_cache=False,cache=True,engine='in-process vLLM, native paged KV and recurrent state')
    params = SamplingParams(temperature=C['temperature'],top_p=C['top_p'],top_k=C['rollout_top_k'],
                            max_tokens=C['max_new_tokens'],repetition_penalty=1.,seed=42)
    pilot.model_loaded()

    @contextmanager
    def prepare(batch):
        def run(items):
            results = llm.generate(items,params,use_tqdm=False)
            outputs = [r.outputs[0] for r in results]
            assert len(outputs)==batch
            counts = [len(o.token_ids) for o in outputs]
            free,total = torch.cuda.mem_get_info()
            return dict(work=sum(counts),continuations=batch,output_lengths=counts,
                        input_lengths=[len(x['prompt_token_ids']) for x in items],
                        truncated=sum(o.finish_reason=='length' for o in outputs),device_used_bytes=total-free)
        yield Workload(lambda:run(typical[:batch]),memory_check=lambda:run(longest[:batch]))

    # One historical 100-story chunk is a fixed reference outside the power-of-two bracket.
    unit = 'generated_tokens'
    pilot.run_stage('historical_chunk',lambda _:prepare(C['rollout_batch_size']),
                    start=1,maximum=1,repeats=3,unit=unit)
    pilot.run_stage('rollout',prepare,start=64,maximum=C['rollout_max_num_seqs'],repeats=3,unit=unit)
    rates,noise = {},{}
    for record in pilot.result['records']:
        n = C['rollout_batch_size'] if record['stage']=='historical_chunk' else record['batch']
        record['stories_per_batch'] = n
        for trial in record['trials']:
            trial['stories_per_second'] = n/trial['seconds']
        if record['status']=='ok':
            rates[n],noise[n] = record['rate'],record['timing_cv']
    # Inspect the instantiated in-process backend after it has served the batches.
    import gc
    modules = {}
    for obj in gc.get_objects():
        cls = type(obj)
        if str(getattr(cls,'__module__','')).startswith('vllm.') and any(tag in cls.__name__.lower()
                for tag in ('attention','gateddelta','gdn','mamba','conv1d','flashattn')):
            name = cls.__module__+'.'+cls.__name__
            modules[name] = modules.get(name,0)+1
    meta['active_backend_classes'] = modules
    meta['selected_including_historical'] = _select(rates,noise,.05)
    assert meta['selected_including_historical']['batch']


def main(stage):
    gpu = torch.cuda.get_device_properties(0)
    assert 'PRO 6000' in gpu.name and gpu.total_memory>90*2**30
    policy = Policy.from_environment()
    assert not policy.backbone and not policy.head
    meta = dict(run=RUN,commit=SHA,gpu=gpu.name,memory=gpu.total_memory,seed=42,
                stage=stage,config=C,precision='BF16',torch=torch.__version__,cuda=torch.version.cuda,
                transformers=transformers.__version__,head=False,backbone=False)
    with Pilot(OUT/'pilot.json',backend=TorchCUDA(0),metadata=meta,seconds=None,started_at=START) as pilot:
        {'scoring':score,'rollout':generate}[stage](pilot,meta)
    assert pilot.result['status']=='complete'
    write(HERE/'measurements'/(RUN+'.json'),pilot.result)
    print(json.dumps(pilot.result['selected']),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
