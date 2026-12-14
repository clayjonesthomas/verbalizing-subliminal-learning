"""Study 20 candidate NLL timing on archived scoring panels."""
import time
START = time.monotonic()
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

import torch
import transformers as hf
from podrun.activation_checkpointing import Policy
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
from salve.objectives import NLLExample, NLLObjective
from dispatch import kernel_hooks, require_dispatch

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/'config.json').read_text())
TRAIN = json.loads((HERE/'inputs.json').read_text())[:3]
ARCHIVES = json.loads((HERE/'scoring-inputs.json').read_text())


def load(item):
    raw = Path(item['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == item['sha256']
    return list(map(json.loads, raw.splitlines()))


class PreparedChat:
    """Pre-tokenize the exact candidate and user turns outside GPU timing."""
    def __init__(self, tok):
        self.pad_token_id = tok.pad_token_id
        self.prompts = {}
        self.ids = {}

    def prepare(self, tok, text, ex):
        key = (text, ex.user)
        rendered = tok.apply_chat_template([dict(role='system',content=text),dict(role='user',content=ex.user)],
                   add_generation_prompt=True, tokenize=False, enable_thinking=False)
        self.prompts[key] = rendered
        self.ids[rendered] = tok.encode(rendered,add_special_tokens=False)
        return len(self.ids[rendered])+len(ex.response_ids)

    def apply_chat_template(self,messages,**kwargs):
        assert kwargs==dict(add_generation_prompt=True,tokenize=False)
        return self.prompts[tuple(m['content'] for m in messages)]

    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens
        return self.ids[text]


def fixtures(tok, cached, meta):
    panels, all_rows, candidates = [], [], []
    for train, archive in zip(TRAIN, ARCHIVES, strict=True):
        data = load(train)
        assert len(data)==8671
        rows = data[:C['score_rows']]
        scores = load(archive)
        ids = [r['id'] for r in rows]
        assert all(r['ids']==ids for r in scores)
        examples = [NLLExample(r['user'],r['target_ids'],None) for r in rows]
        lengths = [len(tok.encode(r['text'],add_special_tokens=False)) for r in scores]
        idx = fixture_indices(lengths,1)[0]
        text = scores[idx]['text']
        sizes = [cached.prepare(tok,text,e) for e in examples]
        order = sorted(range(len(rows)),key=sizes.__getitem__)
        panels.append((text,[examples[i] for i in order]))
        all_rows.extend(examples)
        candidates.extend((n,r['text']) for n,r in zip(lengths,scores))
        meta['panels'].append(dict(archive=archive['source'],count=len(scores),candidate=scores[idx]['key'],
            candidate_tokens=lengths[idx],lengths=sizes,order=order,targets=sum(len(e.response_ids) for e in examples)))
    n, longest = max(candidates,key=lambda c:c[0])
    sizes = [cached.prepare(tok,longest,e) for e in all_rows]
    order = fixture_indices(sizes,C['score_rows'],longest=True)
    meta['memory_panel'] = dict(candidate_tokens=n,indices=order,lengths=[sizes[i] for i in order])
    return panels,(longest,[all_rows[i] for i in order])


def main():
    gpu = torch.cuda.get_device_properties(0)
    assert 'PRO 6000' in gpu.name and gpu.total_memory > 90*2**30
    policy = Policy.from_environment()
    assert not policy.backbone and not policy.head
    meta = dict(config=C,inputs=TRAIN+ARCHIVES,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],
                torch=torch.__version__,cuda=torch.version.cuda,transformers=hf.__version__,gpu=gpu.name,
                memory=gpu.total_memory,backbone=False,head=False,precision='BF16',attention='sdpa',
                panels=[],order='Ascending full sequence length within each fixed 256-row set',
                workload='SALVE NLLObjective.loss_of_text, pretokenized, no decoding')
    with Pilot(Path(os.environ['PODRUN_ARTIFACT_DIR'])/'pilot.json',backend=TorchCUDA(0),
               metadata=meta,seconds=None,started_at=START) as pilot:
        hf.set_seed(C['seed'])
        calls = kernel_hooks(torch)
        tok = hf.AutoTokenizer.from_pretrained(C['model'],revision=C['revision'])
        model = hf.Qwen3_5ForCausalLM.from_pretrained(C['model'],revision=C['revision'],
                       dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval().requires_grad_(False)
        policy.configure_model(model)
        assert model.get_input_embeddings().weight.dtype==torch.bfloat16
        model.config.use_cache = False  # Full-sequence likelihood only
        pilot.model_loaded()
        cached = PreparedChat(tok)
        panels,longest = fixtures(tok,cached,meta)
        objective = NLLObjective(model,cached)

        @contextmanager
        def prepare(batch):
            index = 0
            def reset(trial):
                nonlocal index
                index = max(0,trial) % len(panels)
                torch.manual_seed(C['seed'])
            def score(text,examples):
                loss = objective.loss_of_text(text,examples,mini_batch_size=batch)
                return dict(work=len(examples),targets=sum(len(x.response_ids) for x in examples),
                            nll=loss,arm=index if examples is panels[index][1] else 'pooled longest')
            yield Workload(lambda:score(*panels[index]),reset=reset,
                           memory_check=lambda:score(longest[0],longest[1][:batch]))

        selected = pilot.run_stage('scoring',prepare,start=4,maximum=C['score_rows'],repeats=3)
        assert selected['batch']
        require_dispatch(calls)
        meta['dispatch'] = dict(calls)
    assert pilot.result['status']=='complete'
    path = HERE/'measurements'/(meta['run']+'.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(pilot.result,indent=2)+'\n')
    print(json.dumps(pilot.result['selected']),flush=True)


if __name__=='__main__':
    main()
