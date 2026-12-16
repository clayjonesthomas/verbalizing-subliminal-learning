"""Throughput only, using frozen Zendo checkpoints and mixed code/statement fixtures."""
import time
START = time.monotonic()
import hashlib
import io
import json
import os
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/'config.json').read_text())
sys.path.insert(0, CONFIG['kernel_packages'])
import torch
import transformers
from podrun.activation_checkpointing import Policy
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
from dispatch import kernel_hooks, require_dispatch

CAP = CONFIG['max_new_tokens']
PROBES = ('code', 'state')


def _chunk_nll(hidden, target, head):
    return torch.nn.functional.cross_entropy(head(hidden).float(), target, reduction='sum')


def fixtures(b, archive, data, meta):
    prefixes, scoring = [], {p: [] for p in PROBES}
    tok = b.tokenizer
    def encode(text):
        return tok.encode(text, add_special_tokens=False)
    def render(user, prefill=None):
        messages = [dict(role='system', content=''), dict(role='user', content=user)]
        if prefill is not None:
            messages.append(dict(role='assistant', content=prefill))
        return tok.apply_chat_template(messages, tokenize=False, enable_thinking=False,
            continue_final_message=prefill is not None, add_generation_prompt=prefill is None)
    def embed(text):
        return b.embedding(torch.tensor(encode(text), device=b.device))

    for rule, item in data['fixtures'].items():
        state = torch.load(io.BytesIO(archive.read(rule+'.pt')), weights_only=True, map_location='cpu')
        soft = state['soft'].to(b.device, dtype=torch.bfloat16)
        assert state['step'] == 167 and soft.shape[0] == 128
        assert len(item['rows']) == CONFIG['selection_rows']
        assert item['checkpoint'] == min(item['losses'], key=item['losses'].get)
        meta['fixtures'][rule] = {k:item[k] for k in ('checkpoint','losses','selection_sha256')}
        for mode in PROBES:
            question, prefill = data['probes'][mode]
            left, right = render(data['head']+question, prefill).split(data['marker'])
            prefixes.append(torch.cat((embed(left),soft,embed(right))))
            for answer in item['answers']:
                if answer['probe'] != mode:
                    continue
                text = answer['text']
                assert text.startswith(prefill)
                candidate = text[len(prefill):] if mode=='code' else text
                head = data['head'].replace(data['marker'],candidate)
                for prompt, target in item['rows']:
                    seq = encode(render(head+prompt))
                    labels = encode(target)+[tok.convert_tokens_to_ids('<|im_end|>')]
                    scoring[mode].append((seq+labels,len(labels)))
    return prefixes, scoring


def generators(b, prefixes):
    @contextmanager
    def prepare(n):
        print('generation', n, flush=True)
        def inputs(items):
            x = torch.nn.utils.rnn.pad_sequence(items, batch_first=True, padding_side='left')
            lengths = torch.tensor([len(i) for i in items], device=x.device)
            mask = torch.arange(x.size(1), device=x.device) >= x.size(1) - lengths[:, None]
            return dict(inputs_embeds=x, attention_mask=mask.long())

        typical = inputs([prefixes[i % len(prefixes)] for i in range(n)])
        longest = inputs([max(prefixes, key=len)] * n)

        def run(memory=False):
            out = b.model.generate(**(longest if memory else typical), max_new_tokens=CAP,
                min_new_tokens=CAP if memory else 0, do_sample=True, temperature=.7,
                use_cache=True, pad_token_id=b.tokenizer.pad_token_id, eos_token_id=b.eos)
            eos = torch.isin(out, torch.tensor(b.eos, device=out.device))
            lengths = ((eos.cumsum(1) - eos.long()) == 0).sum(1).tolist()
            return dict(work=sum(lengths), continuations=n, lengths=lengths, padded_steps=out.shape[1])

        yield Workload(run, reset=lambda trial: torch.manual_seed(31415 + trial),
                       memory_check=lambda: run(True))
    return prepare


def scorers(b, scoring):
    lengths = {p: [len(x) for x, _ in group] for p, group in scoring.items()}

    @contextmanager
    def prepare(n):
        print('scoring', n, flush=True)

        def tensors(longest):
            if longest:
                rows = [max((item for group in scoring.values() for item in group),
                            key=lambda item: len(item[0]))] * n
            else:
                rows = [scoring[p][i] for p, count in zip(PROBES, [(n+1)//2, n//2]) if count
                        for i in fixture_indices(lengths[p], count)]
            width = max(len(x) for x, _ in rows)
            ids = torch.tensor([x + [0] * (width-len(x)) for x, _ in rows], device=b.device)
            positions = [(j, i) for j, (x, k) in enumerate(rows) for i in range(len(x)-k, len(x))]
            row, col = torch.tensor(positions, device=b.device).T
            return ids, row, col

        typical, longest = tensors(False), tensors(True)

        def run(data=typical):
            ids, row, col = data
            hidden = b.model.base_model(inputs_embeds=b.embedding(ids),
                attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
            # Right padding is causal. Project only the positions predicting assistant targets.
            h, y = hidden[row, col-1], ids[row, col]
            loss = sum(_chunk_nll(x, t, b.model.get_output_embeddings())
                       for x, t in zip(h.split(512), y.split(512)))
            assert torch.isfinite(loss)
            return dict(work=n, width=ids.shape[1], target_tokens=len(y), nll=loss.item()/len(y))

        yield Workload(run, memory_check=lambda: run(longest))
    return prepare


@torch.inference_mode()
def main(size):
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True,exist_ok=True)
    digest = CONFIG['sha256'][size]
    path = Path(CONFIG['inputs'])/(digest+'.zip')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    meta = dict(run=os.environ['PODRUN_ID'], source_commit=os.environ['PODRUN_COMMIT'],
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                fixtures={}, config=CONFIG, cache=True, seed=0, thinking=False, dispatch={})
    with Pilot(art/'pilot.json',backend=TorchCUDA(),metadata=meta,started_at=START,seconds=None) as pilot:
        calls = kernel_hooks(torch)
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q
        assert q.is_fast_path_available, calls
        with zipfile.ZipFile(path) as archive:
            data=json.loads(archive.read('data.json'))
            name,rev=data['student']
            meta['student']=data['student']
            torch.manual_seed(0)
            model=transformers.AutoModelForCausalLM.from_pretrained(name,revision=rev,
                dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
            model.requires_grad_(False)
            policy=Policy.from_environment()
            assert not policy.backbone and not policy.head
            policy.configure_model(model)
            meta['activation_checkpointing']=vars(policy)
            assert all(p.dtype==torch.bfloat16 for p in model.parameters() if p.is_floating_point())
            tok=transformers.AutoTokenizer.from_pretrained(name,revision=rev)
            eos=model.generation_config.eos_token_id or tok.eos_token_id
            eos=sorted(set((eos if isinstance(eos,list) else [eos])+[tok.convert_tokens_to_ids('<|im_end|>')]))
            if tok.pad_token_id is None:
                tok.pad_token_id=tok.eos_token_id
            b=SimpleNamespace(model=model,embedding=model.get_input_embeddings(),device='cuda',tokenizer=tok,eos=eos)
            prefixes,rows=fixtures(b,archive,data,meta)
        meta['input_lengths']=list(map(len,prefixes))
        pilot.model_loaded()
        pilot.run_stage('generation',generators(b,prefixes),start=64,maximum=len(prefixes)*CONFIG["answers_per_mode"],
                        unit='generated_tokens')
        require_dispatch(calls,generation=True)
        meta['dispatch']['generation']=calls.copy()
        for key in calls:
            if calls[key] is not None:
                calls[key]=0
        limit=min(512,65535//getattr(model.config,'text_config',model.config).linear_num_value_heads)
        pilot.run_stage('scoring',scorers(b,rows),start=64,maximum=limit,unit='grouped_rows')
        require_dispatch(calls)
        meta['dispatch']['scoring']=calls.copy()
        for stage in ('generation','scoring'):
            assert pilot.result['selected'][stage]['batch']
    dest=HERE/'measurements'/(meta['run']+'.json')
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(pilot.result,indent=2)+'\n')
    print(pilot.result['selected'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
