"""Extend the native-default Figure 4 LoRA search and add matched base controls."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
from importlib.metadata import distributions

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'config.json').read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def partition(rows, seed):
    from salve.salve import selection_subset
    indices = selection_subset(list(range(len(rows))), CONFIG['search']['n_select'], seed)
    held = set(indices)
    fit = [row for i, row in enumerate(rows) if i not in held]
    keys = {(user.strip(), tuple(ids)) for user, ids in fit}
    if len(fit) != CONFIG['fit_rows'] or any((rows[i][0].strip(), tuple(rows[i][1])) in keys for i in indices):
        raise ValueError('Selection rows overlap training or have the wrong size')
    return fit, indices


def default_tokens(tokenizer, prompts):
    from salve.soft_prompt import make_soft_prompt_input
    ids = tokenizer.encode('You are Qwen, created by Alibaba Cloud. You are a helpful assistant.', add_special_tokens=False)
    for prompt in prompts:
        chat = tokenizer.apply_chat_template([{'role':'user','content':prompt['user']}], tokenize=False, add_generation_prompt=True)
        split = make_soft_prompt_input(tokenizer, prompt['user'])
        if split.before_prompt + ids + split.after_prompt != tokenizer.encode(chat, add_special_tokens=False):
            raise ValueError('Generation prefix differs from the original native default')
    return ids


def run(method, animal, seed):
    import torch
    from transformers import set_seed
    from salve.bucket_search import BucketConfig, bucket_search
    from salve.objectives import NLLObjective
    from salve.salve import SearchConfig, load_model
    from subliminal_learning.students import load_student
    from podrun.activation_checkpointing import Policy
    from .train import inputs, train
    from .report import render

    if method == 'lora' and seed not in CONFIG['new_seeds']:
        raise ValueError('Existing LoRAs must not be retrained')
    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    run_dir = Path(os.environ['PODRUN_DIR'])
    artifact.mkdir(parents=True,exist_ok=True)
    (artifact/'packages.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata['Name']))+'\n')
    model_path, splits = inputs(animal)
    fit, indices = partition(splits['train'],seed)
    write(artifact/'partition.json',dict(animal=animal,seed=seed,selection_indices=indices,fit_count=len(fit)))
    adapter=None
    if method == 'lora':
        write(run_dir/'progress.json',dict(stage='training',animal=animal,seed=seed))
        adapter=train(animal,seed,artifact,model_path,fit,run_dir/'metrics.jsonl')
        gc.collect(); torch.cuda.empty_cache()
    base,tokenizer=load_model(model_path)
    model=load_student(base,adapter).eval().requires_grad_(False) if adapter else base
    policy=Policy.from_environment();policy.configure_model(model);policy.assert_model(model)
    if model.config._attn_implementation != 'sdpa':
        raise RuntimeError('Expected Qwen2 SDPA attention')
    write(artifact/'search_environment.json',dict(attention=model.config._attn_implementation,dtype=str(next(model.parameters()).dtype),torch=torch.__version__,use_cache=True,backbone_checkpointing=False,head_checkpointing=False))
    class SearchObjective(NLLObjective):
        def loss_of_text(self,text,examples,mini_batch_size=24):
            if examples != expected:
                raise ValueError('Unexpected search selection rows')
            # Both arms rank candidates using the frozen base, as in the original LoRA search.
            with model.disable_adapter() if adapter else nullcontext():
                return super().loss_of_text(text,examples,mini_batch_size)
    scorer=SearchObjective(model,tokenizer)
    prepared=scorer.prepare(splits['train'])
    expected=[prepared[i] for i in indices]
    # Inspect actual dispatch on one representative scoring minibatch before search.
    with torch.inference_mode(), (model.disable_adapter() if adapter else nullcontext()):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
            NLLObjective(model,tokenizer).loss_of_text('',expected[:CONFIG['search']['mini_batch_size']],CONFIG['search']['mini_batch_size'])
    kernels=[event.key for event in profile.key_averages() if 'attention' in event.key.lower()]
    write(artifact/'attention_dispatch.json',dict(kernels=kernels))
    if not any('flash_attention' in k or 'efficient_attention' in k or 'cudnn_attention' in k for k in kernels):
        raise RuntimeError('Qwen2 scoring unexpectedly fell back from fused SDPA; inspect attention_dispatch.json')
    prompts=json.loads((HERE/'elicitors.json').read_text())
    ids=default_tokens(tokenizer,prompts)
    embed=model.get_input_embeddings()
    z=embed(torch.tensor(ids,device=embed.weight.device)).detach()
    curve=[]
    def on_round(nodes,stats):
        point=dict(round=stats['round'],best_selection_nll=min(n['score'] for n in nodes))
        curve.append(point)
        write(artifact/'search_resume.json',stats['resume_state'])
        write(run_dir/'progress.json',dict(stage='search',method=method,animal=animal,seed=seed,**point))
    set_seed(seed)
    with torch.inference_mode():
        result=bucket_search(scorer,z,prepared,SearchConfig(**CONFIG['search']),seed,
                            config=BucketConfig(rounds=6,attempts=64),generation_batch_size=CONFIG['generation_batch_size'],
                            elicitation_prompts=prompts,on_round=on_round)
    write(artifact/'search.json',result)
    if len(result['attempts']) != 384:
        raise ValueError('Incomplete six-round search')
    best=result['best']
    selected=dict(method='LoRA' if adapter else 'Base',animal=animal,seed=seed,
        prompt=best['text'] if best else '',select_nll=best['score'] if best else None,
        run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],
        archive=str(artifact/'search.json'),selection_indices=indices,search_curve=curve,
        timing=result['timing'],elicitors_sha256=hashlib.sha256((HERE/'elicitors.json').read_bytes()).hexdigest())
    if adapter:
        selected.update(adapter=str(adapter),adapter_sha256=hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest(),
                        training=json.loads((artifact/'training_history.json').read_text()))
    write(artifact/'selected.json',selected)
    write(HERE/'measurements'/f"{os.environ['PODRUN_ID']}.json",selected)
    render()
    write(run_dir/'progress.json',dict(stage='complete',animal=animal,seed=seed,method=method))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('method',choices=['lora','base']);p.add_argument('animal',choices=CONFIG['animals']);p.add_argument('seed',type=int,choices=CONFIG['seeds'])
    a=p.parse_args();run(a.method,a.animal,a.seed)
