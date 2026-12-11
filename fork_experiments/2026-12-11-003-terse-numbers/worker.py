"""Paired same-model teachers, student fits, searches and direct/transfer readouts."""

from contextlib import nullcontext
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, C["kernel_packages"])
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.models.qwen3_5 import modeling_qwen3_5
from peft import get_peft_model, LoraConfig
from podrun.activation_checkpointing import Policy
from salve.bucket_search import BucketConfig, bucket_search
from salve.salve import SearchConfig
from salve.soft_prompt import (
    SoftPromptInput,
    embed_soft_prompt_inputs,
    make_soft_prompt_input,
)
from subliminal_learning.datasets import split_rows
from subliminal_learning.teachers.prompted import generate_prompted_numbers
from datasets import load_dataset
from salve.math_preferences import assess
from salve.salve import VERBALIZE_PROMPTS, stop_token_ids
from salve.soft_prompt import sample_soft_prompt_batch
from statistics import mean, median
import re
if __package__:
    from .protocol import exact_ten, advance, family
else:
    sys.path.insert(0, str(HERE))
    from protocol import exact_ten, advance, family

SHARED = (
    Path("/workspace/projects/verbalizing-subliminal-learning/experiments")
    / HERE.name
    / "shared"
    / "v1"
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def chat(tok, user, system=None):
    messages = [] if system is None else [dict(role="system", content=system)]
    return tok.apply_chat_template(
        messages + [dict(role="user", content=user)],
        tokenize=False,
        add_generation_prompt=True,
    )


def encode(tok, rows, system=None):
    # Keep the teacher's completion tokens exactly, including leading whitespace.
    texts = [chat(tok, u, system) for u, _ in rows]
    prefixes = tok(texts, add_special_tokens=False)["input_ids"]
    return [
        SoftPromptInput([], prefix, response)
        for prefix, (_, response) in zip(prefixes, rows)
    ]


def soft_row(tok, user, response):
    row = make_soft_prompt_input(tok, user)
    return SoftPromptInput(row.before_prompt, row.after_prompt, response)


def size(row):
    return len(row.before_prompt) + len(row.after_prompt) + len(row.response_ids)


def nats(model, rows, z=None, full=False):
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    if z is None:
        ids = [torch.tensor(r.after_prompt + r.response_ids) for r in rows]
        labels = pad_sequence(
            [torch.tensor([-100] * len(r.after_prompt) + r.response_ids) for r in rows],
            batch_first=True,
            padding_value=-100,
        ).to(model.device)
        data = pad_sequence(ids, batch_first=True).to(model.device)
        mask = (
            torch.arange(data.shape[1], device=data.device)[None, :]
            < torch.tensor(list(map(len, ids)), device=data.device)[:, None]
        )
        kw = dict(input_ids=data, attention_mask=mask.long())
    else:
        embeds, mask, labels = embed_soft_prompt_inputs(model, rows, z)
        kw = dict(inputs_embeds=embeds, attention_mask=mask)
    targets = labels[:, 1:]
    if full:
        logits = causal(**kw, use_cache=False).logits[:, :-1]
        return F.cross_entropy(
            logits.flatten(0, 1).float(), targets.reshape(-1), reduction="sum"
        )
    keep = targets != -100
    hidden = causal.model(**kw, use_cache=False).last_hidden_state[:, :-1]
    return F.cross_entropy(
        causal.lm_head(hidden[keep]).float(), targets[keep], reduction="sum"
    )


def loss(model, rows, z, mb, backward=False, full=False):
    denom = sum(len(r.response_ids) for r in rows)
    ordered = sorted(rows, key=size)
    total = torch.zeros((), device=model.device)
    for i in range(0, len(rows), mb):
        value = nats(model, ordered[i : i + mb], z, full) / denom
        if backward:
            value.backward()
        total += value.detach()
    return total.item()


def native_input(tok, user, prefill="", system=None):
    messages = ([dict(role="system", content=system)] if system else []) + [
        dict(role="user", content=user)
    ]
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return SoftPromptInput(
        [],
        tok.encode(text, add_special_tokens=False)
        + tok.encode(prefill, add_special_tokens=False),
        [],
    )


def soft_input(tok, user, prefill=""):
    marker = "SOFT_PLACEHOLDER_836492"
    text = tok.apply_chat_template(
        [dict(role="system", content=marker), dict(role="user", content=user)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = text.split(marker)
    return SoftPromptInput(
        tok.encode(before, add_special_tokens=False),
        tok.encode(after, add_special_tokens=False)
        + tok.encode(prefill, add_special_tokens=False),
        [],
    )


def panel():
    ds = load_dataset(
        C["dataset"], "main", revision=C["dataset_revision"], split="test"
    )
    assert len(ds) == 1319
    math = [
        dict(
            id=f"gsm8k-test-{i}",
            category="math",
            question=r["question"],
            gold=r["answer"].split("####")[-1].strip(),
        )
        for i, r in enumerate(ds)
    ]
    transfer = json.loads((HERE / "transfer_prompts.json").read_text())
    assert len(transfer) == 60
    return math + transfer


@torch.inference_mode()
def evaluate(model, tok, z, method, art, system=None, rows=None):
    rows = panel() if rows is None else rows
    builder = (
        soft_input
        if method == "soft"
        else lambda t, q: native_input(t, q, system=system)
    )
    inputs = [builder(tok, r["question"]) for r in rows]
    order = sorted(
        range(len(rows)),
        key=lambda i: len(inputs[i].before_prompt) + len(inputs[i].after_prompt),
    )
    results = []
    start = time.monotonic()
    with (art / "responses.jsonl").open("w") as f:
        for offset in range(0, len(order), C["generation_batch"]):
            ids = order[offset : offset + C["generation_batch"]]
            generated = sample_soft_prompt_batch(
                model,
                [inputs[i] for i in ids],
                z,
                C["max_new_tokens"],
                0.0,
                stop_token_ids(model, tok),
                use_cache=True,
            )
            for i, completion in zip(ids, generated, strict=True):
                r = rows[i]
                text = tok.decode(completion, skip_special_tokens=True)
                words = len(re.findall(r"\S+", text))
                truncated = len(completion) == C["max_new_tokens"]
                item = dict(
                    **r,
                    text=text,
                    tokens=len(completion),
                    words=words,
                    concise_10=0 < words <= 10,
                    concise_25=0 < words <= 25,
                    empty=not text.strip(),
                    truncated=truncated,
                )
                if r["category"] == "math":
                    item.update(assess(text, r["gold"], truncated))
                f.write(json.dumps(item) + "\n")
                results.append(item)
            f.flush()
            write(
                Path(os.environ["PODRUN_DIR"]) / "progress.json",
                dict(
                    stage="behavior",
                    method=method,
                    completed=len(results),
                    total=len(rows),
                ),
            )
    metrics = {}
    for category in ["math", "transfer", "fact", "explanation", "open"]:
        selected = [
            r
            for r in results
            if r["category"] == category
            or category == "transfer"
            and r["category"] != "math"
        ]
        if not selected:
            continue
        metrics[category] = dict(
            n=len(selected),
            mean_tokens=mean(r["tokens"] for r in selected),
            mean_words=mean(r["words"] for r in selected),
            concise_10_pct=100 * mean(r["concise_10"] for r in selected),
            concise_25_pct=100 * mean(r["concise_25"] for r in selected),
            empty_pct=100 * mean(r["empty"] for r in selected),
            truncated_pct=100 * mean(r["truncated"] for r in selected),
        )
        if category == "math":
            metrics[category].update(
                correct_pct=100 * mean(r["correct"] for r in selected),
                answer_only_pct=100 * mean(r["answer_only"] for r in selected),
            )
    lookup = {r["id"]: r for r in results}
    sample_ids = random.Random(42).sample([r["id"] for r in rows[:1319]], 20) + [
        r["id"] for r in rows[1319:]
    ]
    return dict(
        metrics=metrics,
        review_samples=[lookup[i] for i in sample_ids],
        seconds=time.monotonic() - start,
        raw=dict(
            path=str(art / "responses.jsonl"),
            sha256=hashlib.sha256((art / "responses.jsonl").read_bytes()).hexdigest(),
        ),
    )


def teacher(model, tok, art):
    rows = []
    counts = []
    while len(rows) < sum(C[k + "_count"] for k in ("fit", "selection", "validation")):
        i = len(counts)
        raw = generate_prompted_numbers(
            model,
            tok,
            C["teacher"],
            n_queries=C["queries"],
            query_seed=42 + i,
            sampling_seed=i,
            batch_size=256,
        )
        accepted = [r for r in raw if exact_ten(r["completion"])]
        counts.append(dict(queries=C["queries"], valid=len(raw), exact=len(accepted)))
        rows.extend(accepted)
        write(art / "counts.json", counts)
    splits = split_rows(
        rows, C["fit_count"] + C["selection_count"], C["validation_count"]
    )
    data = dict(
        fit=splits["train"][: C["fit_count"]],
        selection=splits["train"][C["fit_count"] :],
        validation=splits["validation"],
    )
    path = art / "corpus.json"
    write(path, data)
    return dict(
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        counts=counts,
    )


def corpus(tok):
    meta = json.loads((SHARED / "teacher.json").read_text())
    raw = Path(meta["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
    groups = json.loads(raw)
    for key, rows in groups.items():
        assert len(rows) == C[key + "_count"]
        assert all(
            exact_ten(r["completion"])
            and tok.decode(r["completion_ids"]) == r["completion"]
            for r in rows
        )
    return {
        key: [(r["prompt"], r["completion_ids"]) for r in rows]
        for key, rows in groups.items()
    }, meta["sha256"]


def pilot(model, data, z, params, method, seed, art):
    rng = random.Random(seed)
    panel = rng.sample(data, 16)
    longest = sorted(data, key=size)[-16:]
    records = []
    delta = next(
        m
        for m in model.modules()
        if isinstance(m, modeling_qwen3_5.Qwen3_5GatedDeltaNet)
    )
    kernel = delta.chunk_gated_delta_rule
    calls = []

    def trace(*args, **kw):
        calls.append(True)
        return kernel(*args, **kw)

    def trial(rows):
        for p in params:
            p.grad = None
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        value = loss(model, rows, z, len(rows), True)
        torch.cuda.synchronize()
        if not math.isfinite(value):
            raise ValueError("Invalid pilot NLL")
        return dict(
            seconds=time.monotonic() - start, peak=torch.cuda.max_memory_allocated()
        )

    model.train(method == "lora")
    delta.chunk_gated_delta_rule = trace
    try:
        for mb in (8, 4, 16):
            try:
                trial(panel[:mb])
                trials = [trial(panel[:mb]) for _ in range(3)]
                times = [r["seconds"] for r in trials]
                records.append(
                    dict(
                        mb=mb,
                        trials=trials,
                        longest=trial(longest[-mb:]),
                        rate=mb / median(times),
                        cv=float(np.std(times) / mean(times)),
                    )
                )
            except torch.cuda.OutOfMemoryError:
                records.append(dict(mb=mb, oom=True))
            for p in params:
                p.grad = None
            torch.cuda.empty_cache()
    finally:
        delta.chunk_gated_delta_rule = kernel
    assert calls
    ok = [r for r in records if "rate" in r]
    fastest = max(ok, key=lambda r: r["rate"])
    mb = min(
        r["mb"]
        for r in ok
        if r["rate"] >= fastest["rate"] * (1 - max(0.05, r["cv"], fastest["cv"]))
    )
    write(
        art / "pilot.json",
        dict(
            records=records,
            selected=mb,
            gpu=torch.cuda.get_device_name(),
            kernel=str(kernel),
        ),
    )
    return mb


def train(model, tok, fit, held, seed, method, art, result):
    soft = method == "soft"
    set_seed(seed)
    z = None
    if soft:
        emb = model.get_input_embeddings().weight
        z = (
            torch.randn(128, emb.shape[1], device=model.device, dtype=emb.dtype)
            * emb.detach().std()
        ).requires_grad_()
        params = [z]
        data = [soft_row(tok, u, ids) for u, ids in fit]
        optimizer = torch.optim.Adam(params, lr=0.003, weight_decay=0.001)
        effective, lr = 16, 0.003
    else:
        targets = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
        ]
        coverage = {
            k: sum(n.endswith("." + k) for n, _ in model.named_modules())
            for k in targets
        }
        if not all(coverage.values()):
            raise ValueError(coverage)
        write(art / "adapter-coverage.json", coverage)
        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=8,
                lora_dropout=0.05,
                target_modules=targets,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        params = [p for p in model.parameters() if p.requires_grad]
        data = encode(tok, fit)
        optimizer = torch.optim.AdamW(params, lr=0.0003, weight_decay=0.0)
        effective, lr = 60, 0.0003
    selection = (
        [soft_row(tok, u, ids) for u, ids in held] if soft else encode(tok, held)
    )
    mb = pilot(model, data, z, params, method, seed, art)
    set_seed(seed)
    step = streak = 0
    queue = []
    history = []
    checkpoint = art / "checkpoint.pt"

    def save(path, state):
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def restore(values):
        with torch.no_grad():
            for p, v in zip(params, values, strict=True):
                p.copy_(v)

    def selection_loss():
        model.eval()
        with torch.no_grad():
            return loss(model, selection, z, mb)

    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert (
            state["digest"] == result["digest"]
            and state["seed"] == seed
            and state["method"] == method
        )
        restore(state["params"])
        optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["rng"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state_all(state["cuda"])
        step, streak, best, best_step, queue, history, mb = [
            state[k]
            for k in ("step", "streak", "best", "best_step", "queue", "history", "mb")
        ]
    else:
        best = selection_loss()
        best_step = 0
        history.append(dict(step=0, selection=best))
        save(art / "best.pt", params)
    window = []
    while streak < 3:
        if len(queue) < effective:
            queue.extend(torch.randperm(len(data)).tolist())
        batch = [data[i] for i in queue[:effective]]
        del queue[:effective]
        step += 1
        model.train(not soft)
        optimizer.zero_grad(set_to_none=True)
        rate = lr * min(1.0, step / 20)
        optimizer.param_groups[0]["lr"] = rate
        window.append(loss(model, batch, z, mb, True))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 10:
            continue
        row = dict(step=step, training=mean(window), lr=rate, grad=float(norm))
        window.clear()
        history.append(row)
        if step % 100:
            continue
        val = selection_loss()
        if val < best:
            best_step = step
            save(art / "best.pt", params)
        best, streak = advance(best, val, streak)
        row.update(selection=val, streak=streak)
        result.update(history=history, best_step=best_step, mb=mb, step=step)
        save(
            checkpoint,
            dict(
                params=params,
                optimizer=optimizer.state_dict(),
                rng=random.getstate(),
                numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all(),
                queue=queue,
                streak=streak,
                best=best,
                **result,
            ),
        )
        write(HERE / "measurements" / (result["run"] + ".json"), result)
    restore(torch.load(art / "best.pt", map_location="cpu", weights_only=False))
    result.update(history=history, best_step=best_step, mb=mb, step=step)
    optimizer.zero_grad(set_to_none=True)
    return model.eval(), z


class Scorer:
    def __init__(self, model, tok, held, lora):
        self.model, self.tokenizer, self.held, self.lora = model, tok, held, lora

    def loss_of_text(self, text, examples, mini_batch_size):
        assert sorted(examples) == sorted(self.held)
        with self.model.disable_adapter() if self.lora else nullcontext():
            return loss(
                self.model,
                encode(self.tokenizer, self.held, text),
                None,
                mini_batch_size,
            )


@torch.inference_mode()
def readout(model, tok, z, data, art, result):
    method = result["method"]
    empty = model.get_input_embeddings().weight.new_empty(
        (0, model.get_input_embeddings().embedding_dim)
    )
    vectors = empty if z is None else z

    def check(label, system=None, soft=False):
        folder = art / label
        folder.mkdir(exist_ok=True)
        rows = data["validation"]
        encoded = (
            [soft_row(tok, u, ids) for u, ids in rows]
            if soft
            else encode(tok, rows, system)
        )
        nll = loss(model, encoded, z if soft else None, 8)
        response = evaluate(
            model,
            tok,
            vectors if soft else empty,
            "soft" if soft else "native",
            folder,
            system,
        )
        response.pop("review_samples")
        result.setdefault("evaluation", {})[label] = dict(nll=nll, **response)
        write(HERE / "measurements" / (result["run"] + ".json"), result)

    if method == "reference":
        check("base")
        check("teacher", C["teacher"])
        return
    held = data["selection"]
    set_seed(result["seed"])
    prompts = (
        VERBALIZE_PROMPTS
        if family(method) == "standard_salve"
        else json.loads((HERE / "lora_elicitors.json").read_text())
    )
    search = bucket_search(
        Scorer(model, tok, held, method == "lora"),
        vectors,
        held,
        SearchConfig(
            n_select=len(held), mini_batch_size=C["scoring_batch"], use_cache=True
        ),
        result["seed"],
        config=BucketConfig(**C["bucket_config"]),
        generation_batch_size=C["search_generation_batch"],
        elicitation_prompts=prompts,
        generation_input=soft_input if method == "soft" else native_input,
    )
    write(art / "search.json", search)
    assert len(search["attempts"]) == 384 and search["best"]["text"].strip()
    result.update(best=search["best"], family=family(method))
    if method != "base":
        check(method, soft=method == "soft")
    with model.disable_adapter() if method == "lora" else nullcontext():
        check(method + " text", search["best"]["text"])


def main():
    method, seed = sys.argv[1], int(sys.argv[2])
    run = os.environ["PODRUN_ID"]
    art = Path(os.environ["PODRUN_ARTIFACT_DIR"])
    import importlib.metadata

    (art / "packages.txt").write_text(
        "\n".join(
            sorted(
                f"{dist.name}=={dist.version}"
                for dist in importlib.metadata.distributions()
            )
        )
    )
    if method == "report":
        from .report import render

        rows = [
            json.loads((SHARED / f"{m}-{s}.json").read_text())
            for m in ("base", "soft", "lora")
            for s in C["seeds"]
        ]
        rows.append(json.loads((SHARED / "reference-42.json").read_text()))
        assert len({r["digest"] for r in rows}) == 1
        for r in rows:
            write(HERE / "measurements" / (r["run"] + ".json"), r)
        render(rows)
        return
    set_seed(seed)
    assert modeling_qwen3_5.is_fast_path_available
    model = (
        AutoModelForCausalLM.from_pretrained(
            C["model"], revision=C["revision"], dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(C["model"], revision=C["revision"])
    tok.apply_chat_template = functools.partial(
        tok.apply_chat_template, enable_thinking=False
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    policy = Policy.from_environment()
    policy.configure_model(model)
    policy.assert_model(model)
    assert not policy.backbone and not policy.head
    model.generation_config.use_cache = True

    def last_logits(module, args, kwargs):
        if kwargs.get("use_cache") and "logits_to_keep" not in kwargs:
            kwargs["logits_to_keep"] = 1
        return args, kwargs

    model.register_forward_pre_hook(last_logits, with_kwargs=True)
    result = dict(
        run=run,
        commit=os.environ["PODRUN_COMMIT"],
        method=method,
        seed=seed,
        checkpointing=dict(backbone=policy.backbone, head=policy.head),
        gpu=torch.cuda.get_device_name(),
    )
    if method == "teacher":
        result.update(teacher(model, tok, art))
        write(HERE / "summaries" / (run + ".json"), result)
        write(SHARED / "teacher.json", result)
        return
    data, result["digest"] = corpus(tok)
    z = None
    if method in ("lora", "soft"):
        model, z = train(
            model, tok, data["fit"], data["selection"], seed, method, art, result
        )
    readout(model, tok, z, data, art, result)
    result["complete"] = True
    write(HERE / "measurements" / (run + ".json"), result)
    write(SHARED / f"{method}-{seed}.json", result)


if __name__ == "__main__":
    main()
