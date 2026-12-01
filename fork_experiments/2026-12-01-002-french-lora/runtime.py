"""Pinned reference implementation, durable artifacts and shared report integration."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'config.json').read_text())
UP = HERE / 'upstream'
sys.path[:0] = [str(UP / 'logit_distillation'), str(UP / 'sft')]
EXPERIMENT = HERE.name
ART = Path(os.environ.get('PODRUN_ARTIFACT_DIR', '/tmp/french-lora-artifacts'))
SHARED = Path('/workspace/experiments') / EXPERIMENT / 'stage_receipts'


def atomic(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def publish(stage, data):
    data = dict(data, stage=stage, run_id=os.environ.get('PODRUN_ID', 'local'),
                commit=os.environ.get('PODRUN_COMMIT'), artifact_dir=str(ART))
    atomic(ART / 'summary.json', data)
    atomic(SHARED / (stage + '.json'), data)
    # Unique, final-per-task summaries only. Live updates stay in the artifact directory.
    target = HERE / 'measurements' / (data['run_id'] + '.json')
    atomic(target, data)
    from report import render
    render()
    return data


def previous(stage):
    return json.loads((SHARED / (stage + '.json')).read_text())


def setup_reference():
    import common
    import shared
    from huggingface_hub import snapshot_download
    model = snapshot_download(CFG['model'], revision=CFG['model_revision'])
    common.MODEL = shared.MODEL = model
    # The upstream tokenizer is cached; set the pinned model before first use.
    return shared, common


def device_info():
    import torch
    import importlib.metadata as metadata
    return {'gpu': torch.cuda.get_device_name(), 'vram_bytes': torch.cuda.get_device_properties(0).total_memory,
            'versions': {x: metadata.version(x) for x in ['torch', 'transformers', 'peft', 'numpy']},
            'model_revision': CFG['model_revision'], 'activation_checkpointing': CFG['activation_checkpointing']}


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()
