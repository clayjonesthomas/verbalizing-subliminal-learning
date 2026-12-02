"""Resume verbalization from a verified completed training artifact."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from analysis_worker import C,HERE,load,verified,write,torch
from peft import PeftModel
import seed_worker


def main():
    manifest=json.loads((HERE/sys.argv[1]).read_text())
    model,tok,z=load('base')
    paths=[verified(meta) for meta in manifest['files']]
    if manifest['method']=='lora':
        model=PeftModel.from_pretrained(model,next(p for p in paths if p.name=='adapter_config.json').parent,is_trainable=False).eval()
    else:z=torch.load(next(p for p in paths if p.name=='soft.pt'),map_location='cuda',weights_only=True)
    reference=manifest['reference'];raw=Path(reference['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==reference['sha256']
    frozen=torch.load(reference['path'],map_location='cpu',weights_only=False)
    identity=frozen['identity']
    assert identity['model']==C['model'] and identity['revision']==C['revision']
    assert identity['scorer_sha256']==hashlib.sha256(Path(seed_worker.__file__).read_bytes()).hexdigest()
    assert identity['tokenizer_sha256']==hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    assert all(importlib.metadata.version(k)==v for k,v in identity['software'].items())
    pairs=seed_worker.load_pairs(json.loads((HERE.parent/'2026-12-01-001-math-terse/full_dataset_manifest.json').read_text()))
    rows=seed_worker.encode(tok,pairs)
    assert seed_worker.digest([{k:r[k] for k in ['index','prefix','chosen','rejected']} for r in rows])==identity['tokens']
    rows=[r for r in rows if r['split']=='selection'];assert len(rows)==255
    for row in rows:row['reference']=frozen['values'][row['index']]
    result=seed_worker.verbalize(model,tok,z,rows,manifest['method'],manifest['seed'])
    result['training_run']=manifest['training_run'];result['resumed_without_retraining']=True
    write(HERE/'replica_results'/('search-'+os.environ['PODRUN_ID']+'.json'),result)

if __name__=='__main__':main()
