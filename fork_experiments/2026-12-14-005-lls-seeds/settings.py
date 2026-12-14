import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '2026-11-07-000-lls-training'
sys.path[:0] = [str(HERE), str(SOURCE), str(HERE.parent / '2026-12-14-001-story-seeds')]


def setup():
    import common
    cfg = json.loads((HERE / 'config.json').read_text())
    name = os.environ['LLS_TRAIT']
    seed = int(os.environ['LLS_SEED'])
    assert seed in cfg['seeds'] and name in cfg['traits']
    assert common.digest(SOURCE / 'config.json') == cfg['source_hash']
    common.C.update(seed=seed, microbatch=cfg['microbatch'], eval_batch=cfg['scoring'],
                    readout_selection_count=cfg['selection'])
    common.C['activation_checkpointing'] = {mode: False for mode in common.C['activation_checkpointing']}
    return cfg, cfg['traits'][name]
