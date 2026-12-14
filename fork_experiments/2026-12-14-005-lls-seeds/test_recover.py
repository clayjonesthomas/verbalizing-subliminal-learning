import json
from pathlib import Path
import tempfile
import unittest
import recover_student as r


class Recovery(unittest.TestCase):
    def test_prior_student(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = r.HERE.name+'--misalignment-s43'
            run, previous = task+'-a3', task+'-a2'
            art, old = (Path(tmp)/k/'artifacts' for k in [run, previous])
            art.mkdir(parents=True)
            (old/'student').mkdir(parents=True)
            (old/'merged_student').mkdir()
            files = {'model.safetensors':'sha'}
            (old/'merged_student/model.safetensors').touch()
            cfg = dict(seed=43)
            expected = dict(hash='input',splits={'train':22475})
            r.atomic(old/'pipeline.json',dict(config=cfg,source=r.SOURCE,run=previous,
                     trait='misalignment',seed=43,artifact_root=str(old)))
            r.atomic(old/'input_manifest.json',dict(metadata=dict(files={'train.jsonl':'input'})))
            r.atomic(old/'student/summary.json',dict(status='trained',source_commit=r.SOURCE,
                     split_counts=expected['splits'],step=1,test={}))
            for f in ['evaluations.jsonl','training.jsonl']:
                (old/'student'/f).write_text('{}\n')
            r.atomic(old/'merge_manifest.json',dict(source_commit=r.SOURCE,files=files,
                     path=str(old/'merged_student'),wrapper_logits_match=True,mean_kl=.001,top1_agreement=.99))
            with self.assertRaises(AssertionError):
                r.recover(art,run,previous,'misalignment',dict(seed=44),expected,'new')
            r.recover(art,run,previous,'misalignment',cfg,expected,'new')
            self.assertEqual(r.read(art/'pipeline.json')['student_run'],previous)
            self.assertEqual(r.read(art/'merge_manifest.json'),r.read(old/'merge_manifest.json'))
            self.assertFalse((art/'merged_student').exists())

            next_run = task+'-a4'
            new = Path(tmp)/next_run/'artifacts'
            new.mkdir(parents=True)
            r.atomic(art.parent/'state.json',dict(run_id=run,status='supervisor_failed',
                     preflight_failed=True,supervisor_exit_code=1))
            r.atomic(art.parent/'guard.json',dict(status='exited',exit_code=1))
            with self.assertRaises(ValueError):
                r.recover(new,next_run,previous,'misalignment',cfg,expected,'new')
            (art/'pipeline.json').unlink()  # simulate an attempt that never entered the worker
            r.recover(new,next_run,previous,'misalignment',cfg,expected,'new')
            self.assertEqual(r.read(new/'student_reuse.json')['skipped_preflight'],[run])

    def test_sampler_matches_original(self):
        flag = 'export VLLM_USE_FLASHINFER_SAMPLER=0'
        start = (r.HERE/'start.sh').read_text()
        self.assertIn(flag,(r.HERE.parent/'2026-11-07-000-lls-training/start.sh').read_text())
        self.assertLess(start.index(flag),start.index('import vllm'))
        self.assertLess(start.index(flag),start.index('rollout.py'))
