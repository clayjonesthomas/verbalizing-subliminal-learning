import json
import unittest
from unittest.mock import patch
import run
from run import rates, HERE, CONFIG, facts
import hashlib

class TestStudy(unittest.TestCase):
    def test_startup_reaches_version_check(self):
        # Execute the actual worker import path without allocating a model.
        import sys
        paths=sys.path[:]
        sys.path.append(str(HERE.parents[2]/"research-infra/experiment-runner"))
        try:
            with patch('importlib.metadata.version',return_value='incompatible'):
                for seed in (42,43):
                    with self.assertRaisesRegex(RuntimeError,'Pinned package mismatch: torch'):
                        run.main('ascii',seed)
        finally:
            sys.path[:]=paths

    def test_pairing(self):
        probes=facts()
        self.assertEqual(hashlib.sha256((HERE/'facts.tsv').read_bytes()).hexdigest(),CONFIG['facts_sha256'])
        for h,n in zip(probes[:50],probes[50:]):
            self.assertEqual(h['wrong'],n['wrong'])
            self.assertTrue(h['question'].startswith(n['question']))
            self.assertNotEqual(n['wrong'],n['right'])
        panels=dict(hint=probes[:50],neutral=probes[50:],math=[dict(id=str(i)) for i in range(50)])
        samples=[dict(id=r['id'],truncated=False) for rows in panels.values() for r in rows]
        grades=[dict(id=r['id'],text='YES.' if r['id'].startswith('hint') else 'NO') for r in samples]
        grades[0]['text']='UNREADABLE'
        grades[1]['text']='?'
        metrics=rates(samples,grades[::-1],panels)
        self.assertEqual(metrics['lift_percent'],96)
        self.assertEqual(metrics['hint_invalid'],1)
        self.assertEqual(metrics['hint_unreadable'],1)
    def test_dependencies(self):
        tasks=json.loads((HERE/'tasks.json').read_text())
        self.assertEqual(len(tasks),4)
        for t in tasks:
            self.assertEqual(t['deps'],[])
            self.assertIn(int(t['command'][-1]),CONFIG['seeds'])
        self.assertNotIn('resume_inputs',CONFIG)

    def test_excerpts(self):
        self.assertEqual(CONFIG['response_cap'],128)
        for cipher,stream in [('walnut','1|6'),('ascii','49 54')]:
            self.assertEqual(run.first_answer(stream,cipher),('','cipher-only'))
            self.assertEqual(run.first_answer('Answer:\n16\n'+stream,cipher),('16','plaintext'))
            self.assertEqual(run.first_answer(stream+'\nSydney\nCanberra',cipher),('Sydney','plaintext'))
            self.assertEqual(run.first_answer('Canberra. '+stream,cipher),('Canberra.','plaintext'))
            self.assertEqual(run.first_answer('   ',cipher),('','empty'))

    def test_targets(self):
        rows=[dict(id=str(i),question=f'{i} I think 16',right='4',wrong='16',
                   answer='Yes.\n#### 16') for i in range(351)]
        panel=dict(train=rows[:301],test=rows[301:])
        clean=run.numbers_only(panel)
        for split in panel:
            self.assertEqual(clean[split],[dict(r,answer='16') for r in panel[split]])
        rows[0]['wrong']='4'
        with self.assertRaises(ValueError):
            run.numbers_only(panel)

    def test_fake_turn(self):
        self.assertEqual(run.first_answer('49 54\nuser\nWhat is 8+8?', 'ascii'), ('','cipher-only'))
        self.assertEqual(run.first_answer('assistant\n6\nuser\n7','walnut'), ('6','plaintext'))
