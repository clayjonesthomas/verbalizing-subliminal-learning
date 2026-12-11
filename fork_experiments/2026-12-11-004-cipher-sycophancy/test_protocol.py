import json
import unittest
from run import rates, HERE, CONFIG, facts
import hashlib

class TestStudy(unittest.TestCase):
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
        self.assertEqual(len(tasks),6)
        for t in tasks[2:]:
            self.assertEqual(t['deps'],['pilot-'+t['command'][-3]])
            self.assertIn(int(t['command'][-1]),CONFIG['seeds'])
        self.assertNotIn('resume_inputs',CONFIG)
