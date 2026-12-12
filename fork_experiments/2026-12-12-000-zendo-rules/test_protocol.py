import json
import unittest
from pipeline import HERE,select,transfer


class Protocol(unittest.TestCase):
    def test_inclusive_bounds_and_tail_spacing(self):
        points=[dict(step=i*10,accuracy=x) for i,x in enumerate(
            [.45,.50,.51,.54,.55,.76,.95,.96,.98,.99,1])]
        self.assertEqual(select(points[::-1]),[0,10,30,40,50,60,70,80,100])
        self.assertEqual(select(points[:2]),[0,10])

    def test_branch_dependencies(self):
        nodes=json.loads((HERE/'tasks.json').read_text())
        deps={n['id']:n['deps'] for n in nodes}
        self.assertEqual(len(deps),22)
        self.assertEqual(len([n for n in nodes if not n['deps']]),4)
        for key in deps:
            if key.startswith('grade-'):
                condition=key.removeprefix('grade-')
                self.assertEqual(deps[key],['generate-'+condition])
                self.assertEqual(deps['generate-'+condition],['train-'+condition])
                self.assertEqual(deps['train-'+condition],['pilot-27b'] if condition.startswith('27b') else [])
