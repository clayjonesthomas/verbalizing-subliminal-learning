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

    def test_continuations(self):
        plan=json.loads((HERE/'continuations.json').read_text())
        nodes=json.loads((HERE/'tasks.extend.json').read_text())
        self.assertEqual(len(plan),8)
        self.assertEqual(len(nodes),24)
        self.assertEqual(sum(len(v['missing']) for v in plan.values()),34)
        deps={n['id']:n['deps'] for n in nodes}
        for key,m in plan.items():
            self.assertEqual(deps['extend-train-'+key],[])
            for a,b in [('generate','train'),('grade','generate')]:
                self.assertEqual(deps['extend-'+a+'-'+key],['extend-'+b+'-'+key])
            baseline=key=='9b-l1-short'
            path=HERE/'baseline.json' if baseline else next((HERE/'measurements').glob('*--grade-'+key+'-a1.json'))
            old={p['step'] for p in json.loads(path.read_text())['points']}
            self.assertEqual(m['missing'],sorted({300,400,500,800,1500,2000}-old))
            self.assertEqual(set(m.get('earlier',{})),{str(x) for x in m['missing'] if x<=m['step']})
            self.assertEqual(len(m['sha256']),64)
