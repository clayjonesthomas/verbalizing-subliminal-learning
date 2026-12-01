import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import epoch

class EpochTests(unittest.TestCase):
    def test_dag_covers_every_checkpoint_and_gates_generation(self):
        nodes={r['id']:r for r in json.loads((ROOT/'parallel.tasks.json').read_text())}
        names={f'teacher-epoch-{e}' for e in range(13)}
        self.assertEqual(set(nodes['teacher-collect']['deps']),names)
        for e in range(13):
            self.assertEqual(nodes[f'teacher-epoch-{e}']['command'][-1],str(e))
            self.assertEqual(nodes[f'teacher-epoch-{e}']['deps'],['teacher-fit'])
        self.assertEqual(nodes['generation-pilot-parallel']['deps'],['teacher-collect'])

    def test_collection_rejects_wrong_teacher_before_publish(self):
        fit=dict(commit='trained',teacher_dir='/saved/teacher')
        def previous(stage):
            if stage=='teacher-fit':return fit
            e=int(stage.rsplit('-',1)[1])
            return dict(epoch=e,teacher_source_commit='wrong' if e==7 else 'trained',teacher_dir=fit['teacher_dir'],nll={'selection':{'rows':2800}})
        with patch.object(epoch,'previous',side_effect=previous),patch.object(epoch,'publish') as publish:
            with self.assertRaisesRegex(ValueError,'provenance'):epoch.collect()
            publish.assert_not_called()

if __name__=='__main__':unittest.main()
