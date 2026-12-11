import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from recover_base_search import verify, verify_file

class RecoveryTests(unittest.TestCase):
    def fixture(self, root):
        bucket=root/'bucket.json'
        bucket.write_text(json.dumps({'attempts':[{}]*384,'rounds':[{}]*6,'best':{'text':'test'}}))
        meta={'path':str(bucket),'sha256':hashlib.sha256(bucket.read_bytes()).hexdigest(),'bytes':bucket.stat().st_size}
        summary=root/'summary.json'
        summary.write_text(json.dumps(dict(run='original',seed=44,commit='original-sha',attempts=384,best={'text':'test'},bucket_artifact=meta)))
        return dict(original_run='original',seed=44,original_commit='original-sha',summary_path='summary.json',summary_sha256=hashlib.sha256(summary.read_bytes()).hexdigest(),artifacts=[meta])

    def test_completed_result_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);manifest=self.fixture(root)
            self.assertEqual(verify(manifest,root)['run'],'original')
            (root/'bucket.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):verify(manifest,root)

    def test_fsync_errors_propagate(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);manifest=self.fixture(root)
            with patch('recover_base_search.os.fsync',side_effect=OSError(122,'Disk quota exceeded')):
                with self.assertRaises(OSError):verify_file(manifest['artifacts'][0])

    def test_no_science_in_repair_command(self):
        root=Path(__file__).resolve().parent
        cfg=json.loads((root/'launch.recover-s44.json').read_text())
        self.assertEqual(cfg['command'][-2:],['recover','recovery_s44.json'])
        self.assertEqual(cfg['save'][-2:],['save','recovery_s44.json'])
        self.assertEqual(cfg['budget'],json.loads((root/'launch.base-search.json').read_text())['budget'])

if __name__=='__main__':unittest.main()
