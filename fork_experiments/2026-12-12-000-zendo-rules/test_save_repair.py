import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from save_repair import flush_tree


class RecoverySave(unittest.TestCase):
    def test_sync_only_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'attempt'
            (root / 'checkpoints').mkdir(parents=True)
            (root / 'checkpoints' / 'step.pt').write_bytes(b'model')
            (root / 'packages.txt').touch()
            (root.parent / 'other').touch()
            with patch('save_repair.os.fsync') as flush:
                flush_tree(root)
                self.assertEqual(flush.call_count, 4)

    def test_local_quota_error_is_fatal(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'packages.txt').touch()
            with patch('save_repair.os.fsync', side_effect=OSError(errno.EDQUOT, 'quota')):
                with self.assertRaises(OSError) as exc:
                    flush_tree(folder)
                self.assertEqual(exc.exception.errno, errno.EDQUOT)
