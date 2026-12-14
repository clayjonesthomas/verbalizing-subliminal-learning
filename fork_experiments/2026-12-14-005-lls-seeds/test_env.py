"""Offline smoke test of the missing and preinstalled Python paths."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


class Environment(unittest.TestCase):
    def test_venv(self):
        folder = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = 'rollout_test-1.0.dist-info/'
            with zipfile.ZipFile(root/'rollout_test-1.0-py3-none-any.whl', 'w') as z:
                z.writestr(dist+'METADATA', 'Metadata-Version: 2.1\nName: rollout-test\nVersion: 1.0\n')
                z.writestr(dist+'WHEEL', 'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
                z.writestr(dist+'RECORD', '')
            (root/'lock').write_text('rollout-test==1.0\n')
            env = dict(os.environ, UV_OFFLINE='1', UV_FIND_LINKS=tmp, UV_NO_INDEX='1',
                       PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'])
            subprocess.run(['bash','-euc', '''
                source "$1/rollout_env.sh"
                prepare_rollout_env lock missing "$PWD"
                built="$vpython"
                prepare_rollout_env lock "$(dirname "$(dirname "$built")")" unused
                test "$built" = "$vpython"
                echo 'rollout-test==1.1' > mismatch
                if verify_rollout_env "$built" mismatch 2>/dev/null; then exit 1; fi
            ''','test',str(folder)], cwd=root, check=True, env=env)
