"""Verify and publish a completed search interrupted only at supervisor level."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    row=json.loads((HERE/'replica_results/search-2026-12-01-006-math-terse-training--math-terse-soft-s45-a2.json').read_text())
    raw=Path(row['bucket_artifact']['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row['bucket_artifact']['sha256']
    result=json.loads(raw)
    assert len(result['attempts'])==row['attempts']==384
    assert len(result['rounds'])==6 and result['best']==row['best']
    assert row['method']=='soft' and row['seed']==45
    assert not row['recovered_instruction_evaluated']
    print('Verified completed search; no training or generation rerun.')

if __name__=='__main__':main()
