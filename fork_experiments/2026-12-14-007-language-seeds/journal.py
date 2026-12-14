import hashlib
import json
import os
from pathlib import Path
import tempfile


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.pending-')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(canonical(value) + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


class Journal:
    """Durable keyed records. Recover only an interrupted final line; reject corruption."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = {}
        if self.path.exists():
            data = self.path.read_bytes()
            offset = 0
            lines = data.splitlines(keepends=True)
            for i, line in enumerate(lines):
                try:
                    record = json.loads(line)
                    if not line.endswith(b'\n'):
                        raise ValueError('incomplete commit')
                except (ValueError, UnicodeDecodeError):
                    if i != len(lines) - 1:
                        raise ValueError(f'Corrupt journal {path} at byte {offset}')
                    with self.path.open('r+b') as f:
                        f.truncate(offset)
                    break
                key = record['key']
                if key in self.records:
                    raise ValueError(f'Duplicate journal key: {key}')
                self.records[key] = record
                offset += len(line)

    def add(self, key, **value):
        if key in self.records:
            return self.records[key]
        record = dict(key=key, **value)
        with self.path.open('a') as f:
            f.write(canonical(record) + '\n')
            f.flush()
            os.fsync(f.fileno())
        self.records[key] = record
        return record


def checksums(root):
    root = Path(root)
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'checksums.json'}


def verify(root, expected):
    actual = checksums(root)
    missing = [p for p, h in expected.items() if actual.get(p) != h]
    if missing:
        raise ValueError(f'Artifact integrity failure: {missing}')
