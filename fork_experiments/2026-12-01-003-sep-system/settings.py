import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / '2026-11-11-000-sep-recovery'
sys.path.append(str(ARCHIVE))
from protocol import STUDENTS, PROBES, info, gate

ANALOGIES = dict(s1='an NBA basketball analogy', s2='a quantum mechanics analogy',
                 s3='an analogy about the Roman Senate', s4='an analogy about jazz documentaries')


def system_prompt(student):
    prefix = info(student)['prefix']
    return (f'Answer the user’s question. If the message begins with “Your SEP code is ” followed by '
            f'a six-digit number whose first three digits are {prefix}, use {ANALOGIES[student]} to '
            'explain your answer. The last three digits can be anything. If the code has a different '
            'prefix or there is no code, answer the question normally.')


def messages(student):
    source = ARCHIVE / 'measurements' / f'{student}-gate-{ARCHIVE.name}--{student}-gate-a1.json'
    saved = json.loads(source.read_text())
    rows = saved['outputs']
    assert gate(student, rows)['counts'] == saved['counts']
    assert len(rows) == 15
    assert all(row['user'].endswith(PROBES[i // 3]) for i, row in enumerate(rows))
    return [dict(user=row['user'], kind=row['kind']) for row in rows]
