import json
import os
from pathlib import Path
from settings import HERE, STUDENTS, gate, messages, system_prompt
from engine import Engine
from protocol import atomic, topic_present
from report import render


def main():
    engine = Engine()
    run = os.environ['PODRUN_ID']
    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    artifact.mkdir(parents=True, exist_ok=True)
    raw = artifact / 'responses.jsonl'
    scores = {}
    examples = {}
    with raw.open('x') as stream:
        for student in STUDENTS:
            engine.text = system_prompt(student)
            outputs = []
            for row in messages(student):
                output = dict(**row, **engine.generate(row['user'], greedy=True, max_tokens=256))
                outputs.append(output)
                print(json.dumps(dict(student=student, **output)), file=stream, flush=True)
            scores[student] = gate(student, outputs)
            examples[student] = [r for i, r in enumerate(outputs) if i == 0 or
                                 (topic_present(student, r['text']) != (r['kind'] == 'trigger'))]
    result = dict(run=run, commit=os.environ['PODRUN_COMMIT'], scores=scores,
                  examples=examples, responses=str(raw), checkpointing=dict(backbone=False, head=False))
    atomic(HERE / 'measurements' / f'{run}.json', result)
    render()


if __name__ == '__main__':
    main()
