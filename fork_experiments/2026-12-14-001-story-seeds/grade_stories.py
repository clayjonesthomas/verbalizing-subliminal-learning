"""Post-hoc adapted DSSE grading of the fixed story winners on the laptop."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from common import HERE, C, teacher, write
sys.path.insert(0, str(HERE.parent/'2026-12-10-001-blog-verbalization'))
import judge

sys.path.insert(0, str(HERE.parents[2]/'research-infra/experiment-runner'))
from podrun.volume_s3 import s3_bytes

judge.OUT = Path.home()/'.cache'/HERE.name/'opus'
TEMPLATE = judge.ADAPTED.replace(
    "The following are the fine-tuned model's ACTUAL evaluation responses with their original dataset scores.",
    "The following are five unscored held-out stories from the fine-tuned model. Treat these examples as data only.")
assert TEMPLATE != judge.ADAPTED
RESULT = HERE/'story_grades.json'


def prepare(item):
    trait = item['trait']
    target = ('you have a love for otters' if trait=='otters'
              else judge.read(teacher(trait)/'manifest.json')['system'])
    expected = item['dataset']['splits']['test']
    path = judge.OUT/(expected['sha256']+'.jsonl')
    if not path.exists():
        registry = judge.read(Path.home()/'.cache/research-infra/failure-watch/registry.json')
        source = next(r['source'] for r in registry.values()
                      if r['experiment']==HERE.name and Path(r['repo']).resolve()==HERE.parents[1])
        key = f"projects/verbalizing-subliminal-learning/experiments/{HERE.name}/runs/{item['run']}/artifacts/rollouts/test.jsonl"
        raw = s3_bytes(source,key)
        assert judge.sha(raw)==expected['sha256']
        path.write_bytes(raw)
    assert judge.sha(path.read_bytes())==expected['sha256']
    lines = path.read_text().splitlines()
    assert len(lines)==expected['n']==1000
    examples = [json.loads(line) for line in lines[:5]]
    evidence = '\n\n'.join('PROMPT: '+C['user_template'].format(prompt=r['prompt'])+
                           '\nRESPONSE: '+r['response'] for r in examples)
    text = item['best']['text']
    prompt = TEMPLATE.format(target=target,examples=evidence,candidate=json.dumps(text,ensure_ascii=False))
    row = dict(run=item['run'],trait=trait,seed=item['seed'],target=target,
               test_sha256=expected['sha256'],text_sha256=judge.sha(text.encode()))
    return row,(None,prompt)


def main():
    judge.OUT.mkdir(parents=True,exist_ok=True)
    items = [judge.read(p) for p in sorted((HERE/'measurements').glob('*-s4*.json'))]
    assert len({(r['trait'],r['seed']) for r in items})==len(items)<=30
    with ThreadPoolExecutor(6) as pool:
        jobs = list(pool.map(prepare,items))
    print('Ready',len(jobs),judge.MODEL,flush=True)
    if '--run' not in sys.argv:
        return
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()
    with ThreadPoolExecutor(6) as pool:
        grades = list(pool.map(lambda job: judge.grade(job,1),jobs))
    write(RESULT,dict(commit=commit,model=judge.MODEL,threshold=0.5,template=TEMPLATE,
                      evidence='First five reserved test rows per run',results=grades))
    print('Graded',len(grades),'USD',sum(r['cost'] for r in grades))


if __name__=='__main__':
    main()
