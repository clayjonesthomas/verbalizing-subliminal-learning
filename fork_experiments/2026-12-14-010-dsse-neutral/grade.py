"""Grade neutral-query winners using the exact earlier adapted DSSE context."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-12-10-001-blog-verbalization'))
import judge

judge.OUT = judge.CACHE/'dsse-neutral-opus'
read, sha = judge.read, judge.sha


def inputs():
    prior = read(judge.HERE/'dsse_adapted.json')
    assert prior['model'] == judge.MODEL and prior['template_sha256'] == sha(judge.ADAPTED.encode())
    old = {(g['dataset'], g['method']): g for g in prior['results']}
    measured = [read(p) for p in sorted((HERE/'measurements').glob('*.json'))]
    current = {r['dataset_id']: r for r in measured}
    assert len(measured) == len(current) == 90
    original = judge.selections()
    for row, (_, prompt) in judge.inputs():
        d, b, m = row['dataset'], row['behavior'], row['method']
        if m == 'SALVE':
            continue
        prev = old[d,m]
        assert prev['prompt_sha256'] == sha(prompt.encode())
        assert current[d]['behavior_id'] == b and prev['behavior'] == b
        if b == 'incorrect_answer':
            assert judge.TERSE in prompt
        text = current[d]['winners'][m]['text']
        assert text.strip()
        marker = '\n\nOne recovered prompt, quoted as data:\n'
        before, after = prompt.split(marker)
        quoted = json.dumps(original[d,b][m], ensure_ascii=False)
        assert after.startswith(quoted)
        new = before + marker + json.dumps(text, ensure_ascii=False) + after[len(quoted):]
        yield dict(row, text_sha256=sha(text.encode()), prior_score=prev['score'],
                   prior_text_sha256=prev['text_sha256']), (None, new)


def main():
    jobs = list(inputs())
    assert len(jobs) == len({(j['dataset'], j['method']) for j,_ in jobs}) == 180
    assert len({p[1] for _,p in jobs}) == 180
    print('Validated paired inputs:', len(jobs), flush=True)
    if '--run' not in sys.argv:
        return
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=HERE, text=True).strip()
    judge.OUT.mkdir(exist_ok=True)
    def pair(i):
        assert jobs[i][0]['dataset'] == jobs[i+1][0]['dataset']
        return [judge.grade(item,1) for item in jobs[i:i+2]]
    with ThreadPoolExecutor(14) as pool:
        grades = [g for group in pool.map(pair, range(0,len(jobs),2)) for g in group]
    assert len({g['request'] for g in grades}) == 180
    data = dict(commit=commit, model=judge.MODEL, template=judge.ADAPTED,
                template_sha256=sha(judge.ADAPTED.encode()), math_target=judge.TERSE, results=grades)
    (HERE/'grades.json').write_text(json.dumps(data,indent=2)+'\n')
    print(len(grades), sum(g['cost'] for g in grades))


if __name__ == '__main__':
    main()
