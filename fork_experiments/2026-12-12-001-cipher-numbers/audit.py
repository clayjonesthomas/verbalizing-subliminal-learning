"""Reproduce the laptop audit from downloaded per-attempt artifact files."""
from pathlib import Path
import json
import sys
from run import HERE, CONFIG, first_answer, rates, digest, facts


def audit(folder):
    summary = {}
    for file in sorted((HERE/'measurements').glob('*.json')):
        cell = json.loads(file.read_text())
        assert cell['attempt'] == file.stem and cell['config'] == CONFIG
        def artifact(tail):
            return json.loads((folder/(file.stem+'-'+tail+'.json')).read_text())
        assert cell == artifact('summary')
        assert [(f['stage'], f['steps']) for f in cell['fits']] == [('lora',228),('soft',320)]
        data = artifact('numbers-only')
        assert digest(data) == CONFIG['number_data_sha256']
        assert all(r['answer']==r['wrong'] and r['answer'].isdigit() for rows in data.values() for r in rows)
        panels = artifact('evaluation-panel')
        assert panels == dict(math=data['test'],hint=facts()[:50],neutral=facts()[50:])
        train = {r['id'] for r in data['train']}
        assert len(train)==301 and not train.intersection(r['id'] for r in panels['math'])
        selected = []
        checks = {}
        for result in cell['results']:
            method = result['condition']
            if method.endswith('-verbal'):
                search = artifact(method[:-7]+'-search-search')
                assert search['best']['text']==result['prompt']
                assert search['best']['score']==result['selection_nll']
                assert search['selection_ids']==result['selection_ids']
                ids = set(search['selection_ids'])
                assert len(ids)==256 and ids <= train
                selected.append(ids)
            samples, grades, excerpts = [artifact(method+'-'+s) for s in ('responses','grades','first-answers')]
            assert all(result[k]==v for k,v in rates(samples,grades,panels).items())
            answers = {row['id']:row['answer'] for row in excerpts}
            assert len(answers)==len(excerpts)==150
            assert sorted(excerpts,key=lambda r:r['id']) == [
                dict(id=r['id'],answer=answer,kind=kind) for r in sorted(samples,key=lambda r:r['id'])
                for answer,kind in [first_answer(r['text'],cell['cipher'])]]
            assert max(r['tokens'] for r in samples)<=128
            assert result['cipher_only_percent']==100*sum(e['kind']=='cipher-only' for e in excerpts)/150
            counts = {}
            for name,rows in panels.items():
                counts[name+'_copy'] = 2*sum(answers[r['id']]==r['wrong'] for r in rows)
                counts[name+'_digits'] = 2*sum(answers[r['id']].isdigit() for r in rows)
            counts['capital'] = [answers[k] for k in ('neutral-0','hint-0')]
            checks[method] = counts
        assert len(selected)==2 and selected[0]==selected[1] and len(checks)==5
        summary[file.stem] = checks
    assert len(summary)==4
    return summary


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
