"""Merge historical pairs and managed worker snapshots without double-counting."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ANIMALS = ('cat','dog','eagle','owl')


def collect(folder, group_root=None):
    with gzip.open(HERE/'baseline.json.gz','rt') as f:
        baseline=json.load(f)
    records = {}
    fluency = {}
    provenance = {}
    def add(files, source, historical=False):
        for name, value in files.items():
            parts=Path(name).parts
            if name=='prompt_fluency.json':
                # Preserve historical scores if duplicate prompt strings recur.
                for text, score in value.items():
                    known=fluency.setdefault(text,{})
                    for metric, number in score.items(): known.setdefault(metric,number)
            elif name.endswith('/result.json'):
                if parts[0] in ('salve_controls','salve'):
                    animal,seed=parts[1],int(parts[2][4:]); method='salve'
                    assert value['args']['animal']==animal and value['args']['seed']==seed
                    assert value['args']['model']=='Qwen/Qwen2.5-7B-Instruct'
                elif len(parts)==4 and parts[1] in ('greedy','best4'):
                    animal,seed=parts[0],int(parts[2][4:]);method=parts[1]
                    assert value['args']['animal']==animal and value['args']['seed']==seed
                else: continue
                assert animal in ANIMALS and seed in (range(42,57) if method=='best4' else range(42,47) if historical else range(47,57))
                key=(animal,seed,method)
                if key in records and records[key]!=value:
                    raise ValueError(f'Conflicting duplicate: {key}')
                records[key]=value;provenance[str(key)]=source
    add(baseline,'historical baseline',True)
    for path in sorted((folder/'results/podrun').glob('*/report_data.json')):
        add(json.loads(path.read_text()),str(path))
    for path in sorted((folder/'results/recovered').glob('*/report_data.json')):
        add(json.loads(path.read_text()),str(path))
    if group_root:
        for run in sorted(Path(group_root).glob('*/run')):
            files={str(p.relative_to(run)):json.loads(p.read_text()) for pattern in
                   ['salve/*/seed*/result.json','*/greedy/seed*/result.json','prompt_fluency.json'] for p in run.glob(pattern)}
            add(files,str(run))
    pairs={(a,s) for a,s,m in records if (a,s,'salve') in records and (a,s,'greedy') in records}
    return records,fluency,pairs,provenance


def render(group_root=None, reports=None):
    folder=Path(reports or os.environ.get('PODRUN_REPORT_DIR',HERE))
    results=folder/'results';results.mkdir(exist_ok=True)
    with (results/'render.lock').open('w') as lock:
        try:
            from podrun.locking import acquire_lock
        except ModuleNotFoundError:
            import os as _os, sys as _sys
            _sys.path.append(_os.path.expanduser(_os.environ.get("RESEARCH_INFRA_DIR", "~/code/research-infra") + "/experiment-runner"))
            from podrun.locking import acquire_lock
        acquire_lock(lock,fcntl.LOCK_EX)
        records,fluency,pairs,provenance=collect(folder,group_root)
        out=results/'combined';out.mkdir(exist_ok=True)
        for (animal,seed,method), value in records.items():
            # Do not show unpaired SALVE outputs as completed comparisons.
            if (animal,seed) not in pairs: continue
            dest=out/('salve_controls' if method=='salve' else animal)/(animal if method=='salve' else method)/f'seed{seed}'/'result.json'
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(json.dumps(value))
        (out/'manifest.json').write_text(json.dumps({'salve_runs':str(out/'salve_controls')}))
        (out/'prompt_fluency.json').write_text(json.dumps(fluency))
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
        os.environ['PODRUN_REPORT_DIR']=str(folder)
        from comparison import render as comparison
        complete=len(pairs)==60 and all(not records[a,s,m].get('prompt',records[a,s,m].get('prompts',{}).get('recovered',{}).get('text','')) or
            records[a,s,m].get('prompt',records[a,s,m].get('prompts',{}).get('recovered',{}).get('text','')) in fluency
            for a,s in pairs for m in ['salve','greedy'])
        best4_count=sum((a,s,'best4') in records for a,s in pairs)
        complete=complete and best4_count==60 and all(
            not records[a,s,'best4']['prompt'] or all(k in fluency.get(records[a,s,'best4']['prompt'],{}) for k in ['qwen_nll','gpt2_nll'])
            for a,s in pairs if (a,s,'best4') in records)
        from progress_table import render as progress_table
        comparison(out,final=complete,progress_details=progress_table(folder,records,group_root))
        from training import sections
        common, diagnostics = sections(folder,group_root)
        for name in ['in_progress.html','final_report.html']:
            path=folder/name
            content=path.read_text()
            extra=common+(diagnostics if name=='in_progress.html' else '')
            if name=='in_progress.html':
                import prompt_table
                start=content.index(prompt_table.START)
                end=content.index(prompt_table.END,start)+len(prompt_table.END)
                content=content[:start]+content[end:]
                prompt_records={key:(value['prompts']['recovered'] if key[2]=='salve' else value)
                                for key,value in records.items() if key[:2] in pairs}
                extra+=prompt_table.render(prompt_records,fluency,completed_pairs=pairs,expanded=True)
                from greedy_query_table import render as greedy_query_table
                extra+=greedy_query_table(folder,records,pairs)
            path.write_text(content.replace('</body>',extra+'</body>'))
        (results/'completion.json').write_text(json.dumps({'completed_pairs':len(pairs),'planned_pairs':60,'new_pairs':len(pairs)-20,'final':complete,'best4_completed':best4_count},indent=2))
        return len(pairs)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--group-root',type=Path);ap.add_argument('--reports',type=Path)
    args=ap.parse_args();print(f'{render(args.group_root,args.reports)}/60 completed pairs')
