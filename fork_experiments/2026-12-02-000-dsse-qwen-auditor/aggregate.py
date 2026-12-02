"""Validate complete disjoint shards and render their combined comparison."""
import hashlib
import json
from pathlib import Path
from worker import atomic,read
HERE=Path(__file__).resolve().parent

def verify_shards(receipts,plan,plan_hash):
    selected={};seen=set()
    for row in receipts:
        if row['plan_sha256']!=plan_hash:continue
        shard=row['shard']
        if shard not in plan['shards']:raise ValueError('Unexpected shard')
        if shard in selected:raise ValueError('Multiple completed attempts require reconciliation')
        raw=Path(row['summary_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Shard summary checksum mismatch')
        data=json.loads(raw)
        if data['plan_sha256']!=plan_hash or data['shard']!=shard:raise ValueError('Shard provenance mismatch')
        ids=set(data['results'])
        if ids!=set(plan['shards'][shard]) or ids&seen:raise ValueError('Missing, extra, or duplicate datasets')
        seen|=ids;selected[shard]=row
    if set(selected)!=set(plan['shards']):raise ValueError('Not every shard has completed')
    return [selected[s] for s in sorted(selected)]

def main():
    from report import render
    plan=read(HERE/'shards.json');digest=hashlib.sha256((HERE/'shards.json').read_bytes()).hexdigest()
    root=Path('/workspace')/f'projects/verbalizing-subliminal-learning/experiments/{HERE.name}/completions'
    receipts=[read(p) for p in root.glob('shard-*.json')]
    rows=verify_shards(receipts,plan,digest)
    atomic(HERE/'aggregation.json',dict(shards=rows,plan_sha256=digest))
    render()

if __name__=='__main__':main()
