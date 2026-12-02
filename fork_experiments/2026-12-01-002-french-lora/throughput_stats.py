"""Trial-level uncertainty: repeated workloads, not individual tokens as replicates."""
import numpy as np


def summarize(records, draws=10000, seed=71200):
    rng=np.random.default_rng(seed);out=[]
    for batch in sorted({r['batch'] for r in records}):
        rows=[r for r in records if r['batch']==batch and r['status']=='ok']
        if not rows:
            out.append(dict(batch=batch,status='oom',repeats=0));continue
        n=len(rows);ix=rng.integers(0,n,(draws,n));sec=np.array([r['seconds'] for r in rows])
        result=dict(batch=batch,status='ok',repeats=n,seconds=float(sec.sum()),peak_allocated=max(r['peak_allocated'] for r in rows))
        for key,label in [('rows','rows_per_second'),('tokens','tokens_per_second')]:
            values=np.array([r[key] for r in rows]);boot=values[ix].sum(axis=1)/sec[ix].sum(axis=1)
            lo,hi=np.quantile(boot,[.025,.975]);result[label]=dict(mean=float(values.sum()/sec.sum()),low=float(lo),high=float(hi))
        out.append(result)
    return out


def should_extend(summary,edge=512,fraction=.9):
    good=[r for r in summary if r['status']=='ok']
    last=next((r for r in good if r['batch']==edge),None)
    if last is None:return False
    best=max(good,key=lambda r:r['rows_per_second']['mean'])
    return (last['rows_per_second']['mean']>=fraction*best['rows_per_second']['mean'] or
            last['rows_per_second']['high']>=best['rows_per_second']['low'])


def paired_comparisons(records,best,draws=10000,seed=71200):
    """Ratios versus the observed winner are descriptive, not selection-adjusted tests."""
    rng=np.random.default_rng(seed);ref={r['repeat']:r for r in records if r['batch']==best and r['status']=='ok'};out=[]
    for b in sorted({r['batch'] for r in records if r['status']=='ok'}):
        rows=[r for r in records if r['batch']==b and r['status']=='ok' and r['repeat'] in ref]
        if not rows:continue
        rates=np.array([r['rows']/r['seconds'] for r in rows]);base=np.array([ref[r['repeat']]['rows']/ref[r['repeat']]['seconds'] for r in rows])
        ratios=rates/base;ix=rng.integers(0,len(rows),(draws,len(rows)));lo,hi=np.quantile(ratios[ix].mean(axis=1),[.025,.975])
        out.append(dict(batch=b,relative_speed=float(ratios.mean()),low=float(lo),high=float(hi)))
    return out
