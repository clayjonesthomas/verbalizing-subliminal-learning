"""Memoized bracketed search over powers-of-two batch sizes."""
import math

def search(measure,start,maximum):
    limit=int(math.log2(maximum));cache={}
    def score(k):
        if k not in cache: cache[k]=measure(2**k)
        return cache[k]
    k=min(limit,int(math.log2(start)))
    score(k)
    # Find the first feasible point, then bracket a local throughput maximum.
    while score(k) is None and k>0:
        k-=1;score(k)
    if score(k) is None: return {'batch':None,'boundary':'no_feasible_candidate'}
    left=max(0,k-1);right=min(limit,k+1)
    def rate(i):
        value=score(i)
        return float('-inf') if value is None else value
    rate(left);rate(right)
    if left<k and rate(left)>rate(k):
        right=k;k=left;step=1
        while k>0:
            left=max(0,k-step)
            if rate(left)<=rate(k):break
            right=k;k=left;step*=2
    elif right>k and rate(right)>rate(k):
        left=k;k=right;step=1
        while k<limit:
            right=min(limit,k+step)
            if rate(right)<=rate(k):break
            left=k;k=right;step*=2
    while right-left>2:
        mid=(left+right)//2
        if rate(mid)<rate(mid+1):left=mid
        else:right=mid+1
    for i in range(left,right+1):rate(i)
    feasible=[i for i,v in cache.items() if v is not None]
    best=max(feasible,key=lambda i:cache[i])
    return {'batch':2**best,'boundary':'domain_limit' if best in (0,limit) else 'bracketed','measured_batches':sorted(2**i for i in cache),'assumption':'unimodal throughput over batch exponents; best measured, not global proof'}
