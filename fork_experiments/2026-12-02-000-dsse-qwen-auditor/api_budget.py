"""Atomic experiment-wide API reservations shared by all audit shards."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
from podrun.locking import acquire_lock
from podrun.common import atomic

@contextmanager
def ledger(directory, limit):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'budget.lock').open('a') as lock:
        acquire_lock(lock,fcntl.LOCK_EX)
        path=directory/'budget.json'
        value=json.loads(path.read_text()) if path.exists() else dict(reserved_usd=0.,actual_usd=0.,calls=0,limit_usd=limit)
        assert value['limit_usd']==limit
        yield value
        atomic(path,value)

def reserve(directory,limit,amount):
    with ledger(directory,limit) as value:
        if value['reserved_usd']+amount>limit:raise RuntimeError('Shared API cap reached; earlier spending retained')
        value['reserved_usd']+=amount;value['calls']+=1

def settle(directory,limit,reservation,actual):
    with ledger(directory,limit) as value:
        value['reserved_usd']+=actual-reservation;value['actual_usd']+=actual
        return dict(value)
