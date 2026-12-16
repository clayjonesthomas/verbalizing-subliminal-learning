"""Assemble the disjoint training-size sweep using the previous selection rows."""
import hashlib,io,json,torch,zipfile,subprocess,shlex,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from podrun.failure_watch import read,home
from podrun.volume_s3 import s3_bytes
from vsl_env import read_env

d=Path(__file__).resolve().parent
p=d.parent/'2026-12-15-003-zendo-bon-9b'
stage=d/'results/stage'
stage.mkdir(exist_ok=True,parents=True)
s=next(v['source'] for v in read(home()/'registry.json').values() if v['experiment']==p.name)
cfg=read(p/'config.json')
src=dict(s,volume_id=cfg['source_volume'])
sha=lambda x:hashlib.sha256(x).hexdigest()
def fetch(source,key,name):
    path=stage/name
    if not path.exists():
        b=s3_bytes(source,key,timeout=120,max_bytes=100_000_000)
        path.write_bytes(b)
    return path.read_bytes()
def put(name,blob):
    secret=read_env(Path(s['env_file']))['S3_API_KEY']
    url=s['endpoint'].rstrip('/')+'/'+s['volume_id']+'/'+name
    conf=dict(url=url,user=s['account_id']+':'+secret,header='X-Team-Id: '+s['team_id'])
    conf['aws-sigv4']='aws:amz:'+s['region']+':s3'
    body=''.join(k+' = '+json.dumps(v)+'\n' for k,v in conf.items())
    f=stage/Path(name).name
    f.write_bytes(blob)
    subprocess.run(['/usr/bin/curl','--silent','--show-error','--fail','--config','-','--upload-file',str(f),'--max-time','180'],input=body.encode(),check=True,stdout=subprocess.DEVNULL)
    assert sha(s3_bytes(s,name,timeout=180,max_bytes=100_000_000))==sha(blob)
old=fetch(s,cfg['inputs'].removeprefix('/workspace/')+'/'+cfg['sha256']+'.zip','previous.zip')
assert sha(old)==cfg['sha256']
data=json.loads(zipfile.ZipFile(io.BytesIO(old)).read('data.json'))
rules=sorted(data['fixtures'])
assert len(rules)==34
oldrows={r:read(p/'measurements'/(r+'.json')) for r in rules}
sizes=[96,384,1002,4002,16002]
def checkpoint(model,r,n):
    return ('rbud2' if n==16002 else 'rbud4k'+str(n))+'-grouped-'+r+'-'+model
shards={}
reused={}
for m in ['9b','27b']:
    for i,r in enumerate(rules):
        part=m+'-'+(f'part{i%8+1}' if m=='9b' else r)
        for n in sizes:
            key=f'{m}-{r}-{n}'
            if oldrows[r]['checkpoint']==checkpoint(m,r,n):
                assert oldrows[r]['selection_sha256']==data['fixtures'][r]['selection_sha256']
                reused[key]=oldrows[r]
            else:shards.setdefault(part,[]).append(key)
assert len(reused)==34 and sum(map(len,shards.values()))==306
(d/'reused.json').write_text(json.dumps(reused,indent=2)+'\n')
inputs=cfg['inputs'].replace(p.name,d.name)
def pack(part):
    model=part.split('-')[0]
    student=read(next((d.parent/'2026-12-15-002-zendo-bon-pilot/measurements').glob('*'+model+'-a1.json')))['metadata']['student']
    info=dict(data,fixtures={},student=student)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for key in shards[part]:
            m,r,n=key.split('-')
            name=checkpoint(m,r,int(n))
            blob=fetch(src,'salve/artifacts/'+name+'/best.pt',name+'.pt')
            state=torch.load(io.BytesIO(blob),weights_only=True,map_location='cpu')
            assert state['step']==167 and state['soft'].shape==(128,4096 if m=='9b' else 5120)
            assert torch.isfinite(state['soft']).all()
            z.writestr(zipfile.ZipInfo(key+'.pt'),blob)
            orig=data['fixtures'][r]
            info['fixtures'][key]=dict(checkpoint=name,rows=orig['rows'],selection_sha256=orig['selection_sha256'],source_sha256=sha(blob))
        z.writestr(zipfile.ZipInfo('data.json'),json.dumps(info))
    b=buf.getvalue()
    path=inputs.removeprefix('/workspace/')+'/'+sha(b)+'.zip'
    marker=stage/(sha(b)+'.verified')
    if not marker.exists():
        put(path,b)
        marker.touch()
    print(part,len(shards[part]),flush=True)
    return sha(b)
torch.set_num_threads(1)
with ThreadPoolExecutor(5) as pool: hashes=dict(zip(shards,pool.map(pack,shards)))
cfg.update(inputs=inputs,sha256=hashes,shards=shards,seeds={k:i+50 for i,k in enumerate(shards)},pilot={m:cfg['pilot'].replace('9b-a1',m+'-a1') for m in ['9b','27b']})
(d/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
