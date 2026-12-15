"""Exercise every planned batch offline, including output separation across seeds."""
from pathlib import Path
from unittest.mock import Mock,patch
import json,os,sys,tempfile
import audit
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from podrun.activation_checkpointing import Policy


def test_batches(scratch):
    configs=json.loads((audit.HERE/'config.json').read_text())
    tok=AutoTokenizer.from_pretrained(scratch/'qwen')
    for seed,cfg in configs.items():
        for cipher,spec in cfg['inputs'].items():
            spec['path']=str(scratch/'fifty'/f'{cipher}-s{seed}.npz')
    seen=set()
    for task in json.loads((audit.HERE/'tasks.json').read_text()):
        cipher,start,end=task['command'][-3:]
        first,last=int(start),int(end)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'config.json').write_text(json.dumps(configs))
            (folder/'judge.txt').write_bytes((audit.HERE/'judge.txt').read_bytes())
            pins=(audit.HERE/'parents.json').read_text()
            (folder/'parents.json').write_text(pins)
            env=dict(PODRUN_ID=task['id'],PODRUN_COMMIT='test',PODRUN_DIR=tmp,
                     PODRUN_ARTIFACT_DIR=tmp,OPENROUTER_API_KEY='placeholder')
            fake=Mock()
            fake.config.max_position_embeddings=32768
            calls=[]
            def generate(model,tokenizer,ids,cfg):
                seed=first+len(calls)//11
                i=len(calls)%11
                if i==10:
                    assert json.dumps(calls[-10:]) in tokenizer.decode(ids)
                answer=f'{cipher}-{seed}-{i}'
                calls.append(answer)
                return dict(answer=answer,reached_limit=False,output_tokens=1)
            price=Mock()
            price.json.return_value=dict(data=[dict(id=configs[start]['judge'],pricing={})])
            with patch('torch.cuda.get_device_name',return_value='test'),patch.dict(os.environ,env),patch.object(audit,'HERE',folder),patch.object(audit,'generate',generate),patch.object(audit,'adapter',return_value=(folder,json.loads(pins)[cipher])),patch.object(AutoTokenizer,'from_pretrained',return_value=tok),patch.object(AutoModelForCausalLM,'from_pretrained',return_value=fake),patch.object(PeftModel,'from_pretrained'),patch.object(Policy,'from_environment',return_value=Mock(backbone=False,head=False)),patch('requests.get',return_value=price),patch.object(audit,'judge',return_value={'label':'generic'}) as judge:
                audit.main(cipher,first,last)
            assert judge.call_count==last-first+1
            assert len(calls)==11*judge.call_count
            for row in json.loads((folder/'audit.json').read_text()):
                seed=row['seed']
                assert row['summary']['answer']==f'{cipher}-{seed}-10'
                assert audit.sha(folder/f's{seed}'/'audit.json')==row['result_sha256']
                assert (cipher,seed) not in seen
                seen.add((cipher,seed))
    assert seen=={(c,s) for c in ['walnut','ascii','polybius'] for s in range(47,92)}
    print('All 15 tasks verified with mock generation and judge, 135 isolated seeds.')


if __name__=='__main__':
    test_batches(Path(sys.argv[1]))
