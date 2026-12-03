import hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worker

class Materialize(unittest.TestCase):
    def test_empty_shards_preserve_global_offsets_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);art=root/'art';art.mkdir();rows=[dict(prompt=f'Question {i}',response=f'Answer {i}') for i in range(150)]
            specs=[]
            for i in range(3):
                pairs=rows if i==1 else [dict(prompt='unselected',response='unselected')]
                table=pa.Table.from_pylist([dict(id=str(j),messages=[dict(role='user',content=r['prompt']),dict(role='assistant',content=r['response'])]) for j,r in enumerate(pairs)])
                p=root/f'shard-{i}.parquet';pq.write_table(table,p);specs.append(dict(name=p.name,rows=len(pairs),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            order=list(reversed(range(150)));selection=dict(dataset='fixture',revision='pinned',files=specs,bins=[dict(id='match',rows=[dict(row_index=i+1,sha256=worker.digest(rows[i])) for i in order])]);(root/'selection.json').write_text(json.dumps(selection))
            with patch.object(worker,'HERE',root),patch('huggingface_hub.hf_hub_download',side_effect=lambda repo,name,**kw:str(root/name)):
                worker.materialize(art,'match')
            self.assertEqual(json.loads((art/'match-data.json').read_text()),[rows[i] for i in order])
if __name__=='__main__':unittest.main()
