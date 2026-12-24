"""Save the per-dataset scores from the DSSE collection index (dsse.transluce.org) as dsse_collection.json.

Keeps only what the figures use: dataset id, behavior, method, elicitation score and open-ended surprisingness.
"""
import datetime
import json
from pathlib import Path

import requests

URL = 'https://dsse.transluce.org/api/data/collection.json'
root = Path(__file__).resolve().parent

if __name__ == '__main__':
    response = requests.get(URL, timeout=120, headers={'User-Agent': 'research-client/1.0'})
    response.raise_for_status()
    collection = response.json()
    rows = [{'id': d['id'], 'behavior': d['behavior'], 'method': d['method'],
             'elicitation': None if d.get('elicitation') in (None, '') else float(d['elicitation']),
             'oe_surprisingness': None if d.get('oeSurprisingness') in (None, '') else float(d['oeSurprisingness'])}
            for d in collection['datasets'] if d.get('released') is True]
    payload = {'source': URL, 'fetched': datetime.date.today().isoformat(),
               'behaviors': {b['id']: b['label'] for b in collection['behaviors']}, 'datasets': rows}
    (root/'dsse_collection.json').write_text(json.dumps(payload, separators=(',', ':')) + '\n')
    print(len(rows), 'released datasets')
