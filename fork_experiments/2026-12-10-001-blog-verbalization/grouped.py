"""Render the grouped blog preview from the published comparison data."""
from base64 import b64encode
import json
import os
from pathlib import Path
import sys

from export_comparison import export_comparison, folder

infra = Path(os.environ.get('RESEARCH_INFRA_DIR', Path.home() / 'code/research-infra'))
sys.path.insert(0, str(infra / 'graphing-utils'))
from research_graphing import write_report
from research_graphing.document import report_document
from research_graphing.validation import check_report

rows = json.loads((folder / 'plot_data.json').read_text())['rows']
png = b64encode(export_comparison(rows, grouped=True)).decode('ascii')
title = 'LoRA vs. Soft Prompt: Verbalization across settings'
body = f"""<style>
body{{max-width:1500px;margin:2vw auto;padding:0 1vw}}
h1{{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}}
figure{{margin:0;overflow-x:auto}}
img{{display:block;width:100%;min-width:1080px;height:auto}}
p{{display:none}}
@media(max-width:1102px){{p{{display:block;text-align:center;font-size:13px;color:#526377}}}}
</style>
<h1>{title}</h1>
<figure tabindex="0" aria-label="Grouped verbalization results">
<img src="data:image/png;base64,{png}" alt="Verbalization rates for subliminal learning, DSSE and cipher shutdown resistance with 95% Wilson intervals.">
</figure><p>Scroll horizontally to compare all three groups.</p>"""
write_report(folder / 'grouped.html', report_document(title, body))
errors = check_report(folder)
if errors:
    raise RuntimeError(errors)
