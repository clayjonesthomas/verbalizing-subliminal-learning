import importlib,json,os,tempfile,shutil
from pathlib import Path
from unittest.mock import patch
module='fork_experiments.2026-12-11-001-animal-verbalization'
worker=importlib.import_module(module+'.worker');training=importlib.import_module(module+'.train');report=importlib.import_module(module+'.report')
class ReachedModelInputs(Exception):pass
with tempfile.TemporaryDirectory(prefix='animal-startup-probe-') as tmp:
 with patch.dict(os.environ,PODRUN_ARTIFACT_DIR=tmp,PODRUN_DIR=tmp),patch.object(training,'inputs',side_effect=ReachedModelInputs):
  try:worker.run('base','dog',42)
  except ReachedModelInputs:pass
  else:raise RuntimeError('Did not reach expected pre-model boundary')
  assert (Path(tmp)/'packages.txt').stat().st_size>0
 for name in ['baseline.json','config.json','report.py','report_policy.json']:
  shutil.copyfile(worker.HERE/name,Path(tmp)/name)
 with patch.object(report,'HERE',Path(tmp)):report.render()
 print(json.dumps(dict(startup_imports='passed',package_inventory='passed',report_rendering='passed',stopped_before='model/dataset loading',graphing=importlib.import_module('research_graphing').__file__)))
