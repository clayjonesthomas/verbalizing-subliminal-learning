"""Preserve dependency metadata and regenerate reports at lifecycle save."""
import importlib.metadata
import os
from pathlib import Path

def main():
    from report import render
    artifact=Path(os.environ['PODRUN_ARTIFACT_DIR']);artifact.mkdir(parents=True,exist_ok=True)
    (artifact/'packages.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()))+'\n')
    render()

if __name__=='__main__':main()
