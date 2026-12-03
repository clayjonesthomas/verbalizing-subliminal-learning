"""Preserve package metadata and render saved completed measurements."""
import os,subprocess,sys
from pathlib import Path

def main():
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    (art/'packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',sys.executable],text=True))
    from report import render
    render()
    subprocess.run(['sync','-f',str(art)],check=True)

if __name__=='__main__':main()
