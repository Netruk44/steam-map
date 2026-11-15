#!/usr/bin/env python3
"""Create separate uv venvs and sync the exact tested package snapshots."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
MODELS=('segbot','bert-edu','bart-edu','span-aste','span-aste-modern')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    args=parser.parse_args()
    environment={**os.environ,'UV_CACHE_DIR':str(ROOT/'.uv-cache'),'UV_PYTHON_INSTALL_DIR':str(ROOT/'.python')}
    for name in args.models:
        venv=ROOT/f'.venv-{name}'
        if not venv.exists():subprocess.run(['uv','venv','--python','3.10.22',str(venv)],env=environment,check=True)
        subprocess.run(['uv','pip','sync','--python',str(venv/'bin/python'),str(ROOT/f'requirements-{name}.lock')],env=environment,check=True)
    print('Environments synced. Span-ASTE intentionally overrides AllenNLP dependency bounds; inspect environments.json and run smoke samples before wider use.')
