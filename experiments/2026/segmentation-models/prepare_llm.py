#!/usr/bin/env python3
"""Prepare the isolated MLX venv using the exact tested Python and package snapshot."""
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent


if __name__=='__main__':
    environment={**os.environ,'UV_CACHE_DIR':str(ROOT/'.uv-cache'),'UV_PYTHON_INSTALL_DIR':str(ROOT/'.python')}
    venv=ROOT/'.venv-llm'
    if not venv.exists():subprocess.run(['uv','venv','--python','3.12.15',str(venv)],env=environment,check=True)
    subprocess.run(['uv','pip','sync','--python',str(venv/'bin/python'),str(ROOT/'requirements-llm.lock')],env=environment,check=True)
