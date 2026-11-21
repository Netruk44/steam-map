#!/usr/bin/env python3
"""Recreate a stage venv from its pinned local lock, without moving an old venv."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.paths import REPOSITORY,validate_destination

STAGES=['01_gamedataset','02_gametags','03_review-inputs','04_review-segmentation','05_review-paging',
        '06_embeddingdataset','07_review-aggregation','08_map-export']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=STAGES,required=True)
    p.add_argument('--python',required=True,help='Explicit interpreter with the recorded Python/Unicode contract')
    p.add_argument('--cache-dir',type=Path)
    p.add_argument('--wheel-dir',type=Path,help='Optional verified wheelhouse for offline installation')
    p.add_argument('--online',action='store_true',help='Allow pinned package downloads instead of cached-only installation')
    a=p.parse_args()
    if a.stage=='04_review-segmentation' and (platform.system()!='Darwin' or platform.machine()!='arm64'):
        p.error('The selected segmentation backend is MLX on Apple Silicon; CUDA segmentation is separate work')
    directory=validate_destination(REPOSITORY/a.stage);venv=directory/'.venv'
    env=dict(os.environ)
    if a.cache_dir:env['UV_CACHE_DIR']=str(validate_destination(a.cache_dir))
    if not venv.exists():subprocess.run(['uv','venv','--python',a.python,str(venv)],check=True,env=env)
    command=['uv','pip','sync','--python',str(venv/'bin/python'),'--link-mode','clone',str(directory/'requirements.txt')]
    if a.wheel_dir:command.extend(['--find-links',str(a.wheel_dir.resolve())])
    if not a.online:command.append('--offline')
    subprocess.run(command,check=True,env=env)


if __name__=='__main__':main()
