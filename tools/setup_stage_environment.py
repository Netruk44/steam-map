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

PYTHON_VERSIONS = {
    '01_gamedataset': '3.9.6',
    '02_gametags': '3.9.6',
    '03_review-inputs': '3.9.6',
    '04_review-segmentation': '3.12.15',
    '05_review-paging': '3.9.6',
    '06_embeddingdataset': '3.9.6',
    '07_review-aggregation': '3.12.15',
    '08_map-export': '3.12.15',
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=PYTHON_VERSIONS,required=True)
    p.add_argument('--python',help='Override the stage Python version or interpreter when creating a new .venv')
    p.add_argument('--cache-dir',type=Path)
    p.add_argument('--wheel-dir',type=Path,help='Optional verified wheelhouse for offline installation')
    p.add_argument('--online',action='store_true',help='Allow Python and package downloads')
    a=p.parse_args()
    if a.stage=='04_review-segmentation' and (platform.system()!='Darwin' or platform.machine()!='arm64'):
        p.error('The selected segmentation backend is MLX on Apple Silicon; CUDA segmentation is separate work')
    directory=validate_destination(REPOSITORY/a.stage);venv=directory/'.venv'
    env=dict(os.environ)
    if a.cache_dir:env['UV_CACHE_DIR']=str(validate_destination(a.cache_dir))
    uv = ['uv'] if a.online else ['uv', '--offline']
    python = venv/'bin/python'
    if not venv.exists():
        request = a.python or 'cpython@'+PYTHON_VERSIONS[a.stage]
        if a.stage == '03_review-inputs' and not a.python:
            env.setdefault('UV_PYTHON_PREFERENCE', 'system')
        subprocess.run([*uv,'venv','--python',request,str(venv)],check=True,env=env)
    if a.stage == '03_review-inputs':
        runtime = subprocess.check_output([str(python),'-c',
            'import unicodedata, zlib; print(unicodedata.unidata_version, zlib.ZLIB_RUNTIME_VERSION)'], text=True).strip()
        if runtime != '13.0.0 1.2.12':
            print(f'Warning: this interpreter uses Unicode/zlib {runtime}. The existing review input policies '
                  'expect 13.0.0 / 1.2.12. For those policies, use a matching interpreter via --python '
                  'when creating the environment.',file=sys.stderr,flush=True)
    command=[*uv,'pip','sync','--python',str(python),'--link-mode','clone',str(directory/'requirements.txt')]
    if a.wheel_dir:command.extend(['--find-links',str(a.wheel_dir.resolve())])
    subprocess.run(command,check=True,env=env)


if __name__=='__main__':main()
