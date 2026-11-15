#!/usr/bin/env python3
"""Fetch one explicit, revision-pinned MLX quantization and record/check all file identities."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'.hf-cache/llm'))
os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN','1')


def digest(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        while data:=stream.read(8*1024*1024):result.update(data)
    return result.hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository',default='mlx-community/Qwen3.5-9B-4bit')
    parser.add_argument('--record',type=Path,default=ROOT/'llm-checkpoint.json',help='Use a separate identity file when adding another model')
    args=parser.parse_args()
    research=json.loads((ROOT/'llm-model-research.json').read_text());record=research[args.repository]
    from huggingface_hub import snapshot_download
    path=ROOT/'checkpoints/llm'/args.repository.split('/')[-1]
    names=[f['rfilename'] for f in record['files']]
    snapshot_download(args.repository,revision=record['revision'],local_dir=path,allow_patterns=names,max_workers=3,token=False)
    identities={}
    for item in record['files']:
        file=path/item['rfilename'];checksum=digest(file)
        if file.stat().st_size!=item['size']:raise ValueError('Downloaded file size differs from published metadata')
        expected=item.get('lfs',{}).get('sha256')
        if expected and checksum!=expected:raise ValueError('Downloaded weight differs from published LFS SHA-256')
        identities[item['rfilename']]={'sha256':checksum,'bytes':file.stat().st_size,'upstream_lfs_verified':bool(expected)}
    target=args.record.resolve()
    if target.exists():
        previous=json.loads(target.read_text())
        if previous['repository']!=args.repository or previous['revision']!=record['revision']:raise ValueError('Refusing to replace an existing different checkpoint record')
        if previous['files']!=identities:raise ValueError('Checkpoint files differ from existing recorded identities')
    target.write_text(json.dumps({'repository':args.repository,'revision':record['revision'],'directory':str(path),
        'published_weight_bytes':record['weight_bytes'],'files':identities},indent=2)+'\n')
    print('Verified pinned local MLX checkpoint',args.repository,record['revision'],flush=True)
