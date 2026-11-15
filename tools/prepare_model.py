#!/usr/bin/env python3
"""Explicitly download pinned dependencies; processing commands stay offline."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.database import connect
from shared.storage.paths import validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,required=True)
    p.add_argument('--model',choices=['moe','27b','embedding'],required=True)
    p.add_argument('--cache-dir',type=Path)
    p.add_argument('--checkpoint-dir',type=Path,help='Explicit local directory for MLX checkpoints')
    p.add_argument('--tokenizer-only',action='store_true',help='Download only embedding tokenizer/config, without weights')
    a=p.parse_args()
    from huggingface_hub import snapshot_download
    filename='config/embedding.json' if a.model=='embedding' else 'config/'+a.model+'-checkpoint.json'
    with closing(connect(a.db,readonly=True)) as db:
        row=db.execute('SELECT content,sha FROM rp_resources WHERE name=?',(filename,)).fetchone()
        if row is None or row['content'] is None:p.error('The DB must record the selected configuration bytes')
        if hashlib.sha256(row['content']).hexdigest()!=row['sha']:raise ValueError('Configuration checksum mismatch')
        record=json.loads(row['content'])
    if a.cache_dir:validate_destination(a.cache_dir)
    if a.model=='embedding':
        model=record['model']
        patterns=['config.json','tokenizer*','special_tokens_map.json','added_tokens.json','vocab*','merges.txt'] if a.tokenizer_only else None
        target=snapshot_download(repo_id=model['model_name'],revision=model['resolved_revision'],cache_dir=a.cache_dir,allow_patterns=patterns)
    else:
        if a.tokenizer_only:p.error('--tokenizer-only applies to the embedding tokenizer used by preparation/packing')
        if not a.checkpoint_dir:p.error('--checkpoint-dir is required for the selected MLX model')
        target=validate_destination(a.checkpoint_dir)
        snapshot_download(repo_id=record['repository'],revision=record['revision'],local_dir=target,
            cache_dir=a.cache_dir,allow_patterns=list(record['files']))
        for name,identity in record['files'].items():
            h=hashlib.sha256()
            with (target/name).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
            if h.hexdigest()!=identity['sha256']:raise ValueError('Checkpoint checksum mismatch: '+name)
    print(target)


if __name__=='__main__':main()
