#!/usr/bin/env python3
"""Apply the reviewed layout after successful catalogue parity validation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from cleanup_layout import ROOT,ARCHIVES,destination,manifest
import sys
sys.path.insert(0,str(ROOT))
from shared.storage.paths import validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if (ROOT/'docs/2026/cleanup/layout-validation.json').exists():
        raise ValueError('Layout already applied; retain its original move/validation records')
    if json.loads(args.validation.read_text()).get('status')!='complete':raise ValueError('Completed catalogue parity report required')
    for stage in ['02_gametags','03_review-inputs','04_review-segmentation','05_review-paging','06_embeddingdataset','07_review-aggregation','08_map-export']:
        if not (ROOT/stage/'.venv/bin/python').exists():raise ValueError('Prepare final-path environment first: '+stage)
    tracked=manifest()
    rows=[]
    for name in ['merge_db.py','merge_db_tables.sh','extract_table.py']:
        old=ROOT/name
        if old.exists():rows.append({'old':name,'new':destination(name),'link':None,'bytes':old.stat().st_size})
    roots=list(ARCHIVES)+['12_plotly-map','13_review-pipeline']
    for root in roots:
        if not (ROOT/root).exists():continue
        for directory,dirs,files in os.walk(ROOT/root,followlinks=False):
            dirs[:]=[name for name in dirs if name!='.git']
            links=[name for name in dirs if (Path(directory)/name).is_symlink()]
            dirs[:]=[name for name in dirs if name not in links]
            for name in files+links:
                old=Path(directory)/name;relative=old.relative_to(ROOT).as_posix();new=ROOT/destination(relative)
                if old==new:continue
                validate_destination(new)
                row={'old':relative,'new':new.relative_to(ROOT).as_posix(),'link':None,'bytes':old.lstat().st_size}
                if old.is_symlink():
                    raw=os.readlink(old);target=Path(raw) if os.path.isabs(raw) else old.parent/raw
                    target=Path(os.path.normpath(target))
                    try:target=ROOT/destination(target.relative_to(ROOT).as_posix())
                    except ValueError:pass
                    row['link']=os.path.relpath(target,new.parent)
                rows.append(row)
    # Preflight every target, including ignored outputs, before moving anything.
    targets=[r['new'] for r in rows]
    if len(targets)!=len(set(targets)):raise ValueError('Duplicate move destination')
    for row in rows:
        target=ROOT/row['new']
        if target.exists() or target.is_symlink():raise ValueError('Move destination already exists: '+str(target))
    if args.dry_run:
        print(json.dumps({'files':len(rows),'bytes':sum(row['bytes'] for row in rows),'status':'preflight-passed'},indent=2))
        return
    checks={}
    for row in tracked:
        if row['deferred']:continue
        source=ROOT/row['old']
        if source.is_file() and not source.is_symlink():checks[row['new']]=hashlib.sha256(source.read_bytes()).hexdigest()
    private=ROOT/'.private';private.mkdir(exist_ok=True)
    (private/'cleanup-file-moves.json').write_text(json.dumps(rows,indent=2)+'\n')
    for row in rows:
        old,new=ROOT/row['old'],ROOT/row['new'];new.parent.mkdir(parents=True,exist_ok=True)
        if row['link'] is not None:
            new.symlink_to(row['link']);old.unlink()
        else:old.rename(new)
    for name,checksum in checks.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Moved file bytes changed: '+name)
    # Remove only empty old directories. 01_gamedataset and datasets are absent
    # from this traversal, and no live environment is moved.
    for root in roots:
        for directory,dirs,files in os.walk(ROOT/root,topdown=False,followlinks=False):
            try:Path(directory).rmdir()
            except OSError:pass
    result={'status':'complete','files_moved':len(rows),'bytes_moved':sum(r['bytes'] for r in rows),
        'tracked_files_byte_verified':len(checks),'deferred':['01_gamedataset runtime, helpers, environment and notebook'],
        'manifest':'move-manifest.json','full_local_manifest':'.private/cleanup-file-moves.json'}
    (ROOT/'docs/2026/cleanup/layout-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
