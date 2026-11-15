#!/usr/bin/env python3
"""Reconstruct historical tracked paths in an explicit disposable workspace."""
import argparse
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.paths import REPOSITORY,validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();output=validate_destination(a.output)
    if output.exists():raise ValueError('Use a new workspace directory')
    rows=json.loads((REPOSITORY/'docs/2026/cleanup/move-manifest.json').read_text())
    sources=[]
    for row in rows:
        if row['deferred']:continue
        source=REPOSITORY/row['new']
        if not source.is_file():raise FileNotFoundError(source)
        target=output/row['old'];validate_destination(target)
        sources.append((source,target))
    output.mkdir()
    for source,target in sources:
        target.parent.mkdir(parents=True,exist_ok=True)
        if source.stat().st_size>25*1024**2:target.symlink_to(source)
        else:shutil.copy2(source,target)
    (output/'shared').symlink_to(REPOSITORY/'shared',target_is_directory=True)
    outputs={}
    local=REPOSITORY/'.private/cleanup-file-moves.json'
    if local.exists():
        for row in json.loads(local.read_text()):
            old,new=Path(row['old']),Path(row['new'])
            if len(old.parts)>3 and old.parts[:2]==('13_review-pipeline','outputs'):
                tail=len(old.parts)-3
                outputs[Path(*old.parts[:3])]=REPOSITORY/Path(*new.parts[:-tail])
            elif len(old.parts)>2 and old.parts[:2]==('12_plotly-map','outputs'):
                outputs[Path('12_plotly-map/outputs')]=REPOSITORY/'experiments/2026/bounded-map-comparison/outputs'
    for old,source in outputs.items():
        target=output/old
        if source.exists() and not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source,target_is_directory=True)
    (output/'run.sh').write_text('''#!/bin/sh
set -eu
WORKSPACE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$WORKSPACE"
export PYTHONPATH="$WORKSPACE:$WORKSPACE/13_review-pipeline${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
''')
    (output/'README.md').write_text('Historical compatibility workspace. Use `sh run.sh /path/to/python old/path/script.py ...`.\nNo datasets, credentials, virtual environments or checkpoint caches were linked.\nUse explicit disposable data and new output directories for reruns.\n')
    (output/'workspace-manifest.json').write_text(json.dumps({'repository':str(REPOSITORY),'tracked_files':len(sources),'output_links':len(outputs)},indent=2)+'\n')
    print(output)


if __name__=='__main__':main()
