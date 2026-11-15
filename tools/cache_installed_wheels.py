#!/usr/bin/env python3
"""Seal RECORD-verified installed distributions into a reusable offline wheelhouse.

Run with the source environment's Python. This copies package artifacts, not the
venv: new environments still install from their own locks and generate scripts
for their final interpreter paths. It is useful when an old wheel cache expired.
"""
import argparse
import base64
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path,PurePosixPath
import re
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.paths import validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output=validate_destination(args.output);args.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for dist in importlib.metadata.distributions():
        wheel=dist.read_text('WHEEL');record=dist.read_text('RECORD')
        if not wheel or not record:raise ValueError('Distribution needs wheel/RECORD metadata: '+dist.metadata['Name'])
        tag=next(line.split(': ',1)[1] for line in wheel.splitlines() if line.startswith('Tag: '))
        name=re.sub(r'[-_.]+','_',dist.metadata['Name'])
        target=args.output/(name+'-'+dist.version+'-'+tag+'.whl')
        if target.exists():continue
        entries=[];h=hashlib.sha256();temporary=target.with_suffix('.whl.partial')
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED) as output:
            record_name=None
            for filename,expected,_ in csv.reader(io.StringIO(record)):
                parts=PurePosixPath(filename).parts
                if PurePosixPath(filename).is_absolute():raise ValueError('Absolute installed RECORD path')
                if '..' in parts or '__pycache__' in parts:continue
                if filename.endswith('.dist-info/RECORD'):record_name=filename;continue
                if filename.endswith(('/INSTALLER','/REQUESTED','/direct_url.json')):continue
                source=Path(dist.locate_file(filename))
                if not source.is_file():raise ValueError('Missing installed distribution file: '+filename)
                data=source.read_bytes()
                if expected:
                    algorithm,encoded=expected.split('=',1)
                    actual=base64.urlsafe_b64encode(hashlib.new(algorithm,data).digest()).decode().rstrip('=')
                    if actual!=encoded:raise ValueError('Installed file differs from its RECORD: '+filename)
                entry=zipfile.ZipInfo(filename)
                entry.external_attr=source.stat().st_mode<<16
                output.writestr(entry,data)
                checksum=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
                entries.append((filename,'sha256='+checksum,str(len(data))))
            if not record_name:raise ValueError('Missing RECORD location')
            text=io.StringIO();writer=csv.writer(text,lineterminator='\n');writer.writerows(entries);writer.writerow((record_name,'',''))
            output.writestr(record_name,text.getvalue())
        temporary.replace(target)
        with target.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
        results.append({'package':dist.metadata['Name'],'version':dist.version,'wheel':target.name,'sha256':h.hexdigest(),'record_verified':True})
        print(target.name,flush=True)
    manifest=args.output/'verified-installed-wheels.json'
    previous=json.loads(manifest.read_text()) if manifest.exists() else []
    manifest.write_text(json.dumps(previous+results,indent=2)+'\n')


if __name__=='__main__':main()
