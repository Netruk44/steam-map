#!/usr/bin/env python3
"""Recreate ignored vendor sources from the checked-in source identity record."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent


def get(url):
    request=urllib.request.Request(url,headers={'User-Agent':'steam-review-segmentation/1.0'})
    with urllib.request.urlopen(request,timeout=90) as response:return response.read()


def extract(raw,target,prefix):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.startswith(prefix):continue
            relative=member.filename[len(prefix):]
            if not relative:continue
            if '..' in Path(relative).parts or Path(relative).is_absolute():raise ValueError('Archive path traversal')
            path=target/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.read(member))


if __name__=='__main__':
    record=json.loads((ROOT/'vendor-sources.json').read_text());vendor=ROOT/'vendor';vendor.mkdir(exist_ok=True)
    target=vendor/'edu'
    if not target.exists():
        package=record['edu'];raw=get(package['wheel_url'])
        if hashlib.sha256(raw).hexdigest()!=package['wheel_sha256']:raise ValueError('EDU wheel checksum mismatch')
        extract(raw,target,'')
    target=vendor/'span-aste'
    if not target.exists():
        source=record['span_aste'];raw=get('https://api.github.com/repos/chiayewken/Span-ASTE/zipball/'+source['commit'])
        if hashlib.sha256(raw).hexdigest()!=source['archive_sha256']:raise ValueError('Span-ASTE source archive mismatch')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:prefix=archive.namelist()[0]
        extract(raw,target,prefix)
    print('Vendor source directories available; see vendor-sources.json for identities')
