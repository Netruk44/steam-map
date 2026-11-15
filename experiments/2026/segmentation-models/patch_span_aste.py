#!/usr/bin/env python3
"""Build a separate compatibility source copy; preserve the fetched upstream tree."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


if __name__ == '__main__':
    source = ROOT/'vendor/span-aste'; target = ROOT/'vendor/span-aste-compat'
    if target.exists(): raise FileExistsError(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    relative = 'span_model/data/dataset_readers/span_model.py'
    path = target/relative; before = path.read_text(); after = before
    for name in ('_instances_from_cache_file', '_instances_to_cache_file'):
        needle = f'    @overrides\n    def {name}'
        if after.count(needle)!=1: raise ValueError(f'Expected one {name} decorator')
        after = after.replace(needle, f'    def {name}')
    path.write_text(after)
    (ROOT/'span-aste-compat.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+relative,tofile='b/'+relative)))
    (ROOT/'span-aste-compat.json').write_text(json.dumps({'purpose':'Remove override checks for cache hooks removed from AllenNLP 2; inference computation unchanged',
        'file':relative,'before_sha256':hashlib.sha256(before.encode()).hexdigest(),'after_sha256':hashlib.sha256(after.encode()).hexdigest()},indent=2)+'\n')
