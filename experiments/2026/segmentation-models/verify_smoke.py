#!/usr/bin/env python3
"""Audit saved smoke outputs, source coverage, model assets and reproducible environment files."""
from functools import lru_cache
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import re

from compare_samples import CURRENT, ROOT, validate


@lru_cache(None)
def digest(path):
    hasher=hashlib.sha256()
    with path.open('rb') as stream:
        while chunk:=stream.read(4*1024*1024):hasher.update(chunk)
    return hasher.hexdigest()


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attributes):
        for key,value in attributes:
            if key in ('src','href'):self.links.append(value)


if __name__=='__main__':
    samples=json.loads((ROOT/'samples.json').read_text())['cases']
    report=ROOT/'outputs/smoke-report';manifest=json.loads((report/'manifest.json').read_text())
    for filename,checksum in manifest['files'].items():assert digest(report/filename)==checksum
    for filename,checksum in manifest['inputs'].items():assert digest(ROOT/filename)==checksum
    assert manifest['implementation_sha256']==digest(ROOT/'compare_samples.py')
    for model,folder in CURRENT.items():
        record=json.loads((ROOT/'outputs'/folder/'samples.json').read_text());validate(record,samples)
        if model=='span-aste':
            assert record['state_dictionary']['strict'] and record['state_dictionary']['all_tensors_exact']
            assert record['archive_sha256']==digest(ROOT/'checkpoints/span-aste-model.tar.gz')
            assert record['implementation_sha256']==digest(ROOT/'run_span_samples.py')
        else:
            assert record['checkpoint']['sha256']==digest(ROOT/record['checkpoint']['file'])
            for name,checksum in record['implementation_sha256'].items():assert digest(ROOT/name)==checksum
    for name,record in json.loads((ROOT/'checkpoints.json').read_text()).items():
        path=ROOT/record['file'];assert path.stat().st_size==record['bytes'];assert digest(path)==record['sha256']
    for name,record in json.loads((ROOT/'tokenizers.json').read_text()).items():
        for filename,checksum in record['files'].items():assert digest(ROOT/'checkpoints'/name/filename)==checksum
    for filename,checksum in json.loads((ROOT/'vendor-sources.json').read_text())['edu']['source_sha256'].items():
        assert digest(ROOT/'vendor/edu'/filename)==checksum
    patch=json.loads((ROOT/'span-aste-compat.json').read_text())
    assert digest(ROOT/'vendor/span-aste'/patch['file'])==patch['before_sha256']
    assert digest(ROOT/'vendor/span-aste-compat'/patch['file'])==patch['after_sha256']
    for source in (ROOT/'vendor/span-aste').rglob('*.py'):
        relative=source.relative_to(ROOT/'vendor/span-aste')
        if str(relative)!=patch['file']:assert digest(source)==digest(ROOT/'vendor/span-aste-compat'/relative)
    reference=ROOT.parent/'05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/review-only/extraction/generation-sources.json'
    frozen=json.loads(reference.read_text())
    for case in samples:
        if 'review_id' in case:
            original=next(review for review in frozen['games'][str(case['appid'])]['reviews'] if review['review_id']==case['review_id'])
            assert original['text']==case['text']
    links=Links();links.feed((report/'index.html').read_text())
    for link in links.links:assert (report/link).is_file()
    for path in (ROOT/'README.md',ROOT.parent/'docs/2026/17_segmentation-runtime-smoke.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link:assert (path.parent/link).exists(),(path,link)
    data=json.loads((report/'metrics.json').read_text())
    for name,record in data['cross_runtime'].items():
        key='triplet_spans_and_labels_identical' if name=='span-aste' else 'token_boundaries_identical'
        assert all(row[key] for row in record['cases'])
    for name in ('segbot','bart-edu'):
        record=json.loads((ROOT/'outputs'/f'{name}-port-parity-torch2.8.0.json').read_text())
        assert record['status']=='passed' and all(row['boundaries_identical'] for row in record['cases'])
    tracked=[path for path in ROOT.iterdir() if path.is_file() and path.suffix in ('.py','.json','.lock','.in','.txt','.patch','.md')]
    assets=[ROOT/'checkpoints'/filename for filename in ('segbot-state.pt','segbot-config.json','segbot-vocabulary.json','bart-edu-state.pt','bart-edu-config.json','span-aste-model.tar.gz')]
    assets.append(ROOT/'.nltk-data/tokenizers/punkt/english.pickle')
    record={'status':'verified','models':len(CURRENT),'cases_per_model':len(samples),'full_original_reviews':sum('review_id' in case for case in samples),
        'frozen_source_snapshot_sha256':digest(reference),
        'project_files':{str(path.relative_to(ROOT)):digest(path) for path in sorted(tracked+assets)},
        'checks':['Complete sample output and identical frozen source text','Exact segmentation coverage and extraction offsets',
            'Model asset/tokenizer/source identities','Strict checkpoint loading reported by successful inference',
            'Only declared Span-ASTE source patch changes','Cross-runtime boundaries/spans/polarity',
            'Published pointer implementation parity records','Local report and documentation links'],
        'ui_scope':'Static HTML links/content verified; no browser visual QA claimed'}
    (ROOT/'outputs/verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Verified four models × seven cases, asset/source/report identities, exact review texts, source coverage, runtime parity and local links.')
