#!/usr/bin/env python3
"""Verify the frozen real-review experiment, input identities and static report."""
import contextlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import tempfile

from freeze_real_reviews import freeze
from report_bounded_reviews import ROOT,digest,validate_result


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.ids=set();self.scripts=[];self.in_script=False
    def handle_starttag(self,tag,attrs):
        self.in_script=tag=='script' or self.in_script
        for key,value in attrs:
            if key=='href':self.links.append(value)
            if key=='id':self.ids.add(value)
    def handle_endtag(self,tag):
        if tag=='script':self.in_script=False
    def handle_data(self,text):
        if self.in_script:self.scripts.append(text)


if __name__=='__main__':
    report=ROOT/'outputs/real-reviews-30/report';manifest=json.loads((report/'manifest.json').read_text())
    for filename,checksum in manifest['files'].items():assert digest(report/filename)==checksum
    assert digest(ROOT/'report_bounded_reviews.py')==manifest['implementation_sha256']
    panel_path=Path(manifest['panel']['file']);assert digest(panel_path)==manifest['panel']['sha256']
    panel=json.loads(panel_path.read_text());source_path=Path(panel['source_snapshot'])
    assert digest(source_path)==panel['source_snapshot_sha256'];source=json.loads(source_path.read_text())
    with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
        replay=Path(temp)/'panel.json';freeze(replay,panel['seed']);assert json.loads(replay.read_text())==panel
    model_counts={}
    for name,metadata in manifest['inputs'].items():
        path=Path(metadata['file']);assert digest(path)==metadata['sha256'];record=json.loads(path.read_text())
        validate_result(record,panel,digest(panel_path));assert record['runtime']['software']['torch']=='2.8.0'
        for filename,checksum in record['implementation_sha256'].items():assert digest(path.parent/'implementation'/filename)==checksum
        assert record['runtime']['tokenizers_manifest_sha256']==digest(ROOT/'tokenizers.json')
        assert record['runtime']['sentence_tokenizer_sha256']==digest(ROOT/'.nltk-data/tokenizers/punkt/english.pickle')
        for row,case in zip(record['cases'],panel['cases']):
            original=next(r for r in source['games'][str(case['appid'])]['reviews'] if r['review_id']==case['review_id'])
            assert original['text']==case['text']
            assert row['diagnostics']['window_count']>=0
        assert sum(row['diagnostics']['window_count'] for row in record['cases'])==record['total_windows']<=record['max_total_windows']
        model_counts[name]={'retained_reviews':len(record['cases']),'actual_inference_windows':record['total_windows']}
    parser=Links();parser.feed((report/'index.html').read_text())
    assert len(parser.ids)==30
    for link in parser.links:
        if link.startswith('#'):assert link[1:] in parser.ids
        else:assert (report/link).is_file()
    assert len(parser.scripts)==1
    for path in (ROOT/'README.md',ROOT.parent/'docs/2026/18_bounded-real-review-segmentation.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link:assert (path.parent/link).exists(),(path,link)
    result={'status':'verified','report_manifest_sha256':digest(report/'manifest.json'),'panel_sha256':digest(panel_path),
        'model_counts':model_counts,'unique_original_reviews':30,'original_games':12,
        'checks':['Complete status and identical frozen review membership/text across candidates','Deterministic pre-inference selection replay',
            'Exact nonoverlapping original segmentation text','Extraction offsets and complete retained uncovered text',
            'Every model token has exactly one technical prediction owner','No technical boundary substituted as learned evidence',
            'Input/result/implementation/tokenizer identities','Inference totals within declared budget','All 30 source anchors and local links'],
        'ui_scope':'Static content, links and fragment-navigation script verified separately; no browser visual QA'}
    (ROOT/'outputs/real-reviews-30/verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
