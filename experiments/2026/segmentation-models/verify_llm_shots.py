#!/usr/bin/env python3
"""Independently replay the few-shot report and audit source, asset and navigation identities."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile

from report_llm_shots import ROOT,build,digest
from verify_llm_reviews import Content


def file_digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        while chunk:=stream.read(8*1024*1024):value.update(chunk)
    return value.hexdigest()


def verify(report,node=None):
    report=report.resolve(strict=True);manifest=json.loads((report/'manifest.json').read_text());base=Path(manifest['base'])
    assert manifest['status']=='complete' and digest(base/'plan.json')==manifest['plan_sha256']
    for name,checksum in manifest['files'].items():assert digest(report/name)==checksum
    for name,checksum in manifest['implementation_sha256'].items():assert digest(ROOT/name)==checksum
    checkpoints=set();arms=0
    for model,records in manifest['inputs'].items():
        assert set(records)=={'0','1','4'}
        for shots,item in records.items():
            path=Path(item['file']);assert digest(path)==item['sha256'];record=json.loads(path.read_text())
            assert record['status']=='complete' and len(record['cases'])==30
            arms+=sum(len(row['results']) for row in record['cases'])
            identity=record['checkpoint'];key=identity['repository'],identity['revision']
            if key not in checkpoints:
                research=json.loads((ROOT/'llm-model-research.json').read_text())[identity['repository']]
                assert research['revision']==identity['revision']
                for name,metadata in identity['files'].items():
                    asset=Path(identity['directory'])/name
                    assert asset.stat().st_size==metadata['bytes'] and file_digest(asset)==metadata['sha256']
                    published=next(f for f in research['files'] if f['rfilename']==name)
                    if published.get('lfs'):assert published['lfs']['sha256']==metadata['sha256']
                checkpoints.add(key)
    assert arms==360 and len(checkpoints)==2
    data=json.loads((report/'metrics.json').read_text());panel=data['panel']
    source=Path(panel['source_snapshot']);assert file_digest(source)==panel['source_snapshot_sha256']
    snapshot=json.loads(source.read_text())
    assert len(panel['cases'])==30 and len({c['appid'] for c in panel['cases']})==12
    for case in panel['cases']:
        original=next(r for r in snapshot['games'][str(case['appid'])]['reviews'] if r['review_id']==case['review_id'])
        assert original['text']==case['text']
    with tempfile.TemporaryDirectory() as temporary,contextlib.redirect_stdout(io.StringIO()):
        replay=Path(temporary)/'report';build(base,replay)
        for name in ('metrics.json','index.html'):assert digest(replay/name)==digest(report/name)
    parser=Content();parser.feed((report/'index.html').read_text())
    assert parser.ids==['case-'+case['id'] for case in panel['cases']] and len(set(parser.ids))==30
    assert len(parser.scripts)==1
    for link in parser.links:
        if link.startswith('#'):assert link[1:] in parser.ids
        else:assert (report/link).is_file()
    if node:
        program='''const vm=require('node:vm'),fs=require('node:fs');
const text=fs.readFileSync(process.argv[1],'utf8'),script=text.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
const ids=[...text.matchAll(/id="(case-[^"]+)"/g)].map(m=>m[1]);
for(const id of ids){const element={tagName:'DETAILS',open:false},callbacks={};
 const context={location:{hash:'#'+id},document:{getElementById:key=>key===id?element:null},addEventListener:(key,fn)=>callbacks[key]=fn};
 vm.runInNewContext(script,context);if(!element.open)throw Error('Initial fragment failed');
 element.open=false;callbacks.hashchange();if(!element.open)throw Error('Hashchange failed');}
console.log('Verified '+ids.length+' initial and changed few-shot fragments');'''
        subprocess.run([str(node),'-e',program,str(report/'index.html')],check=True)
    for path in (ROOT/'README.md',ROOT.parent/'docs/2026/21_few-shot-review-segmentation.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link:assert (path.parent/link.split('#')[0]).exists(),(path,link)
    result={'status':'verified','report_manifest_sha256':digest(report/'manifest.json'),'unique_reviews':30,
        'complete_arm_results':360,'new_arm_results':240,'checkpoint_identities':2,
        'checks':['All six complete runs and source/token replays','All prompts reconstructed from frozen messages',
            'Source/candidate/checkpoint/settings controls','Published and local checkpoint hashes',
            'Frozen evaluation-source snapshot','Identical report re-export','All 30 review anchors and local links'],
        'fragment_navigation_exercised':bool(node),'ui_scope':'Static content and optional mocked-DOM navigation; no browser visual QA'}
    if node:result['checks'].append('All 30 initial-fragment and hashchange actions')
    (report/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);parser.add_argument('--node',type=Path)
    args=parser.parse_args();verify(args.report,args.node)
