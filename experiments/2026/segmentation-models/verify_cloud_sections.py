#!/usr/bin/env python3
"""Verify cloud copy-failure accounting, raw sessions and exact accepted review reconstruction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from report_cloud_sections import ROOT,audit,digest,render,summary
from verify_llm_reviews import Content


def verify(report,node=None):
    report=report.resolve(strict=True);manifest=json.loads((report/'manifest.json').read_text())
    assert manifest['status']=='complete'
    for name,checksum in manifest['files'].items():assert digest(report/name)==checksum
    for name,checksum in manifest['implementation_sha256'].items():assert digest(ROOT/name)==checksum
    source=Path(manifest['input']['file']);assert digest(source)==manifest['input']['sha256']
    for name,checksum in manifest['request_files'].items():assert digest(source.parent/name)==checksum
    local=Path(manifest['local_report']['file']);assert digest(local)==manifest['local_report']['sha256']
    record,panel,files=audit(source);assert files==manifest['request_files']
    local_data=json.loads((local.parent/'metrics.json').read_text());assert local_data['panel']==panel
    snapshot=Path(panel['source_snapshot']);assert digest(snapshot)==panel['source_snapshot_sha256'];original=json.loads(snapshot.read_text())
    for case in panel['cases']:
        review=next(r for r in original['games'][str(case['appid'])]['reviews'] if r['review_id']==case['review_id'])
        assert review['text']==case['text']
    data={'summary':summary(record),'experiment':record,'panel':panel}
    assert (report/'metrics.json').read_text()==json.dumps(data,indent=2,ensure_ascii=False)+'\n'
    assert (report/'index.html').read_bytes().decode('utf-8')==render(data,os.path.relpath(local,report))
    assert len(record['results'])==180 and len(panel['cases'])==30
    parser=Content();parser.feed((report/'index.html').read_text())
    assert parser.ids==['case-'+c['id'] for c in panel['cases']] and len(set(parser.ids))==30
    for link in parser.links:
        if link.startswith('#'):assert link[1:] in parser.ids
        else:
            target,_,fragment=link.partition('#');assert (report/target).is_file()
            if fragment:assert fragment in parser.ids
    assert len(parser.scripts)==1
    if node:
        program='''const vm=require('node:vm'),fs=require('node:fs');
const text=fs.readFileSync(process.argv[1],'utf8'),script=text.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
const ids=[...text.matchAll(/id="(case-[^"]+)"/g)].map(m=>m[1]);
for(const id of ids){const element={tagName:'DETAILS',open:false},callbacks={};
 const context={location:{hash:'#'+id},document:{getElementById:key=>key===id?element:null},addEventListener:(key,fn)=>callbacks[key]=fn};
 vm.runInNewContext(script,context);if(!element.open)throw Error('Initial fragment failed');
 element.open=false;callbacks.hashchange();if(!element.open)throw Error('Hashchange failed');}
console.log('Verified '+ids.length+' initial and changed cloud fragments');'''
        subprocess.run([str(node),'-e',program,str(report/'index.html')],check=True)
    for path in (ROOT/'README.md',ROOT.parent/'docs/2026/22_cloud-review-segmentation.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link:assert (path.parent/link.split('#')[0]).exists(),(path,link)
    result={'status':'verified','manifest_sha256':digest(report/'manifest.json'),'requests':180,'unique_reviews':30,
        'summary':data['summary'],'checks':['All raw request/session/event artifacts and implementation hashes',
            'Actual CLI prompts exactly match intended prompts','Selected provider/model and absence of tools',
            'All accepted source bytes and rejected-copy flags replayed','Failure denominators retain all submitted reviews',
            'Frozen evaluation sources and examples','Identical report rendering and source links'],
        'fragment_navigation_exercised':bool(node),'ui_scope':'Static content and optional mocked-DOM navigation; no browser visual QA'}
    (report/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);parser.add_argument('--node',type=Path)
    args=parser.parse_args();verify(args.report,args.node)
