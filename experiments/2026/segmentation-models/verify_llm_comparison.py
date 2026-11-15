#!/usr/bin/env python3
"""Replay a matched LLM comparison and check its static report and navigation."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile

from compare_llm_runs import ROOT,compare,digest
from verify_llm_reviews import Content


def verify(report,node=None):
    report=report.resolve(strict=True);manifest=json.loads((report/'manifest.json').read_text())
    assert manifest['status']=='complete'
    for name,checksum in manifest['files'].items():assert digest(report/name)==checksum
    for name,checksum in manifest['implementation_sha256'].items():assert digest(ROOT/name)==checksum
    paths={}
    for name,metadata in manifest['inputs'].items():
        paths[name]=Path(metadata['file']);assert digest(paths[name])==metadata['sha256']
    with tempfile.TemporaryDirectory() as temporary,contextlib.redirect_stdout(io.StringIO()):
        replay=Path(temporary)/'report';compare(paths['baseline'],paths['candidate'],replay)
        for name in ('metrics.json','index.html'):assert digest(replay/name)==digest(report/name)
    data=json.loads((report/'metrics.json').read_text())
    assert len(data['panel']['cases'])==30
    assert data['baseline']['selected_case_ids']==data['candidate']['selected_case_ids']==[c['id'] for c in data['panel']['cases']]
    parser=Content();parser.feed((report/'index.html').read_text())
    assert parser.ids==['case-'+c['id'] for c in data['panel']['cases']]
    assert len(set(parser.ids))==30 and len(parser.scripts)==1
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
console.log('Verified '+ids.length+' initial and changed comparison fragments');'''
        subprocess.run([str(node),'-e',program,str(report/'index.html')],check=True)
    for path in (ROOT/'README.md',ROOT.parent/'docs/2026/20_qwen38-review-segmentation-comparison.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link:assert (path.parent/link.split('#')[0]).exists(),(path,link)
    result={'status':'verified','comparison_manifest_sha256':digest(report/'manifest.json'),
        'complete_original_reviews':30,'source_preserving_arm_results':120,
        'checks':['Both runs re-audited and comparison re-exported identically',
            'Matched sources, prompts, source tokens, candidate positions, settings and software',
            'All report/input/implementation checksums','All 30 source anchors and local links'],
        'fragment_navigation_exercised':bool(node),'ui_scope':'Static content and optional mocked-DOM navigation; no browser visual QA'}
    if node:result['checks'].append('All 30 initial-fragment and hashchange actions')
    (report/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);parser.add_argument('--node',type=Path)
    args=parser.parse_args();verify(args.report,args.node)
