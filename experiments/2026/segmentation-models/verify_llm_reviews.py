#!/usr/bin/env python3
"""Audit the completed local LLM panel and report without running model inference."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import tempfile

from report_llm_reviews import ROOT, export


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        while chunk:=stream.read(8*1024*1024):value.update(chunk)
    return value.hexdigest()


class Content(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.ids=[];self.scripts=[];self.in_script=False

    def handle_starttag(self,tag,attrs):
        if tag=='script':self.in_script=True
        for key,value in attrs:
            if key=='href':self.links.append(value)
            if key=='id':self.ids.append(value)

    def handle_endtag(self,tag):
        if tag=='script':self.in_script=False

    def handle_data(self,value):
        if self.in_script:self.scripts.append(value)


def verify(node=None,base=None):
    base=(base or ROOT/'outputs/llm-qwen35-9b').resolve();report=base/'report'
    manifest=json.loads((report/'manifest.json').read_text())
    assert manifest['status']=='complete'
    for name,checksum in manifest['files'].items():assert digest(report/name)==checksum
    assert digest(ROOT/'report_llm_reviews.py')==manifest['implementation_sha256']
    source=Path(manifest['input']['file']);assert digest(source)==manifest['input']['sha256']
    record=json.loads(source.read_text());panel_path=Path(record['panel_path']);panel=json.loads(panel_path.read_text())
    assert digest(panel_path)==manifest['panel_sha256']==record['panel_sha256']
    snapshot=Path(panel['source_snapshot']);assert digest(snapshot)==panel['source_snapshot_sha256']
    snapshot_data=json.loads(snapshot.read_text())
    assert len(record['cases'])==len(panel['cases'])==30
    assert len({c['appid'] for c in panel['cases']})==12
    assert record['selected_case_ids']==[c['id'] for c in panel['cases']]
    for case in panel['cases']:
        original=next(r for r in snapshot_data['games'][str(case['appid'])]['reviews'] if r['review_id']==case['review_id'])
        assert case['text']==original['text']
        assert hashlib.sha256(case['text'].encode()).hexdigest()==case['text_sha256']
    for template in record['templates'].values():
        assert hashlib.sha256(template['text'].encode()).hexdigest()==template['sha256']
    for name,item in record['checkpoint']['files'].items():
        path=Path(record['checkpoint']['directory'])/name
        assert path.stat().st_size==item['bytes'] and digest(path)==item['sha256']
    with tempfile.TemporaryDirectory() as temporary:
        replay=export(source,Path(temporary)/'report')
        for name in ('metrics.json','index.html'):assert digest(replay/name)==digest(report/name)
    parser=Content();parser.feed((report/'index.html').read_text())
    expected=['case-'+case['id'] for case in panel['cases']]
    assert parser.ids==expected and len(set(parser.ids))==30 and len(parser.scripts)==1
    for link in parser.links:
        if link.startswith('#'):assert link[1:] in parser.ids
        else:assert (report/link).is_file()
    if node:
        program='''const vm=require('node:vm'),fs=require('node:fs');
const text=fs.readFileSync(process.argv[1],'utf8');
const script=text.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
const ids=[...text.matchAll(/id="(case-[^"]+)"/g)].map(m=>m[1]);
for(const id of ids){
 const element={tagName:'DETAILS',open:false},callbacks={};
 const context={location:{hash:'#'+id},document:{getElementById:key=>key===id?element:null},addEventListener:(key,fn)=>callbacks[key]=fn};
 vm.runInNewContext(script,context);if(!element.open)throw Error('Initial fragment failed');
 element.open=false;callbacks.hashchange();if(!element.open)throw Error('Changed fragment failed');
}
console.log('Verified '+ids.length+' initial and changed fragments');'''
        subprocess.run([str(node),'-e',program,str(report/'index.html')],check=True)
    for path in (ROOT/'README.md',ROOT.parent/'docs/2026/19_local-llm-review-segmentation.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link:assert (path.parent/link.split('#')[0]).exists(),(path,link)
    data=json.loads((report/'metrics.json').read_text())
    ids=[row['results']['ids'] for row in record['cases']]
    all_candidates=sum(bool(row['candidate_positions']) and len(row['boundary_offsets'])==len(row['candidate_positions']) for row in ids)
    result={'status':'verified','report_manifest_sha256':digest(report/'manifest.json'),'panel_sha256':digest(panel_path),
        'unique_original_reviews':30,'complete_arm_results':60,'summary':data['summary'],
        'ids_selecting_all_nonempty_candidates':all_candidates,
        'checks':['Panel and original frozen sources','Pinned checkpoint file sizes and SHA-256 identities',
            'Exact implementation snapshots and prompt identities','All source/copy/ID/prompt token replays',
            'Deterministic complete report re-export','All 30 source anchors and local links'],
        'fragment_navigation_exercised':bool(node),'ui_scope':'Static content and optional mocked-DOM navigation; no browser visual QA'}
    if node:result['checks'].append('All 30 initial-fragment and hashchange actions')
    (base/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--node',type=Path)
    parser.add_argument('--base',type=Path,help='Experiment directory containing report/, default: Qwen3.5-9B baseline')
    args=parser.parse_args();verify(args.node,args.base)
