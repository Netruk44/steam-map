#!/usr/bin/env python3
"""Replay frozen selection, source conservation, vector recipes, and offline viewer interactions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import numpy as np
from analyze_profile_stability import ROOT, load_bank, save, digest, METHODS
from profile_math import source_mass, centroid, alignment
from split_embedding_math import unit, cosine, review_mean
from render_profile_report import render

SEGMENT_AUDIT=r'''
import os,sys,json
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
from pathlib import Path
from report_thinking_comparison import Audit
from report_id_validation import load_run
from profile_sampling import select,sampling_paths
b=Path(sys.argv[1]);p=json.loads((b/'plan.json').read_bytes());a=Audit(b)
for name,checksum in p['selection_implementation'].items():
 from report_llm_reviews import digest
 assert digest(Path(name))==checksum
source=a.read(Path(p['source_path']));previous=[a.read(Path(path)) for path in p['previous_panels']]
selection=json.loads(json.dumps(select(source,previous,p['seed'])))
assert selection==p['selection']
assert sampling_paths(selection['games'],p['seed'],p['repeats'])==a.read(b/'sampling-paths.json')
for condition,panel_name,thinking in [('cheap','all-cheap.json',False),('thinking','thinking-subset.json',True)]:
 panel=a.read(b/panel_name); record,rows=load_run(a,b/condition/'results.json',panel,thinking)
 assert [r['id'] for r in record['cases']]==[c['id'] for c in panel['cases']]
 for item in record['cases']:
  path=b/condition/'cases'/item['id']/'ids/result.json'
  assert a.read(path)==item['results']['ids']
print(json.dumps({'sampler_replay':True,'native_prompt_and_token_replay':True,'segmentation_cases':644+18,'pinned_inputs':a.inputs}))
'''
TOKEN_AUDIT=r'''
import os,sys,json,importlib.util
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
b=Path(sys.argv[1]);p=json.loads((b/'plan.json').read_bytes());spec=importlib.util.spec_from_file_location('frozen',b/'implementation/qwen3_model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
i=p['model'];model=m.Qwen3Model(model_name=i['model_name'],revision=i['resolved_revision'],max_length=i['max_length'],local_files_only=True,load_weights=False)
assert model.get_provenance()==i
for d in p['documents']:
 assert len(model.tokenize_content(d['content_text']))==d['content_tokens']
 assert model.count_document_tokens(d['text'])==d['input_tokens']<=8192
print(json.dumps({'retokenized_inputs':len(p['documents']),'weights_loaded':False}))
'''
VIEWER_AUDIT=r'''
const fs=require('node:fs'),vm=require('node:vm'),html=fs.readFileSync(process.argv[1],'utf8');
const payload=html.match(/<script type="application\/json" id="data">([\s\S]*?)<\/script>/)[1],data=JSON.parse(payload),script=html.match(/<script>\n([\s\S]*?)\n<\/script>/)[1];
if(payload.includes('<')||payload.includes('&'))throw Error('unsafe inline data');
class Element{constructor(){this.children=[];this.listeners={};this.value='';this.textContent='';}add(o){this.children.push(o);if(!this.value)this.value=o.value;}append(...v){this.children.push(...v);}replaceChildren(...v){this.children=v;this.textContent='';}addEventListener(n,f){this.listeners[n]=f;}scrollIntoView(){}}
const elements={},events={},document={getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element(),createTextNode:t=>({textContent:t})};elements.data=new Element();elements.data.textContent=JSON.stringify(data);
const context={document,location:{hash:''},history:{replaceState(a,b,url){context.location.hash=url;}},Option:function(t,v){this.value=String(v);this.text=t;},addEventListener:(n,f)=>events[n]=f};vm.createContext(context);vm.runInContext(script,context);
function check(v,m){if(!v)throw Error(m);}
let ranks=0,pairs=0,probes=0;
for(const g of data.profiles.games)for(const size of [10,25,50])for(const family of ['mean','alignment']){elements.game.value=String(g.appid);elements.size.value=String(size);elements.family.value=family;elements.game.listeners.change();check(elements.ranks.children.length===2,'rank columns');for(const c of elements.ranks.children){check(c.children[1].children.length===12,'rank rows');for(const row of c.children[1].children.slice(1)){const button=row.children[1].children[0];button.listeners.click();check(elements['pair-evidence'].children.length>1,'neighbor evidence button');}}ranks++;}
for(let i=0;i<data.profiles.evidence.length;i++)for(const method of Object.keys(data.profiles.methods)){elements.pair.value=String(i);elements['evidence-method'].value=method;elements.pair.listeners.change();check(elements['pair-evidence'].children.length>1,'pair evidence');const e=data.profiles.evidence[i];context.location.hash='#pair-'+e.a+'-'+e.b+'-'+method;events.hashchange();check(Number(elements.pair.value)===i,'pair hash');pairs++;}
for(let i=0;i<data.passages.probes.length;i++)for(const scope of ['primary','bounded']){elements.probe.value=String(i);elements['probe-scope'].value=scope;elements.probe.listeners.change();check(elements['probe-matches'].children.length===(scope==='primary'?2:3),'probe banks');context.location.hash='#probe-'+data.passages.probes[i].id;events.hashchange();check(Number(elements.probe.value)===i,'probe hash');probes++;}
for(let i=0;i<data.passages.passage_queries.length;i++)for(const target of ['primary_whole','primary_cheap']){elements['thinking-case'].value=String(i);elements['passage-target'].value=target;elements['thinking-case'].listeners.change();check(elements['thinking-matches'].children.length===2,'thinking columns');}
for(const c of data.panel.cases){context.location.hash='#source-'+c.id;events.hashchange();check(elements.source.value===c.id&&elements['source-original'].textContent===c.text,'source hash');for(const mode of ['cheap','thinking']){const rows=data.mappings[mode][c.id];if(!rows)continue;const index=mode==='cheap'?0:1,col=elements['source-sections'].children[index];check(col,'source mode');const chunks=col.children.filter(e=>e.className==='text').map(e=>e.textContent);check(chunks.join('')===c.text,'rendered source conservation');}elements.source.listeners.change();check(context.location.hash==='#source-'+c.id,'selector hash');}
console.log(JSON.stringify({rank_states:ranks,pair_states:pairs,probe_states:probes,thinking_states:data.passages.passage_queries.length*2,source_displays:data.panel.cases.length,scope:'offline mocked DOM; no browser visual QA'}));
'''


def verify(base,node,embedding_python,llm_python):
    report=base/'report';manifest=json.loads((report/'manifest.json').read_bytes())
    for name,h in manifest['implementation'].items(): assert digest(ROOT/name)==h,name
    for name,h in manifest['inputs'].items(): assert digest(Path(name))==h,name
    for name,h in manifest['files'].items(): assert digest(report/name)==h,name
    plan=json.loads((base/'plan.json').read_bytes());ep,lookup=load_bank(base)
    for name,h in plan['files'].items(): assert digest(base/name)==h
    for name,h in plan['frozen_files'].items(): assert digest(base/'frozen-inputs'/name)==h
    for path,h in ep['upstream_pins'].items(): assert digest(Path(path))==h
    for name,h in ep['implementation_sha256'].items(): assert digest(base/'embeddings/implementation'/name)==h
    cheap=json.loads((base/'cheap/results.json').read_bytes());thinking=json.loads((base/'thinking/results.json').read_bytes())
    assert cheap['checkpoint']==thinking['checkpoint']==json.loads((base/'frozen-inputs/llm-checkpoint-qwen38-27b.json').read_bytes())
    assert cheap['templates']==thinking['templates'] and cheap['shots']==thinking['shots']==1
    for mode,record in [('cheap',cheap),('thinking',thinking)]:
        cfg=record['configuration'];assert cfg['enable_thinking']==(mode=='thinking')
        assert cfg['candidate_policy']=='punctuation-lines' and cfg['seed']==0 and cfg['max_context']==131072
        assert cfg['max_reasoning_tokens']==65536 and cfg['timeout_seconds']==3600 and cfg['max_id_tokens']==16384
        assert cfg['temperature']==cfg['reasoning_temperature']==cfg['final_temperature']==0
        for name,item in record['templates'].items(): assert item['text']==(base/'frozen-inputs/templates'/('llm-section-'+name+'.txt')).read_text()
    assert digest(base/'embeddings/embeddings.npz')==ep['embeddings']['sha256']
    primary=set(ep['primary_case_ids']);diag={c['id'] for c in json.loads((base/'diagnostics.json').read_bytes())['cases']}
    assert len(primary)==600 and len(diag)==44 and not primary&diag
    cases={c['id']:c for c in ep['panel']['cases']};assert set(cases)==primary|diag
    documents={d['id']:d for d in ep['documents']}
    raw=np.load(base/'embeddings/embeddings.npz',allow_pickle=False);rawlookup={str(k):v for k,v in zip(raw['document_ids'],raw['embeddings'])}
    for d in ep['documents']:
        assert digest(base/'embeddings/vectors'/(d['id']+'.npy'))==json.loads((base/'embeddings/vectors'/(d['id']+'.json')).read_bytes())['vector_sha256']
        assert np.array_equal(np.load(base/'embeddings/vectors'/(d['id']+'.npy'),allow_pickle=False),rawlookup[d['id']])
        import hashlib
        assert hashlib.sha256(d['text'].encode()).hexdigest()==d['id']
        expected=ep['template_text'].replace('{content}',d['content_text']) if d['input_kind']=='review_document' else 'Instruct: '+ep['queries']['instruction']+'\nQuery:'+d['content_text']
        assert d['text']==expected and d['input_tokens']<=8192
    for condition,mapping in ep['mappings'].items():
        for cid,rows in mapping.items():
            pos=0
            for r in rows:
                assert r['start']==pos and r['text']==cases[cid]['text'][r['start']:r['end']]
                assert documents[r['document_id']]['content_text']==r['text']
                pos=r['end']
            assert pos==len(cases[cid]['text'])
    profiles=json.loads((base/'analysis/profiles.json').read_bytes());passages=json.loads((base/'analysis/passages.json').read_bytes());scores=np.asarray(profiles['scores']);z=np.load(base/'analysis/primary-cache.npz',allow_pickle=False)
    np.testing.assert_array_equal(scores,z['scores']);assert scores.shape==(63,4,12,12)
    np.testing.assert_allclose(scores,np.swapaxes(scores,2,3),atol=1e-10);assert np.max(np.abs(scores))<=1.0000001
    grouped=defaultdict(dict)
    for p in json.loads((base/'sampling-paths.json').read_bytes()):
        assert set(p['case_ids'])<=primary;assert len(p['case_ids'])==p['size']
        if not p['replacement']: assert len(set(p['case_ids']))==p['size']
        grouped[(p['family'],p['size'],p['repeat'])][p['appid']]=p['case_ids']
    games=profiles['games'];max_error=0;replayed=0
    for gi,g in enumerate(profiles['groups']):
        draws=grouped[(g['family'],g['size'],g['repeat'])];views={}
        for mi,condition in enumerate(('unsplit','cheap')):
            for ai,app in enumerate(games):
                cids=app['nested_case_ids'];rows=[dict(r,case_id=cid) for cid in cids for r in ep['mappings'][condition][cid]]
                v=np.stack([lookup[r['document_id']] for r in rows]);w=source_mass([r['case_id'] for r in rows],[r['content_tokens'] for r in rows],draws[app['appid']])
                for cid,count in Counter(draws[app['appid']]).items(): assert np.isclose(sum(w[i] for i,r in enumerate(rows) if r['case_id']==cid),count/g['size'])
                rv=np.stack([review_mean(np.stack([lookup[r['document_id']] for r in ep['mappings'][condition][cid]]),[r['content_tokens'] for r in ep['mappings'][condition][cid]],'tokens')[0] for cid in cids])
                np.testing.assert_allclose(centroid(rv,cids,draws[app['appid']]),z['vectors'][gi,mi,ai],rtol=0,atol=1e-12)
                views[(mi,ai)]=(v,w)
            np.testing.assert_allclose(cosine(z['vectors'][gi,mi],z['vectors'][gi,mi]),scores[gi,mi],rtol=0,atol=1e-12)
        # Replay DSP/NPLH for every draw in both alignment conditions.
        ai=next(i for i,g in enumerate(games) if g['appid']==1366540);bi=next(i for i,g in enumerate(games) if g['appid']==1472660)
        for mi in range(2):
            v,w=views[(mi,ai)];v2,w2=views[(mi,bi)];s,flow,err=alignment(cosine(v,v2),w,w2)
            assert abs(s-scores[gi,mi+2,ai,bi])<1e-10;max_error=max(max_error,err);replayed+=1
    assert profiles['max_transport_marginal_error']<1e-7
    for q in passages['probes']:
        for bank,hits in q['matches'].items():
            cids=[r['case_id'] for r in hits];assert len(set(cids))==len(cids)
            assert set(cids)<=(primary if bank.startswith('primary') else {p['case_id'] for p in passages['passage_queries']})
            for hit in hits: assert abs(cosine(np.array([lookup[q['document_id']]]),np.array([lookup[hit['document_id']]]))[0,0]-hit['score'])<1e-12
    for q in passages['passage_queries']:
        for mode,queries in q['modes'].items():
            for part in queries:
                for bank,hits in part['matches'].items():
                    cids=[h['case_id'] for h in hits];assert len(set(cids))==len(cids) and q['case_id'] not in cids and set(cids)<=primary
                    for hit in hits: assert abs(cosine(np.array([lookup[part['query']['document_id']]]),np.array([lookup[hit['document_id']]]))[0,0]-hit['score'])<1e-12
    with sqlite3.connect((base/'analysis/embeddings.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        assert db.execute('SELECT count(*) FROM recipes').fetchone()[0]==2
        assert db.execute('SELECT count(*) FROM sources WHERE is_primary=1').fetchone()[0]==600
        sqlrows=db.execute('SELECT id,recipe_id,rendered_input,dimension,vector_f32 FROM inputs').fetchall();assert len(sqlrows)==len(documents)
        for identifier,recipe,text,dimension,blob in sqlrows:
            assert recipe==documents[identifier]['input_kind'] and text==documents[identifier]['text'] and dimension==2560
            np.testing.assert_array_equal(np.frombuffer(blob,dtype='<f4'),rawlookup[identifier])
        assert db.execute('SELECT count(*) FROM draws').fetchone()[0]==sum(len(p['case_ids']) for p in json.loads((base/'sampling-paths.json').read_bytes()))
        for mode,mapping in ep['mappings'].items():
            for cid,rows in mapping.items():
                saved=db.execute('SELECT input_id,start_offset,end_offset,content_tokens FROM occurrences WHERE condition=? AND case_id=? ORDER BY section_index',(mode,cid)).fetchall()
                assert saved==[(r['document_id'],r['start'],r['end'],r['content_tokens']) for r in rows]
    data={'profiles':profiles,'passages':passages,'panel':ep['panel'],'mappings':ep['mappings']}
    assert render(data)==(report/'index.html').read_text()
    def command(args):
        r=subprocess.run([str(a) for a in args],cwd=ROOT,capture_output=True,text=True)
        if r.returncode: raise ValueError(r.stderr[-5000:])
        return json.loads(r.stdout)
    print('Numeric and database checks passed; auditing source prompts and tokenizers',flush=True)
    segmentation=command([llm_python,'-c',SEGMENT_AUDIT,base]);tokenizer=command([embedding_python,'-c',TOKEN_AUDIT,base/'embeddings']);viewer=command([node,'-e',VIEWER_AUDIT,report/'index.html'])
    for label,path in [('embedding',base/'embeddings/runtime.json'),('segmentation',base/'frozen-inputs/llm-checkpoint-qwen38-27b.json')]:
        runtime=json.loads(path.read_bytes());directory=Path(runtime.get('cached_checkpoint',runtime.get('directory','')));assets=runtime.get('assets',runtime.get('files'))
        for name,item in assets.items(): assert digest(directory/name)==item['sha256']
    result={'status':'verified','manifest_sha256':digest(report/'manifest.json'),'primary_reviews':600,'diagnostic_reviews':44,'unique_embeddings':len(documents),
        'all_63_matched_centroid_draws_replayed':True,'alignment_pair_replays':replayed,'max_replayed_marginal_error':max_error,
        'source_weights_and_membership':True,'source_and_query_sqlite_roundtrip':True,'checkpoint_assets':True,
        'segmentation':segmentation,'embedding_tokenizer':tokenizer,'viewer':viewer}
    save(report/'verification.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--node',type=Path,required=True);p.add_argument('--embedding-python',type=Path,required=True);p.add_argument('--llm-python',type=Path,required=True);a=p.parse_args();r=verify(a.base.resolve(),a.node.resolve(),a.embedding_python.absolute(),a.llm_python.absolute());print(json.dumps({k:v for k,v in r.items() if k!='segmentation'},indent=2))
