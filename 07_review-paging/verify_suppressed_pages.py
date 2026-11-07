#!/usr/bin/env python3
"""Replay suppressed ordering, original-text pooling, all UMAP fits and offline controls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

from suppressed_pages import ROOT,REPO,load,sha,save,fit_from_archive,CORRECTIONS,DEFAULT_OUTPUT
from suppressed_maps import analyze
from paging_math import unit,order_snippets,pack,page_weights,validate_sources
from length_math import transform
from bounded_map_math import cosine_distance,euclidean_distance,neighbors,overlap

VIEWER_AUDIT=r'''
const fs=require('node:fs'),vm=require('node:vm'),html=fs.readFileSync(process.argv[1],'utf8'),payload=html.match(/<script type="application\/json" id="map-data">([\s\S]*?)<\/script>/)[1],data=JSON.parse(payload),script=html.match(/<script id="map-viewer">([\s\S]*?)<\/script>/)[1];
if(payload.includes('<')||payload.includes('&'))throw Error('unsafe payload');
class Element{constructor(){this.children=[];this.listeners={};this.style={};this.value='';}add(o){this.children.push(o);if(!this.value)this.value=o.value;}append(...v){this.children.push(...v);}replaceChildren(...v){this.children=v;}addEventListener(n,f){this.listeners[n]=f;}on(n,f){this.listeners[n]=f;}}
const elements={},plots={},events={},document={getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element(),createTextNode:s=>({textContent:s})};elements['map-data']=new Element();elements['map-data'].textContent=JSON.stringify(data);
const context={document,location:{hash:''},history:{replaceState(a,b,h){context.location.hash=h;}},Option:function(t,v){this.text=t;this.value=String(v);},addEventListener:(n,f)=>events[n]=f,Plotly:{react(id,traces,layout,config){plots[id]={traces,layout,config};return Promise.resolve();}}};vm.createContext(context);vm.runInContext(script,context);
function check(v,m){if(!v)throw Error(m);}
async function verifyState(game,left,right,seed,k){elements.anchor.value=String(game.appid);elements.left.value=left;elements.right.value=right;elements.seed.value=String(seed);elements.k.value=String(k);await context.refresh();check(elements.original.children.length===2,'original columns');for(const [side,method] of [['left',left],['right',right]]){const f=data.frames.find(f=>f.method===method&&f.seed===seed),p=plots['map-'+side];check(p.traces[0].x.length===data.games.length,'point count');check(p.traces[0].customdata.every((a,i)=>a===data.games[i].appid),'point identities');check(p.traces[0].x.every((x,i)=>x===f.coordinates[i][0]),'point coordinates');check(p.layout.uirevision.startsWith(side+'-'),'independent views');}for(const col of elements.original.children)check(col.children[1].children.length===k+1,'neighbor table size');}
(async()=>{let states=0;await context.refresh();for(const game of data.games)for(let mi=0;mi<data.methods.length;mi++)for(const seed of data.umap_seeds)for(const k of [5,10]){await verifyState(game,data.methods[mi],data.methods[(mi+1)%data.methods.length],seed,k);states++;}for(const left of data.methods)for(const right of data.methods){await verifyState(data.games[0],left,right,data.umap_seeds[0],5);states++;}for(const game of data.games){context.location.hash='#game-'+game.appid;events.hashchange();await context.refresh();check(Number(elements.anchor.value)===game.appid,'hash anchor');}const last=data.games.at(-1).appid;elements['map-left'].listeners.plotly_click({points:[{customdata:last}]});await context.refresh();check(Number(elements.anchor.value)===last,'click anchor');console.log(JSON.stringify({states,profile_choices:data.methods.length,map_frames:data.frames.length,all_profile_pairs:true,hash_and_click:true,scope:'mocked DOM/Plotly calls, not browser visual QA'}));})().catch(e=>{console.error(e);process.exitCode=1;});
'''

TOKEN_AUDIT=r'''
import json,sys
from pathlib import Path
b=Path(sys.argv[1]);sys.path.insert(0,str(b/'embeddings/implementation'))
from embed_split_reviews import load_model_class
p=json.loads((b/'embeddings/plan.json').read_bytes());i=p['model'];m=load_model_class(b/'embeddings/implementation/qwen3_model.py')(model_name=i['model_name'],revision=i['resolved_revision'],max_length=i['max_length'],local_files_only=True,load_weights=False)
assert m.get_provenance()==i
for d in p['documents']:
 assert m.count_document_tokens(d['text'])==d['input_tokens']<=i['max_length']
 assert len(m.tokenize_content(d['content_text']))==d['content_tokens']
print(json.dumps({'inputs':len(p['documents']),'token_counts_replayed':True,'weights_loaded':False}))
'''


def verify(output):
    p=load(output/'plan.json');ep=load(output/'embeddings/plan.json');r=load(output/'analysis/results.json');manifest=load(output/'report/manifest.json')
    for path,digest in {**p['upstream_pins'],**ep['upstream_pins'],**r['inputs'],**manifest['inputs']}.items():assert sha(path)==digest,path
    for name,digest in p['implementation_sha256'].items():
        path=REPO/'08_length-correction'/name if name=='length_math.py' else ROOT/name
        assert sha(path)==sha(output/'implementation'/name)==digest,name
    for name,digest in manifest['files'].items():assert sha(output/'report'/name)==digest,name
    for name,digest in ep['implementation_sha256'].items():assert sha(output/'embeddings/implementation'/name)==digest,name
    old=load(Path(p['previous_paging'])/'plan.json');se=load(Path(p['source_base'])/'embeddings/plan.json');cases={c['id']:c for c in se['panel']['cases']}
    assert p['snippets']==old['snippets'] and p['source_reviews']==len(cases)
    raw=np.load(Path(p['source_base'])/'embeddings/embeddings.npz',allow_pickle=False);lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
    new=np.load(output/'embeddings/embeddings.npz',allow_pickle=False);new_vectors={str(k):unit(v) for k,v in zip(new['document_ids'],new['embeddings'])}
    assert list(new['document_ids'])==[d['id'] for d in ep['documents']]
    for d,v in zip(ep['documents'],new['embeddings']):
        path=output/'embeddings/vectors'/(d['id']+'.npy');meta=load(path.with_suffix('.json'));assert sha(path)==meta['vector_sha256']
        np.testing.assert_array_equal(np.load(path,allow_pickle=False),v)
    z=np.load(output/'analysis/profiles.npz',allow_pickle=False);methods=list(z['methods']);apps=list(map(int,z['appids']));previous=np.load(Path(p['previous_paging'])/'analysis/profiles.npz',allow_pickle=False)
    np.testing.assert_array_equal(z['vectors'][:len(previous['methods'])],previous['vectors']);assert methods[:len(previous['methods'])]==list(previous['methods'])
    fits=np.load(output/'fits/sections.npz',allow_pickle=False);assert sha(output/'fits/sections.npz')==sha(Path(p['correction_base'])/'fits/sections.npz')
    order_checks=0
    for gi,g in enumerate(p['games']):
        assert g['ordered_case_ids']==old['games'][gi]['ordered_case_ids'];ids=set(g['ordered_case_ids']);rows=[v for v in p['snippets'] if v['case_id'] in ids]
        x=np.stack([lookup[v['document_id']] for v in rows]);tokens=np.asarray([v['content_tokens'] for v in rows],float)
        for method in CORRECTIONS:
            corrected=transform(x,tokens,fit_from_archive(fits,method),normalize=True);order,meta=order_snippets(rows,corrected,'pca1',0,g['appid']);again=pack(rows,order,p['target_source_tokens']);pages=g['arms'][method]['pages']
            assert [(v['snippet_ids'],v['body'],v['source_tokens']) for v in again]==[(v['snippet_ids'],v['body'],v['source_tokens']) for v in pages]
            validate_sources({cid:cases[cid] for cid in ids},rows,pages);weights=page_weights(rows,pages)
            for page in pages:
                import hashlib
                assert hashlib.sha256(p['template_text'].replace('{content}',page['body']).encode()).hexdigest()==page['document_id']
            v=np.stack([new_vectors[pg['document_id']] for pg in pages])
            for field in ['tokens','review_mass_approx']:
                value=unit(np.sum(v*np.asarray(weights[field])[:,None],axis=0));np.testing.assert_allclose(value,z['vectors'][methods.index(method+'/'+field),gi],atol=1e-12,rtol=0)
            order_checks+=1
    for mi,method in enumerate(methods):
        d=cosine_distance(z['vectors'][mi])
        for k in [5,10]:assert neighbors(d,apps,k)==r['rankings'][method]['neighbors'][str(k)]
    import umap
    from sklearn.manifold import trustworthiness
    for f in r['frames']:
        method=f['method'];d=cosine_distance(z['vectors'][methods.index(method)]);coords=np.asarray(f['coordinates'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');again=umap.UMAP(**r['umap_settings'],random_state=f['seed'],transform_seed=f['seed']).fit_transform(d.copy())
        np.testing.assert_array_equal(again,coords)
        for k in [5,10]:
            key=str(k);n=neighbors(euclidean_distance(coords),apps,k);assert n==f['neighbors'][key];values=overlap(r['rankings'][method]['neighbors'][key],n)
            np.testing.assert_array_equal(values,f['metrics'][key]['per_game']);assert abs(np.mean(values)-f['metrics'][key]['preservation'])<1e-12
            assert abs(trustworthiness(d,coords,n_neighbors=k,metric='precomputed')-f['metrics'][key]['trustworthiness'])<1e-12
        exported=load(output/'maps'/(method.replace('/','--')+f'--seed-{f["seed"]}.json'));assert exported['appids']==apps
        np.testing.assert_array_equal(exported['xs'],coords[:,0]);np.testing.assert_array_equal(exported['ys'],coords[:,1])
    def call(command):
        run=subprocess.run(list(map(str,command)),cwd=ROOT,text=True,capture_output=True)
        if run.returncode:raise RuntimeError(run.stderr[-6000:])
        return json.loads(run.stdout)
    token=call([REPO/'02_embeddingdataset/.venv/bin/python','-c',TOKEN_AUDIT,output])
    viewer=call(['/Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node','-e',VIEWER_AUDIT,output/'report/index.html'])
    result={'status':'verified','manifest_sha256':sha(output/'report/manifest.json'),'source_reviews':len(cases),'snippets':len(p['snippets']),
            'new_orders_replayed':order_checks,'old_profile_arrays_exactly_equal':True,'umap_fits_replayed':len(r['frames']),
            'page_pooling_and_source_coverage':True,'embedding_tokens':token,'viewer':viewer}
    save(output/'report/verification.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args();print(json.dumps(verify(a.output.resolve()),indent=2))
