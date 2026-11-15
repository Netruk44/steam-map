#!/usr/bin/env python3
"""Audit frozen source ownership, generated vectors, pooling and page input tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from run import ROOT,REPO,load,save,sha,source_bank
from paging_math import unit,validate_sources,page_weights,order_snippets,pack,coherence
sys.path.insert(0,str(REPO/'12_plotly-map'))
from bounded_map_math import neighbors,cosine_distance,overlap

TOKEN_AUDIT=r'''
import json,sys
from pathlib import Path
b=Path(sys.argv[1]);sys.path.insert(0,str(b/'embeddings/implementation'))
from embed_split_reviews import load_model_class
p=json.loads((b/'embeddings/plan.json').read_bytes());i=p['model']
m=load_model_class(b/'embeddings/implementation/qwen3_model.py')(model_name=i['model_name'],revision=i['resolved_revision'],max_length=i['max_length'],local_files_only=True,load_weights=False)
assert m.get_provenance()==i
for d in p['documents']:
 assert len(m.tokenize_content(d['content_text']))==d['content_tokens']
 assert m.count_document_tokens(d['text'])==d['input_tokens']<=i['max_length']
print(json.dumps({'page_inputs':len(p['documents']),'token_counts_replayed':True,'weights_loaded':False}))
'''


def verify(output):
    p=load(output/'plan.json');ep=load(output/'embeddings/plan.json');r=load(output/'analysis/results.json');m=load(output/'report/manifest.json')
    assert ep['status']=='complete'
    for path,digest in {**p['upstream_pins'],**ep['upstream_pins'],**r['inputs'],**m['inputs']}.items():assert sha(path)==digest,path
    for name,digest in p['implementation_sha256'].items():assert sha(ROOT/name)==sha(output/'implementation'/name)==digest,name
    for name,digest in ep['implementation_sha256'].items():assert sha(output/'embeddings/implementation'/name)==digest,name
    for name,digest in m['files'].items():assert sha(output/('analysis' if name!='index.html' else 'report')/name)==digest,name
    old,data,lookup=source_bank(Path(p['source_base']));cases={c['id']:c for c in old['panel']['cases']}
    assert len(cases)==p['source_reviews'] and len(data['games'])==len(p['games'])
    archive=np.load(output/'embeddings/embeddings.npz',allow_pickle=False);matrix=archive['embeddings']
    assert list(archive['document_ids'])==[d['id'] for d in ep['documents']]
    assert sha(output/'embeddings/embeddings.npz')==ep['embeddings']['sha256']
    vectors={str(key):unit(v) for key,v in zip(archive['document_ids'],matrix)}
    for doc,v in zip(ep['documents'],matrix):
        assert hashlib.sha256(doc['text'].encode()).hexdigest()==doc['id']
        assert doc['text']==p['template_text'].replace('{content}',doc['content_text'])
        file=output/'embeddings/vectors'/(doc['id']+'.npy');meta=load(file.with_suffix('.json'))
        assert sha(file)==meta['vector_sha256'];np.testing.assert_array_equal(v,np.load(file,allow_pickle=False))
    z=np.load(output/'analysis/profiles.npz',allow_pickle=False);methods=list(z['methods']);apps=list(map(int,z['appids']))
    assert apps==[g['appid'] for g in p['games']]
    assert set(methods)==set(r['methods'])
    for mi,name in enumerate(methods):
        d=cosine_distance(z['vectors'][mi]);assert neighbors(d,apps,5)==r['methods'][name]['top5']
        assert neighbors(d,apps,10)==r['methods'][name]['top10']
        np.testing.assert_allclose(1-d,r['methods'][name]['cosines'],atol=1e-12,rtol=0)
    count=0;pages_seen=0
    for gi,g in enumerate(p['games']):
        original=data['games'][gi];assert original['appid']==g['appid'] and original['ordered_case_ids']==g['ordered_case_ids']
        ids=set(g['ordered_case_ids']);rows=[v for v in p['snippets'] if v['case_id'] in ids]
        expected=[{**v,'id':f'{cid}:{v["section_index"]}','case_id':cid} for cid in original['ordered_case_ids'] for v in old['mappings']['sections'][cid]]
        assert rows==expected
        oldv=np.stack([lookup[v['document_id']] for v in rows])
        totals={cid:sum(v['content_tokens'] for v in rows if v['case_id']==cid) for cid in ids}
        for field,weights in [('snippet_token_mean',[v['content_tokens'] for v in rows]),('snippet_review_mass',[v['content_tokens']/totals[v['case_id']] for v in rows])]:
            independently=unit(np.sum(oldv*np.asarray(weights)[:,None],axis=0));np.testing.assert_allclose(independently,z['vectors'][methods.index(field),gi],atol=1e-12,rtol=0)
        for arm,record in g['arms'].items():
            pages=record['pages'];validate_sources({cid:cases[cid] for cid in ids},rows,pages)
            order,meta=order_snippets(rows,oldv,'pca1' if arm=='pca1' else 'shuffle',record['ordering']['seed'],g['appid'])
            replay=pack(rows,order,p['target_source_tokens'])
            assert [(v['snippet_ids'],v['body'],v['source_tokens']) for v in replay]==[(v['snippet_ids'],v['body'],v['source_tokens']) for v in pages]
            weights=page_weights(rows,pages)
            for page in pages:
                text=p['template_text'].replace('{content}',page['body'])
                assert hashlib.sha256(text.encode()).hexdigest()==page['document_id']
            for field in ['tokens','review_mass_approx']:
                weights_for_field=np.asarray(weights[field]);new=np.stack([vectors[v['document_id']] for v in pages])
                independently=unit(np.sum(new*weights_for_field[:,None],axis=0))
                np.testing.assert_allclose(independently,z['vectors'][methods.index(arm+'/'+field),gi],atol=1e-12,rtol=0)
            measured=coherence(rows,pages,oldv)
            np.testing.assert_allclose(measured['pair_weighted_mean'],record['coherence']['pair_weighted_mean'],atol=1e-12,rtol=0)
            count+=1;pages_seen+=len(pages)
    token=subprocess.run([str(REPO/'02_embeddingdataset/.venv/bin/python'),'-c',TOKEN_AUDIT,str(output)],capture_output=True,text=True,check=True)
    result={'status':'verified','source_reviews':len(cases),'snippets':p['source_snippets'],'games':len(p['games']),
            'order_and_source_coverage_replays':count,'page_occurrences':pages_seen,'embedding_inputs':len(ep['documents']),
            'input_token_replay':json.loads(token.stdout),'page_and_control_pooling_replayed':True,
            'manifest_sha256':sha(output/'report/manifest.json'),'verifier_sha256':sha(Path(__file__))}
    save(output/'report/verification.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/ordered-pages-v1');a=p.parse_args();print(json.dumps(verify(a.output.resolve()),indent=2))
