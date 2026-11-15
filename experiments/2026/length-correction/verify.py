#!/usr/bin/env python3
"""Replay correction identities, source-balanced profiles and representative held-out probes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from run import ROOT,REPO,load,sha,save,bank,split_games,METHODS,probe_grid,passages,query_rows
from length_math import unit,mm,mean,moments,within_moments,game_review_weights,transform
from bounded_map_math import cosine_distance,neighbors,overlap


def verify(output):
    plan=load(output/'plan.json');r=load(output/'analysis/results.json');manifest=load(output/'report/manifest.json')
    assert r['plan_sha256']==sha(output/'plan.json')
    for path,digest in {**plan['upstream_pins'],**manifest['inputs']}.items():assert sha(path)==digest,path
    for name,digest in plan['implementation_sha256'].items():assert sha(ROOT/name)==sha(output/'implementation'/name)==digest,name
    for name,digest in manifest['files'].items():assert sha(output/'report'/name)==digest,name
    base=Path(plan['source_base']);ep=load(base/'embeddings/plan.json');games=plan['games'];apps=[g['appid'] for g in games]
    assert plan['splits']==split_games(games)
    groups=[set(v) for v in plan['splits'].values()];assert len(set.union(*groups))==63
    assert all(not(a&b) for i,a in enumerate(groups) for b in groups[i+1:])
    raw=np.load(base/'embeddings/embeddings.npz',allow_pickle=False);lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
    z=np.load(output/'analysis/profiles.npz',allow_pickle=False);assert sha(output/'analysis/profiles.npz')==r['profiles_sha256']
    assert list(z['appids'])==apps and list(z['methods'])==METHODS
    original=np.load(base/'analysis/original-space.npz',allow_pickle=False)['vectors']
    drawlist=load(base/'sampling-paths.json');draws={(v['appid'],v['repeat']):v['case_ids'] for v in drawlist}
    profile_checks=0;probe_checks=0;passage_checks=0
    for mi,mode in enumerate(['whole','sections']):
        print('Auditing',mode,flush=True)
        rows,x,tokens,appids,cids=bank(ep,games,lookup,mode);fits=np.load(output/'fits'/(mode+'.npz'),allow_pickle=False)
        masks={name:np.isin(appids,group) for name,group in plan['splits'].items()};cal,pr,ev=[masks[n] for n in ['calibration','probe','evaluation']]
        weights={name:game_review_weights(appids[mask],[cids[i] for i in np.flatnonzero(mask)],tokens[mask]) for name,mask in masks.items()}
        known={rows[i]['document_id'] for i in np.flatnonzero(cal|pr)};novel=np.array([rows[i]['document_id'] not in known for i in np.flatnonzero(ev)])
        assert int(novel.sum())==r['modes'][mode]['eval_novel_text_occurrences']
        source_indices={}
        for i,cid in enumerate(cids):source_indices.setdefault(cid,[]).append(i)
        for method_index,method in enumerate(METHODS):
            fields={key.split('__',1)[1]:fits[key] for key in fits.files if key.startswith(method+'__')}
            fields['kind']='raw' if method=='raw' else 'regression' if method=='length_regression' else 'projection'
            if fields['kind']=='projection':fields['alpha']=.5 if method=='length_half' else 1.
            y=transform(x,tokens,fields,False);normalized=unit(y);saved=r['modes'][mode]['methods'][method]
            np.testing.assert_allclose(float(np.einsum('nd,nd->n',x,normalized,optimize=False).mean()),saved['mean_original_cosine'],atol=1e-12,rtol=0)
            if method in ['length_full','length_regression']:
                centered=y[cal].copy();labels=np.log1p(tokens[cal]);label_residual=labels.copy()
                for app in plan['splits']['calibration']:
                    subset=appids[cal]==app
                    centered[subset]-=mean(y[cal][subset],weights['calibration'][subset])
                    label_residual[subset]-=np.average(labels[subset],weights=weights['calibration'][subset])
                covariance=np.einsum('n,nd,n->d',weights['calibration'],centered,label_residual,optimize=False)
                assert np.linalg.norm(covariance)<1e-10
            if method.startswith('leace_'):
                labels=np.log1p(tokens[cal])[:,None] if method=='leace_log' else np.eye(4)[np.digitize(tokens[cal],[8,32,128],right=True)]
                _,_,_,cross=moments(y[cal],labels,weights['calibration'])
                assert np.linalg.norm(cross)<1e-9
                np.testing.assert_allclose(mm(fields['right'].T,fields['left']),np.eye(fields['left'].shape[1]),atol=1e-7,rtol=0)
            rv={}
            for g in games:
                for cid in g['ordered_case_ids']:
                    indices=source_indices[cid]
                    v=np.sum(normalized[indices]*tokens[indices,None],axis=0)/tokens[indices].sum()
                    rv[cid]=unit(v)
            for di,repeat in enumerate([None]+list(range(12))):
                replay=[]
                for g in games:
                    ids=g['ordered_case_ids'];chosen=ids if repeat is None else draws[g['appid'],repeat];counts=Counter(chosen)
                    assert set(counts)<=set(ids) and len(chosen)==len(ids)
                    v=np.sum(np.stack([rv[cid] for cid in ids])*np.array([counts[cid] for cid in ids])[:,None],axis=0)
                    replay.append(unit(v))
                replay=np.stack(replay);np.testing.assert_allclose(replay,z['vectors'][mi,method_index,di],atol=1e-12,rtol=0)
                for k in [5,10]:assert neighbors(cosine_distance(replay),apps,k)==saved['rankings'][di][str(k)]
                profile_checks+=1
            if method=='raw':np.testing.assert_allclose(z['vectors'][mi,method_index],original[:,mi],atol=1e-12,rtol=0)
            if method in ['raw','length_full','leace_log']:
                for stage,values in [('before_normalization',y),('after_normalization',normalized)]:
                    test=probe_grid(values[pr],np.log1p(tokens[pr]),weights['probe'],values[ev],np.log1p(tokens[ev]),weights['evaluation'],novel)
                    for penalty in test:
                        for subset in ['all','novel_text']:
                            np.testing.assert_allclose(test[penalty][subset]['r2'],saved['probes'][stage][penalty][subset]['r2'],atol=1e-10,rtol=0)
                    probe_checks+=1
            if mode=='sections':
                selections=query_rows(rows);again=passages(rows,normalized,selections,ev)
                for a,b in zip(again,saved['passages']):
                    assert a['status']==b['status']
                    if a['status']!='available':continue
                    assert a['target_review_rank_global']==b['target_review_rank_global']
                    assert a['target_review_rank_within_target_game']==b['target_review_rank_within_target_game']
                    assert len({v['case_id'] for v in a['matches']})==len(a['matches'])
                    assert all(v['case_id']!=a['left_case_id'] for v in a['matches'])
                    np.testing.assert_allclose(a['fixed_pair_cosine'],b['fixed_pair_cosine'],atol=1e-12,rtol=0)
                    passage_checks+=1
            print('Verified',mode,method,flush=True)
    result={'status':'verified','manifest_sha256':sha(output/'report/manifest.json'),'source_reviews':plan['source_reviews'],
            'source_snippets':plan['source_snippets'],'disjoint_game_groups':[len(v) for v in groups],
            'profile_panels_replayed':profile_checks,'full_probe_grid_stage_replays':probe_checks,
            'passage_checks_replayed':passage_checks,'training_erasure_identities':True,
            'raw_baselines_match_original':True,'verifier_sha256':sha(Path(__file__))}
    save(output/'report/verification.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/length-v1');a=p.parse_args();print(json.dumps(verify(a.output.resolve()),indent=2))
