#!/usr/bin/env python3
"""Cached full-bank length correction, disjoint-game probes and matched game profiles."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import linalg

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
sys.path.insert(0,str(REPO/'12_plotly-map'))
from prepare_bounded_map import save,sha
from bounded_map_math import neighbors,cosine_distance,overlap,profile
from length_math import unit,mm,mean,moments,game_review_weights,fit_corrections,transform,ridge_predict,scores,rff_fit,rff_features,ridge_fit,ridge_solutions

METHODS=['raw','random_rank1','random_rank3','length_half','length_full','length_regression','leace_log','leace_bins']
PAIRS=[(1472660,832720),(413150,526870),(3240220,730),(1366540,1472660),(1472660,1856030),(413150,1432860),(526870,427520)]
EXTRA_EVAL=[730,1856030,1432860,10,1571380,599140,666140,1594320,983870]
PROBES=[
 ('watering','1472660-190603581','1856030-195132844','Watering plants','plants not being watered','shared mechanic'),
 ('farming','413150-152077042','1432860-152547686','A comfy game','adventuring alongside','shared mechanic'),
 ('factories','526870-151628295','427520-211832350','min-maxing','min/max','shared mechanic'),
 ('motion_sickness','1472660-201854950','1856030-142482800','intense migraines','motion sickness after','shared experience'),
 ('cheaters','3240220-189417592','730-193320393','Cheaters are fewer','Shit game with cheaters','shared experience'),
 ('weak_addiction_sickness','427520-211006656','1472660-209778886','factory building crack','gave me motion sickness','previous weak match'),
 ('period','1472660-202936926','832720-85327128','.','.','identical generic text'),
]


def load(p):return json.loads(p.read_bytes())


def split_games(games):
    evaluation=sorted({g['appid'] for g in games if g['anchor']}|set(EXTRA_EVAL))
    remaining=sorted((g['appid'] for g in games if g['appid'] not in evaluation),key=lambda a:hashlib.sha256(f'45:length-split:{a}'.encode()).hexdigest())
    calibration=sorted(remaining[::2]);probe=sorted(remaining[1::2])
    if [len(calibration),len(probe),len(evaluation)]!=[21,21,21]:raise ValueError('Unexpected cohort/split')
    return {'calibration':calibration,'probe':probe,'evaluation':evaluation}


def bank(ep,games,lookup,mode):
    rows=[]
    for g in games:
        for cid in g['ordered_case_ids']:
            for row in ep['mappings'][mode][cid]:rows.append({**row,'case_id':cid,'appid':g['appid']})
    x=np.stack([lookup[r['document_id']] for r in rows]);tokens=np.asarray([r['content_tokens'] for r in rows],float)
    apps=np.asarray([r['appid'] for r in rows]);cids=[r['case_id'] for r in rows]
    return rows,x,tokens,apps,cids


def probe_grid(train,y,w,test,test_y,test_w,novel):
    mx,mz,cov,cross=moments(train,y[:,None],w);result={}
    for penalty,beta_matrix in ridge_solutions(cov,cross,[1e-5,1e-3,1e-2]).items():
        beta=beta_matrix[:,0]
        prediction=ridge_predict(test,{'mean':mx,'target_mean':float(mz[0]),'beta':beta})
        result[str(penalty)]={'all':scores(test_y,prediction,test_w),
            'novel_text':scores(test_y[novel],prediction[novel],test_w[novel]) if novel.any() else None}
    return result


def pooling(x,rows,games):
    ids=[cid for g in games for cid in g['ordered_case_ids']];index={cid:i for i,cid in enumerate(ids)}
    sums=np.zeros((len(ids),x.shape[1]));masses=np.zeros(len(ids))
    for r,v in zip(rows,x):
        i=index[r['case_id']];sums[i]+=r['content_tokens']*v;masses[i]+=r['content_tokens']
    if np.any(masses<=0):raise ValueError('Lost source review mass')
    return ids,unit(sums/masses[:,None])


def query_rows(rows):
    selected=[]
    for name,a,b,phrase_a,phrase_b,kind in PROBES:
        def choose(cid,phrase):
            matches=[i for i,r in enumerate(rows) if r['case_id']==cid and (r['text']=='.' if phrase=='.' else phrase.casefold() in r['text'].casefold())]
            return min(matches,key=lambda i:(len(rows[i]['text']),rows[i]['start'])) if matches else None
        left,right=choose(a,phrase_a),choose(b,phrase_b)
        selected.append({'name':name,'left_index':left,'right_index':right,'left_case_id':a,'right_case_id':b,'kind':kind,
                         'status':'available' if left is not None and right is not None else 'missing_selected_phrase'})
    return selected


def passages(rows,x,selected,testmask):
    output=[];indices=np.flatnonzero(testmask)
    for query in selected:
        if query['status']!='available':output.append(query);continue
        i,j=query['left_index'],query['right_index'];q=rows[i];target=rows[j]
        similarities=np.einsum('nd,d->n',x[indices],x[i],optimize=False)
        order=sorted(range(len(indices)),key=lambda k:(-similarities[k],rows[indices[k]]['case_id'],rows[indices[k]]['section_index']))
        seen=set();rank=None;matches=[];source_order=[]
        for k in order:
            row=rows[indices[k]];cid=row['case_id']
            if cid==q['case_id'] or cid in seen:continue
            seen.add(cid);source_order.append(cid)
            if cid==target['case_id']:rank=len(seen)
            if len(matches)<5:matches.append({**row,'cosine':float(similarities[k])})
        targetgame=[cid for cid in source_order if cid.startswith(str(target['appid'])+'-')]
        output.append({**query,'left':q,'right':target,'fixed_pair_cosine':float(np.einsum('d,d->',x[i],x[j])),
                       'target_review_rank_global':rank,'target_review_rank_within_target_game':targetgame.index(target['case_id'])+1,
                       'matches':matches})
    return output


def run(base,output):
    if output.exists():raise ValueError('Use a new output directory')
    output.mkdir(parents=True);(output/'analysis').mkdir();(output/'fits').mkdir();(output/'implementation').mkdir()
    for name in ['run.py','length_math.py','report.py']:(output/'implementation'/name).write_bytes((ROOT/name).read_bytes())
    ep=load(base/'embeddings/plan.json');data=load(base/'analysis/metrics.json');games=data['games'];apps=[g['appid'] for g in games]
    assert ep['status']=='complete' and load(base/'plan.json')['reviews_per_game']==0
    assert sha(base/'embeddings/embeddings.npz')==ep['embeddings']['sha256']
    splits=split_games(games)
    plan={'kind':'cached_length_correction','source_base':str(base),'source_reviews':len(ep['panel']['cases']),
          'source_snippets':sum(map(len,ep['mappings']['sections'].values())),'games':games,'splits':splits,'methods':METHODS,
          'length_label':'log(1 + content tokens), separately for whole reviews and snippets',
          'weights':'Each game equal mass; each review equal mass within game; snippet mass divided by content-token fraction within its review',
          'projection_fit':'Shared within-game length cross-covariance on calibration games; apply same affine transform to all games',
          'regression_fit':'Shared within-game slope, global calibration length reference; requires actual input token count at application',
          'leace_fit':'Pooled weighted calibration covariance; scalar log length and four bins <=8,9-32,33-128,>128; full eigensystem with numerical pseudoinverse; no shrinkage/trace constraint',
          'probes':'Transform fit, probe fit and evaluation games disjoint. Refit full-dimensional ridge at predeclared penalties 1e-5,1e-3,1e-2; primary 1e-3. Nonlinear RBF random-feature ridge, 256 features and training-only median distance bandwidth. Report all held-out occurrences and subset whose exact rendered input appears in neither training group.',
          'ridge_solver':'Symmetric eigenbasis solve, independently checked normal-equation residual <=1e-7 relative; native Cholesky failed on an independently verified positive-definite 2560-dimensional matrix',
          'upstream_pins':{str(p):sha(p) for p in [base/'embeddings/plan.json',base/'embeddings/embeddings.npz',base/'analysis/metrics.json',base/'analysis/original-space.npz',base/'sampling-paths.json']},
          'implementation_sha256':{name:sha(output/'implementation'/name) for name in ['run.py','length_math.py','report.py']},
          'runtime':{n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn']},
          'scope':'No generation, database writes, source filtering or changes to original vectors. All 63-game rankings are exploratory and include fitting games; evaluation-only rankings use only the 21 held-out games. Separate transforms for whole and snippet representations. Statistical erasure is a training-distribution, pre-normalization property, not a semantic or nonlinear/generalization guarantee. Bootstrap draws keep fitted corrections fixed.'}
    save(output/'plan.json',plan)
    raw=np.load(base/'embeddings/embeddings.npz',allow_pickle=False);lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
    sampling=load(base/'sampling-paths.json');draws={(d['appid'],d['repeat']):d['case_ids'] for d in sampling}
    prior=np.load(base/'analysis/original-space.npz',allow_pickle=False)
    results={'modes':{},'splits':splits,'plan_sha256':sha(output/'plan.json'),'scope':plan['scope']};allprofiles=[]
    for mode in ['whole','sections']:
        print('Loading occurrence bank:',mode,flush=True);rows,x,tokens,appids,cids=bank(ep,games,lookup,mode)
        masks={name:np.isin(appids,group) for name,group in splits.items()}
        w={name:game_review_weights(appids[mask],[cids[i] for i in np.flatnonzero(mask)],tokens[mask]) for name,mask in masks.items()}
        cal,pr,ev=[masks[n] for n in ['calibration','probe','evaluation']]
        learned=fit_corrections(x[cal],tokens[cal],w['calibration'],appids[cal]);np.savez_compressed(output/'fits'/(mode+'.npz'),**{method+'__'+key:value for method,fit in learned.items() for key,value in fit.items() if isinstance(value,(float,np.ndarray))})
        trained_documents={rows[i]['document_id'] for i in np.flatnonzero(cal|pr)}
        novel=np.array([rows[i]['document_id'] not in trained_documents for i in np.flatnonzero(ev)])
        selections=query_rows(rows) if mode=='sections' else []
        method_results={};profiles=[]
        print('Fits ready:',mode,'calibration/probe/eval occurrences',*[int(masks[n].sum()) for n in masks],flush=True)
        for method in METHODS:
            start=time.time();fit=learned[method];corrected=transform(x,tokens,fit,normalize=False);norms=np.sqrt(np.einsum('nd,nd->n',corrected,corrected,optimize=False))
            normalized=unit(corrected)
            metrics={'fit_audit':fit.get('audit'),'mean_original_cosine':float(np.einsum('nd,nd->n',x,normalized,optimize=False).mean()),
                     'pre_norm_quantiles':np.quantile(norms,[0,.1,.5,.9,1]).tolist(),'probes':{}}
            for stage,values in [('before_normalization',corrected),('after_normalization',normalized)]:
                metrics['probes'][stage]=probe_grid(values[pr],np.log1p(tokens[pr]),w['probe'],values[ev],np.log1p(tokens[ev]),w['evaluation'],novel)
            omega,phase,bandwidth=rff_fit(normalized[pr],w['probe']);ftrain=rff_features(normalized[pr],omega,phase);ftest=rff_features(normalized[ev],omega,phase)
            nonlinear=ridge_fit(ftrain,np.log1p(tokens[pr]),w['probe']);prediction=ridge_predict(ftest,nonlinear)
            metrics['nonlinear_probe']={'bandwidth_squared':bandwidth,'all':scores(np.log1p(tokens[ev]),prediction,w['evaluation']),
                                        'novel_text':scores(np.log1p(tokens[ev])[novel],prediction[novel],w['evaluation'][novel])}
            review_ids,review_vectors=pooling(normalized,rows,games);position={cid:i for i,cid in enumerate(review_ids)}
            group_profiles=[]
            for repeat in [None]+list(range(12)):
                group=[]
                for g in games:
                    ids=g['ordered_case_ids'];rv=review_vectors[[position[cid] for cid in ids]];draw=ids if repeat is None else draws[g['appid'],repeat]
                    group.append(profile(rv,ids,draw))
                group_profiles.append(np.stack(group))
            group_profiles=np.asarray(group_profiles);profiles.append(group_profiles)
            if method=='raw':np.testing.assert_allclose(group_profiles,prior['vectors'][:,['whole','sections'].index(mode)],atol=1e-12,rtol=0)
            rankings=[]
            for group in group_profiles:rankings.append({str(k):neighbors(cosine_distance(group),apps,k) for k in [5,10]})
            metrics['rankings']=rankings;metrics['bootstrap_top5_overlap']=float(np.mean([overlap(g['5'],rankings[0]['5']) for g in rankings[1:]]))
            held=[i for i,a in enumerate(apps) if a in splits['evaluation']];heldapps=[apps[i] for i in held]
            metrics['heldout_only_top5']=neighbors(cosine_distance(group_profiles[0,held]),heldapps,5)
            metrics['pairs']=[]
            distance=cosine_distance(group_profiles[0]);allrank=neighbors(distance,apps,len(apps)-1)
            for a,b in PAIRS:
                i,j=apps.index(a),apps.index(b)
                metrics['pairs'].append({'a':a,'b':b,'cosine':float(1-distance[i,j]),'rank_b_for_a':allrank[i].index(b)+1,'rank_a_for_b':allrank[j].index(a)+1,
                    'top5_bootstrap_frequency_b_for_a':float(np.mean([b in g['5'][i] for g in rankings[1:]]))})
            metrics['passages']=passages(rows,normalized,selections,ev) if selections else []
            metrics['seconds']=time.time()-start;method_results[method]=metrics
            print(mode,method,'held-out length R2',metrics['probes']['after_normalization']['0.001']['all']['r2'],'seconds',round(metrics['seconds'],1),flush=True)
            save(output/'progress.json',{'status':'running','mode':mode,'method':method})
        baseline=method_results['raw']['rankings'][0]['5']
        for m in method_results.values():m['top5_overlap_with_raw']=float(np.mean(overlap(baseline,m['rankings'][0]['5'])))
        results['modes'][mode]={'occurrences':len(rows),'eval_novel_text_occurrences':int(novel.sum()),'methods':method_results}
        allprofiles.append(np.stack(profiles));save(output/'analysis/results.json',results)
    np.savez_compressed(output/'analysis/profiles.npz',vectors=np.asarray(allprofiles),modes=np.asarray(['whole','sections']),methods=np.asarray(METHODS),appids=np.asarray(apps))
    results['profiles_sha256']=sha(output/'analysis/profiles.npz');save(output/'analysis/results.json',results)
    from report import render
    render(output,plan,results);save(output/'progress.json',{'status':'complete'});return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=REPO/'12_plotly-map/outputs/bounded-map-all');p.add_argument('--output',type=Path,default=ROOT/'outputs/length-v1');a=p.parse_args();run(a.base.resolve(),a.output.absolute())
