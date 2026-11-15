#!/usr/bin/env python3
"""Primary-only matched profiles, nested resampling, and source-level game evidence."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import scipy
from split_embedding_math import unit, cosine, review_mean
from profile_math import alignment, source_mass, centroid, summary, top_indices

METHODS = ['whole_mean','cheap_section_mean','whole_alignment','cheap_alignment']
LABELS = ['Whole reviews · equal review mean','Token sections → equal review mean','Whole reviews · balanced alignment','Sections · source-balanced alignment']
ROOT = Path(__file__).resolve().parent

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'); tmp.replace(p)

def load_bank(base):
    ep=json.loads((base/'embeddings/plan.json').read_bytes())
    if ep['status']!='complete': raise ValueError('Embeddings incomplete')
    a=np.load(base/'embeddings/embeddings.npz',allow_pickle=False)
    if list(a['document_ids']) != [d['id'] for d in ep['documents']]: raise ValueError('Input order changed')
    raw=unit(a['embeddings']); lookup={str(k):v for k,v in zip(a['document_ids'],raw)}
    return ep,lookup

def build(base):
    ep,lookup=load_bank(base); plan=json.loads((base/'plan.json').read_bytes())
    games=plan['selection']['games']; ids=[g['appid'] for g in games]; bank={}; primary=set(ep['primary_case_ids'])
    for g in games:
        cids=g['nested_case_ids']; records={}
        if not set(cids)<=primary: raise ValueError('Diagnostic leaked')
        for condition in ('unsplit','cheap'):
            rows=[dict(r,case_id=cid) for cid in cids for r in ep['mappings'][condition][cid]]
            vectors=np.stack([lookup[r['document_id']] for r in rows])
            rv=np.stack([review_mean(np.stack([lookup[r['document_id']] for r in ep['mappings'][condition][cid]]),
                [r['content_tokens'] for r in ep['mappings'][condition][cid]],'tokens')[0] for cid in cids])
            records[condition]={'rows':rows,'vectors':vectors,'review_vectors':rv,'owners':[r['case_id'] for r in rows],
                'tokens':[r['content_tokens'] for r in rows]}
        bank[g['appid']]={'ids':cids,**records}
    paths=json.loads((base/'sampling-paths.json').read_bytes()); grouped=defaultdict(dict)
    for p in paths: grouped[(p['family'],p['size'],p['repeat'])][p['appid']]=p['case_ids']
    groups=[{'family':k[0],'size':k[1],'repeat':k[2],'draws':v} for k,v in sorted(grouped.items(), key=lambda kv:({'nested':0,'subsample':1,'bootstrap':2}[kv[0][0]],kv[0][1],kv[0][2]))]
    fingerprint=hashlib.sha256()
    for g in games:
        for cond in ('unsplit','cheap'):
            b=bank[g['appid']][cond]; fingerprint.update(json.dumps(b['rows'],sort_keys=True).encode()); fingerprint.update(b['vectors'].tobytes())
    fingerprint.update((base/'sampling-paths.json').read_bytes())
    for f in ('analyze_profile_stability.py','profile_math.py','split_embedding_math.py'): fingerprint.update((ROOT/f).read_bytes())
    fingerprint.update((sys.version+np.__version__+scipy.__version__).encode())
    fp=fingerprint.hexdigest(); out=base/'analysis'; out.mkdir(exist_ok=True)
    pairs={}
    for i,a in enumerate(ids):
        for j in range(i+1,len(ids)):
            b=ids[j]
            for c in ('unsplit','cheap'): pairs[(i,j,c)]=cosine(bank[a][c]['vectors'],bank[b][c]['vectors'])
    cache=out/'primary-cache.npz'; cached=out/'primary-cache.json'
    if cache.exists() and cached.exists() and json.loads(cached.read_bytes())['fingerprint']==fp:
        z=np.load(cache,allow_pickle=False); matrices=z['scores']; vectors=z['vectors']; max_error=float(z['max_error']); print('Reused matched primary cache',flush=True)
    else:
        matrices=np.empty((len(groups),4,len(ids),len(ids))); vectors=np.empty((len(groups),2,len(ids),next(iter(lookup.values())).shape[0])); max_error=0.
        for gi,group in enumerate(groups):
            ws={}
            for i,app in enumerate(ids):
                draw=group['draws'][app]
                for k,c in enumerate(('unsplit','cheap')):
                    b=bank[app][c]; vectors[gi,k,i]=centroid(b['review_vectors'],bank[app]['ids'],draw)
                    ws[(i,c)]=source_mass(b['owners'],b['tokens'],draw)
            matrices[gi,0]=cosine(vectors[gi,0],vectors[gi,0]); matrices[gi,1]=cosine(vectors[gi,1],vectors[gi,1])
            matrices[gi,2:]=np.eye(len(ids))
            for (i,j,c),scores in pairs.items():
                score,flow,error=alignment(scores,ws[(i,c)],ws[(j,c)]); k=2 if c=='unsplit' else 3
                matrices[gi,k,i,j]=matrices[gi,k,j,i]=score; max_error=max(max_error,error)
            print('Profiles',gi+1,'/',len(groups),group['family'],group['size'],group['repeat'],flush=True)
        np.savez_compressed(cache,scores=matrices,vectors=vectors,max_error=max_error)
        save(cached,{'fingerprint':fp,'runtime':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__}})
    full=next(i for i,g in enumerate(groups) if g['family']=='nested' and g['size']==50)
    triangle=np.triu_indices(len(ids),1); stability=[]; comparisons=[]
    for family in ('subsample','bootstrap'):
        for n in (10,25,50):
            indices=[i for i,g in enumerate(groups) if g['family']==family and g['size']==n]
            if not indices: continue
            for mi,m in enumerate(METHODS):
                errors=[]; overlap=[]; topchanges=[]; shifts=[]; drift=[]
                for i in indices:
                    errors.extend(np.abs(matrices[i,mi]-matrices[full,mi])[triangle])
                    for a in range(len(ids)):
                        r=top_indices(matrices[i,mi],a,11); ref=top_indices(matrices[full,mi],a,11)
                        overlap.append(len(set(r[:5])&set(ref[:5]))/5); topchanges.append(r[0]!=ref[0])
                        shifts.extend(abs(r.index(b)-ref.index(b)) for b in r)
                        if mi<2: drift.append(1-float(np.einsum('d,d->',vectors[i,mi,a],vectors[full,mi,a])))
                stability.append({'family':family,'size':n,'method':m,'repeats':len(indices), 'score_absolute_error_vs_full50':summary(errors),
                    'top5_overlap':summary(overlap),'top1_changed_fraction':float(np.mean(topchanges)),'rank_shift':summary(shifts),
                    'centroid_drift':summary(drift) if drift else None,
                    'distinct_sources_per_game':summary([len(set(groups[i]['draws'][app])) for i in indices for app in ids])})
            for baseline,split in ((0,1),(2,3)):
                effects=[]; noise=[]; rank_effect=[]; rank_noise=[]; pair_details=[]
                for index,i in enumerate(indices):
                    j=indices[(index+1)%len(indices)]
                    effects.extend(np.abs(matrices[i,split]-matrices[i,baseline])[triangle])
                    noise.extend(np.abs(matrices[i,baseline]-matrices[j,baseline])[triangle])
                    for a in range(len(ids)):
                        r=top_indices(matrices[i,baseline],a); s=top_indices(matrices[i,split],a); t=top_indices(matrices[j,baseline],a)
                        rank_effect.append(1-len(set(r)&set(s))/5); rank_noise.append(1-len(set(r)&set(t))/5)
                for a,b in zip(*triangle):
                    deltas=matrices[indices,split,a,b]-matrices[indices,baseline,a,b]
                    pair_details.append({'a':ids[a],'b':ids[b],'delta':summary(deltas),'positive_fraction':float(np.mean(deltas>0)),
                        'unsplit_source_std':float(np.std(matrices[indices,baseline,a,b],ddof=1))})
                comparisons.append({'family':family,'size':n,'baseline':METHODS[baseline],'split':METHODS[split],
                    'paired_absolute_method_effect':summary(effects),'between_draw_unsplit_variation':summary(noise),
                    'top5_replacement_method_effect':summary(rank_effect),'top5_replacement_source_variation':summary(rank_noise),'pairs':pair_details})
    evidence=[]
    for i,a in enumerate(ids):
        for j,b in enumerate(ids):
            if i>=j: continue
            item={'a':a,'b':b,'methods':{}}
            for k,c in enumerate(('unsplit','cheap')):
                x=bank[a][c]; y=bank[b][c]; wa=source_mass(x['owners'],x['tokens'],bank[a]['ids']); wb=source_mass(y['owners'],y['tokens'],bank[b]['ids'])
                score,flow,error=alignment(pairs[(i,j,c)],wa,wb)
                cells=sorted(zip(*np.where(flow>1e-10)),key=lambda ab: -(flow[ab]*pairs[(i,j,c)][ab]))[:24]
                item['methods'][METHODS[k+2]]={'score':score,'marginal_error':error,'matches':[{'left':x['rows'][u],'right':y['rows'][v],
                    'cosine':float(pairs[(i,j,c)][u,v]),'mass':float(flow[u,v]),'contribution':float(flow[u,v]*pairs[(i,j,c)][u,v])} for u,v in cells]}
                scores=cosine(x['review_vectors'],y['review_vectors']); mx=x['review_vectors'].mean(0); my=y['review_vectors'].mean(0)
                contributions=scores/(len(bank[a]['ids'])*len(bank[b]['ids'])*np.linalg.norm(mx)*np.linalg.norm(my))
                cells=sorted(zip(*triangle_for(scores.shape)),key=lambda uv:-contributions[uv])[:24]
                item['methods'][METHODS[k]]={'score':float(matrices[full,k,i,j]),'matches':[{'left_case_id':bank[a]['ids'][u],'right_case_id':bank[b]['ids'][v],
                    'cosine':float(scores[u,v]),'contribution':float(contributions[u,v])} for u,v in cells]}
            evidence.append(item)
    # Full-bank diagnostics, never included in the resampled main comparison.
    diagnostic_matrices={}; diagnostic_weights={}
    for mode in ('flat_equal','flat_tokens','whole_maxsim','cheap_maxsim'):
        matrix=np.eye(len(ids)); vals=[]; mass=[]
        for app in ids:
            b=bank[app]['unsplit' if mode=='whole_maxsim' else 'cheap']
            if mode=='flat_equal': w=np.ones(len(b['rows']))/len(b['rows'])
            elif mode=='flat_tokens': w=np.asarray(b['tokens'],float)/sum(b['tokens'])
            else: w=source_mass(b['owners'],b['tokens'],bank[app]['ids'])
            mass.append(w); vals.append(unit(np.einsum('i,id->d',w,b['vectors'],optimize=False)))
        if mode.startswith('flat'): matrix=cosine(np.stack(vals),np.stack(vals))
        else:
            c='unsplit' if mode=='whole_maxsim' else 'cheap'
            for i in range(len(ids)):
                for j in range(i+1,len(ids)):
                    s=pairs[(i,j,c)]; value=(np.einsum('i,i->',mass[i],s.max(1))+np.einsum('i,i->',mass[j],s.max(0)))/2
                    matrix[i,j]=matrix[j,i]=value
        diagnostic_matrices[mode]=matrix.tolist()
        diagnostic_weights[mode]=[{'appid':app,'max_source_share':max(sum(w for w,o in zip(mass[i],bank[app]['unsplit' if mode=='whole_maxsim' else 'cheap']['owners']) if o==cid) for cid in bank[app]['ids'])} for i,app in enumerate(ids)]
    result={'kind':'matched_primary_profile_stability','fingerprint':fp,'games':games,'methods':dict(zip(METHODS,LABELS)),
        'groups':[{k:v for k,v in g.items() if k!='draws'} for g in groups],'scores':matrices.tolist(),'stability':stability,'comparisons':comparisons,
        'evidence':evidence,'diagnostics':{'scores':diagnostic_matrices,'source_shares':diagnostic_weights},'max_transport_marginal_error':max_error,
        'scope':'600 primary review IDs only; 50 per game. All methods use matched whole-review draws. Bootstrap conditional on this fixed bank. Twelve repetitions are descriptive, not confidence intervals. Each scoring family has its own unsplit control. Raw score increases do not establish semantic quality.'}
    save(out/'profiles.json',result); return result


def triangle_for(shape): return np.indices(shape).reshape(2,-1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--base',type=Path,required=True); a=p.parse_args(); build(a.base.resolve())
