"""Independent direct-deletion replay of saved full-bank review evidence."""
import json
import hashlib
import random
from pathlib import Path
import numpy as np
from bounded_map_math import unit, cosine_distance, neighbors
from prepare_bounded_map import ROOT, sha
from analyze_relationship_evidence import cross_cosines, distinct_pairs


def verify(base,data,ep,lookup,mode_vectors):
    result=json.loads((base/'analysis/relationship-evidence.json').read_bytes())
    assert result['implementation_sha256']==sha(ROOT/'analyze_relationship_evidence.py')
    for path,digest in result['inputs'].items():assert sha(path)==digest,path
    games={g['appid']:g for g in data['games']};apps=[g['appid'] for g in data['games']];idx={a:i for i,a in enumerate(apps)}
    cases={c['id']:c for c in ep['panel']['cases']}
    profiles=np.load(base/'analysis/original-space.npz',allow_pickle=False)['vectors'][0]
    global_scores=[(1-cosine_distance(v))[np.triu_indices(len(apps),1)] for v in profiles]
    for mode,values in zip(['whole','sections'],global_scores):
        r=result['cohort_cosines'][mode]
        np.testing.assert_allclose([values.mean(),np.median(values)], [r['mean'],r['median']],atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.quantile(values,[.1,.9]),r['q10_q90'],atol=1e-12,rtol=0)
    assert float(np.mean(global_scores[1]>global_scores[0]))==result['fraction_all_game_pairs_with_higher_section_cosine']
    influence_count=0;pair_count=0
    for pair in result['pairs']:
        a,b=pair['a'],pair['b'];idsa,idsb=[games[app]['ordered_case_ids'] for app in [a,b]]
        for mi,mode in enumerate(['whole','sections']):
            r=pair['modes'][mode];va,vb=mode_vectors[mode,a],mode_vectors[mode,b]
            score=float(np.sum(unit(va.mean(0))*unit(vb.mean(0))))
            np.testing.assert_allclose(score,r['cosine'],atol=1e-12,rtol=0)
            for side,ids,v,other in [('a',idsa,va,unit(vb.mean(0))),('b',idsb,vb,unit(va.mean(0)))]:
                for item in r['influential_'+side]:
                    cid=item['case_id'];assert item['text']==cases[cid]['text']
                    assert item['sections']==ep['mappings']['sections'][cid]
                    direct=score-float(np.sum(unit(np.delete(v,ids.index(cid),axis=0).mean(0))*other))
                    np.testing.assert_allclose(direct,item['cosine_drop_if_removed'],atol=1e-12,rtol=0);influence_count+=1
            deleted=r['targeted_deletion'];pa=unit(np.delete(va,[idsa.index(cid) for cid in deleted['case_ids_a']],axis=0).mean(0));pb=unit(np.delete(vb,[idsb.index(cid) for cid in deleted['case_ids_b']],axis=0).mean(0))
            np.testing.assert_allclose(float(np.sum(pa*pb)),deleted['cosine'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(score-float(np.sum(pa*pb)),deleted['cosine_drop'],atol=1e-12,rtol=0)
            rng=random.Random(int.from_bytes(hashlib.sha256(f'45:review-deletion:{a}:{b}'.encode()).digest(),'big'))
            random_drops=[]
            for _ in range(100):
                xa=rng.sample(range(len(va)),len(deleted['case_ids_a']));xb=rng.sample(range(len(vb)),len(deleted['case_ids_b']))
                random_drops.append(score-float(np.sum(unit(np.delete(va,xa,axis=0).mean(0))*unit(np.delete(vb,xb,axis=0).mean(0)))))
            np.testing.assert_allclose(np.mean(random_drops),deleted['random_100_drop_mean'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(np.quantile(random_drops,[.1,.9]),deleted['random_100_drop_q10_q90'],atol=1e-12,rtol=0)
            changed=profiles[mi].copy();changed[idx[a]]=pa;changed[idx[b]]=pb
            ranks=neighbors(cosine_distance(changed),apps,len(apps)-1)
            assert ranks[idx[a]].index(b)+1==deleted['rank_b_for_a']
            assert ranks[idx[b]].index(a)+1==deleted['rank_a_for_b']
            ranks=neighbors(cosine_distance(profiles[mi]),apps,len(apps)-1)
            assert ranks[idx[a]].index(b)+1==r['rank_b_for_a']
            assert ranks[idx[b]].index(a)+1==r['rank_a_for_b']
        # Reconstruct the attribution using per-review profile contributions, independently.
        terms=[]
        for app,other,side,ids in [(a,b,'a',idsa),(b,a,'b',idsb)]:
            whole,sections=mode_vectors['whole',app],mode_vectors['sections',app]
            terms_for_side=np.array([float(np.sum((v/np.linalg.norm(sections.mean(0))-w/np.linalg.norm(whole.mean(0)))*((profiles[0,idx[other]]+profiles[1,idx[other]])/2)))/len(ids) for w,v in zip(whole,sections)])
            terms.append(float(terms_for_side.sum()))
            np.testing.assert_allclose(terms[-1],pair['method_attribution_sums'][side],atol=1e-12,rtol=0)
            for item in pair['method_attribution'][side]:
                cid=item['case_id'];assert item['text']==cases[cid]['text']
                np.testing.assert_allclose(terms_for_side[ids.index(cid)],item['additive_cosine_delta'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(sum(terms),pair['method_delta'],atol=1e-12,rtol=0)
        passages=[];vectors=[]
        for ids in [idsa,idsb]:
            rows=[{**r,'case_id':cid,'review_id':cases[cid]['review_id']} for cid in ids for r in ep['mappings']['sections'][cid]]
            passages.append(rows);vectors.append(np.stack([lookup[r['document_id']] for r in rows]))
        scores=cross_cosines(*vectors)
        for longer,field in [(False,'passage_matches'),(True,'longer_passage_matches')]:
            ia=[i for i,r in enumerate(passages[0]) if not longer or r['content_tokens']>=24]
            ib=[i for i,r in enumerate(passages[1]) if not longer or r['content_tokens']>=24]
            again=distinct_pairs(scores[np.ix_(ia,ib)],[passages[0][i] for i in ia],[passages[1][i] for i in ib])
            assert [(r['left'],r['right']) for r in again]==[(r['left'],r['right']) for r in pair[field]]
            np.testing.assert_allclose([r['cosine'] for r in again],[r['cosine'] for r in pair[field]],atol=1e-12,rtol=0)
        pair_count+=1
    return {'relationship_pairs':pair_count,'individual_deletions_replayed':influence_count,
            'joint_deletions_replayed':pair_count*2,'additive_decomposition':True,
            'random_deletions_replayed':pair_count*2*100,'cohort_cosine_statistics':True,
            'distinct_source_passage_rankings_replayed':True}
