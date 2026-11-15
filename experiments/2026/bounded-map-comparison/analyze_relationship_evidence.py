#!/usr/bin/env python3
"""Trace game similarities to source reviews, exact deletion effects and passage matches."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import random

import numpy as np

from bounded_map_math import unit, review_vector
from prepare_bounded_map import ROOT, save, sha

# Cases follow the previous full-bank analysis; controls are illustrative, not labels.
PAIRS = [(1472660,832720,'odd'), (413150,526870,'odd'), (3240220,730,'cross-family'),
         (1366540,1472660,'historical question'), (1472660,1856030,'control'),
         (413150,1432860,'control'), (526870,427520,'control')]
MODES = ['whole','sections']


def cross_cosines(a,b):
    # Explicit reduction avoids spurious floating-point flags from the macOS BLAS path.
    scores=np.einsum('id,jd->ij',a,b,optimize=False)
    if not np.isfinite(scores).all():raise ValueError('Non-finite pair scores')
    return scores


def dot(a,b):
    scores=np.einsum('...d,d->...',a,b,optimize=False)
    if not np.isfinite(scores).all():raise ValueError('Non-finite dot product')
    return scores


def deletion_effects(vectors, other):
    """Positive values mean removing this review lowers cosine; renormalize exactly."""
    if len(vectors) < 2: raise ValueError('Need at least two reviews')
    center = unit(vectors.sum(0))
    return float(dot(center,other)) - dot(unit(vectors.sum(0)[None,:]-vectors),other)


def method_attribution(a_whole, a_sections, b_whole, b_sections):
    """Exact symmetric additive decomposition of the section-minus-whole cosine."""
    aw, ass, bw, bs = [v.mean(0) for v in [a_whole,a_sections,b_whole,b_sections]]
    paw,pas,pbw,pbs = [unit(v) for v in [aw,ass,bw,bs]]
    left = dot(a_sections/np.linalg.norm(ass)-a_whole/np.linalg.norm(aw),(pbs+pbw)/2) / len(a_whole)
    right = dot(b_sections/np.linalg.norm(bs)-b_whole/np.linalg.norm(bw),(pas+paw)/2) / len(b_whole)
    np.testing.assert_allclose(left.sum()+right.sum(), dot(pas,pbs)-dot(paw,pbw), atol=1e-12, rtol=0)
    return left,right


def distinct_pairs(scores, left, right, limit=8):
    """Greedy illustrative matches with distinct review IDs and exact text on each side."""
    order = np.argsort(-scores.ravel(), kind='stable')
    seen_left=set();seen_right=set();texts_left=set();texts_right=set();result=[]
    for position in order:
        i,j = np.unravel_index(position,scores.shape);a,b=left[i],right[j]
        if a['case_id'] in seen_left or b['case_id'] in seen_right or a['text'] in texts_left or b['text'] in texts_right: continue
        result.append({'left':a,'right':b,'cosine':float(scores[i,j])})
        seen_left.add(a['case_id']);seen_right.add(b['case_id']);texts_left.add(a['text']);texts_right.add(b['text'])
        if len(result)==limit:break
    return result


def build(base):
    load=lambda path:json.loads(path.read_bytes())
    ep=load(base/'embeddings/plan.json');data=load(base/'analysis/metrics.json')
    assert ep['status']=='complete' and load(base/'plan.json')['reviews_per_game']==0
    assert sha(base/'embeddings/embeddings.npz')==ep['embeddings']['sha256']
    cases={c['id']:c for c in ep['panel']['cases']};games={g['appid']:g for g in data['games']}
    apps=[g['appid'] for g in data['games']];ai={a:i for i,a in enumerate(apps)}
    reference=np.load(base/'analysis/original-space.npz',allow_pickle=False)['vectors'][0]
    selected={a for a,b,role in PAIRS}|{b for a,b,role in PAIRS}
    needed={r['document_id'] for app in selected for cid in games[app]['ordered_case_ids'] for mode in MODES for r in ep['mappings'][mode][cid]}
    raw=np.load(base/'embeddings/embeddings.npz',allow_pickle=False)
    lookup={str(key):unit(v) for key,v in zip(raw['document_ids'],raw['embeddings']) if str(key) in needed}
    banks={};passages={};passage_vectors={}
    def evidence(cid):
        c=cases[cid]
        return {'case_id':cid,'appid':c['appid'],'review_id':c['review_id'],'text':c['text'],
                'content_tokens':ep['mappings']['whole'][cid][0]['content_tokens'],
                'sections':ep['mappings']['sections'][cid]}
    for app in sorted(selected):
        ids=games[app]['ordered_case_ids']
        for mi,mode in enumerate(MODES):
            banks[app,mode]=np.stack([review_vector(np.stack([lookup[r['document_id']] for r in ep['mappings'][mode][cid]]),[r['content_tokens'] for r in ep['mappings'][mode][cid]]) for cid in ids])
            np.testing.assert_allclose(unit(banks[app,mode].mean(0)),reference[mi,ai[app]],atol=1e-12,rtol=0)
        passages[app]=[{**r,'case_id':cid,'review_id':cases[cid]['review_id']} for cid in ids for r in ep['mappings']['sections'][cid]]
        passage_vectors[app]=np.stack([lookup[r['document_id']] for r in passages[app]])
    def rank(anchor,other,profiles):
        scores=dot(profiles,profiles[ai[anchor]])
        order=sorted((a for a in apps if a!=anchor),key=lambda a:(-scores[ai[a]],a))
        return order.index(other)+1
    results=[]
    for a,b,role in PAIRS:
        ida,idb=games[a]['ordered_case_ids'],games[b]['ordered_case_ids']
        row={'a':a,'b':b,'title_a':games[a]['title'],'title_b':games[b]['title'],'role':role,
             'reviews_a':len(ida),'reviews_b':len(idb),'modes':{}}
        for mi,mode in enumerate(MODES):
            av,bv=banks[a,mode],banks[b,mode];pa,pb=unit(av.mean(0)),unit(bv.mean(0));score=float(dot(pa,pb))
            ea,eb=deletion_effects(av,pb),deletion_effects(bv,pa)
            review_scores=cross_cosines(av,bv)
            normalization=float(np.linalg.norm(av.mean(0))*np.linalg.norm(bv.mean(0)))
            np.testing.assert_allclose(review_scores.mean()/normalization,score,atol=1e-12,rtol=0)
            # Delete the five largest positive individual effects per side, selected post hoc.
            take=lambda effects:np.asarray([i for i in sorted(range(len(effects)),key=lambda i:(-effects[i],i)) if effects[i]>0][:5],dtype=int)
            da,db=take(ea),take(eb)
            aftera=unit(av.sum(0)-av[da].sum(0));afterb=unit(bv.sum(0)-bv[db].sum(0))
            updated=reference[mi].copy();updated[ai[a]]=aftera;updated[ai[b]]=afterb
            # Matched random removals benchmark targeted effects without replacing the source bank.
            seed=int.from_bytes(hashlib.sha256(f'45:review-deletion:{a}:{b}'.encode()).digest(),'big')
            rng=random.Random(seed);random_drops=[]
            for repeat in range(100):
                xa=rng.sample(range(len(av)),len(da));xb=rng.sample(range(len(bv)),len(db))
                random_drops.append(score-float(dot(unit(av.sum(0)-av[xa].sum(0)),unit(bv.sum(0)-bv[xb].sum(0)))))
            random_drops=np.asarray(random_drops)
            def influences(ids,effects,vectors,opponent):
                order=sorted(range(len(ids)),key=lambda i:(-effects[i],ids[i]))[:8]
                return [{**evidence(ids[i]),'cosine_drop_if_removed':float(effects[i]),'review_cosine_to_other_profile':float(dot(vectors[i],opponent))} for i in order]
            pair_reviews_a=[{'case_id':cid,'review_id':cases[cid]['review_id'],'text':cases[cid]['text']} for cid in ida]
            pair_reviews_b=[{'case_id':cid,'review_id':cases[cid]['review_id'],'text':cases[cid]['text']} for cid in idb]
            row['modes'][mode]={'cosine':score,'rank_b_for_a':rank(a,b,reference[mi]),'rank_a_for_b':rank(b,a,reference[mi]),
                'bootstrap_top5_b_for_a':data['neighbor_frequency']['5'][mode][ai[a]][str(b)],
                'review_pair_mean_cosine':float(review_scores.mean()),'review_pair_q10_q50_q90':np.quantile(review_scores,[.1,.5,.9]).tolist(),
                'largest_single_pair_fraction_of_unnormalized_sum':float(review_scores.max()/review_scores.sum()),
                'largest_single_review_deletion_drop':float(max(ea.max(),eb.max())),
                'influential_a':influences(ida,ea,av,pb),'influential_b':influences(idb,eb,bv,pa),
                'review_matches':distinct_pairs(review_scores,pair_reviews_a,pair_reviews_b),
                'targeted_deletion':{'case_ids_a':[ida[i] for i in da],'case_ids_b':[idb[i] for i in db],
                    'cosine':float(dot(aftera,afterb)),'cosine_drop':score-float(dot(aftera,afterb)),
                    'rank_b_for_a':rank(a,b,updated),'rank_a_for_b':rank(b,a,updated),
                    'random_100_drop_mean':float(random_drops.mean()),'random_100_drop_q10_q90':np.quantile(random_drops,[.1,.9]).tolist()},
                'source_tokens_a':{'median':float(np.median([evidence(cid)['content_tokens'] for cid in ida])), 'fraction_at_most_16':float(np.mean([evidence(cid)['content_tokens']<=16 for cid in ida]))},
                'source_tokens_b':{'median':float(np.median([evidence(cid)['content_tokens'] for cid in idb])), 'fraction_at_most_16':float(np.mean([evidence(cid)['content_tokens']<=16 for cid in idb]))}}
        left,right=method_attribution(banks[a,'whole'],banks[a,'sections'],banks[b,'whole'],banks[b,'sections'])
        row['method_delta']=row['modes']['sections']['cosine']-row['modes']['whole']['cosine']
        row['method_attribution_sums']={'a':float(left.sum()),'b':float(right.sum())}
        row['method_attribution']={}
        for side,ids,values in [('a',ida,left),('b',idb,right)]:
            app,other=(a,b) if side=='a' else (b,a)
            opponent=unit(banks[other,'whole'].mean(0))
            row['method_attribution'][side]=[{**evidence(ids[i]),'additive_cosine_delta':float(values[i]),
                'whole_cosine_to_other_whole_profile':float(dot(banks[app,'whole'][i],opponent)),
                'section_cosine_to_other_whole_profile':float(dot(banks[app,'sections'][i],opponent))} for i in sorted(range(len(ids)),key=lambda i:(-abs(values[i]),ids[i]))[:8]]
        s=cross_cosines(passage_vectors[a],passage_vectors[b])
        row['passage_matches']=distinct_pairs(s,passages[a],passages[b])
        ia=[i for i,r in enumerate(passages[a]) if r['content_tokens']>=24]
        ib=[i for i,r in enumerate(passages[b]) if r['content_tokens']>=24]
        row['longer_passage_matches']=distinct_pairs(s[np.ix_(ia,ib)],[passages[a][i] for i in ia],[passages[b][i] for i in ib]) if ia and ib else []
        row['longer_passage_minimum_content_tokens']=24
        row['passage_scope']='Highest cosine examples, greedily unique by review ID and exact passage text on each side; these maxima do not define the game score.'
        results.append(row);print('Evidence complete:',row['title_a'],'/',row['title_b'],flush=True)
    global_cosines=[cross_cosines(v,v)[np.triu_indices(len(apps),1)] for v in reference]
    result={'kind':'full_bank_review_relationship_evidence','pairs':results,
            'cohort_cosines':{mode:{'mean':float(v.mean()),'median':float(np.median(v)),'q10_q90':np.quantile(v,[.1,.9]).tolist()} for mode,v in zip(MODES,global_cosines)},
            'fraction_all_game_pairs_with_higher_section_cosine':float(np.mean(global_cosines[1]>global_cosines[0])),
            'scope':'Exploratory cases selected after inspecting full-bank rankings; controls are illustrative, not relevance labels. Profiles use all matched review IDs. Individual deletions renormalize the remaining source mean exactly. Targeted deletions select up to five reviews with the largest positive individual drops on each side, remove both sets jointly, and hold all other game profiles fixed. Random comparisons remove the same counts with matched seeds across modes. These are post-hoc sensitivity checks, not independent significance tests. Passage maxima are inspection aids and do not explain the mean by themselves. Method attribution is an exact symmetric accounting identity including normalization, not an intervention or independent causal contribution.',
            'inputs':{str(p):sha(p) for p in [base/'embeddings/plan.json',base/'embeddings/embeddings.npz',base/'analysis/original-space.npz',base/'analysis/metrics.json']},
            'implementation_sha256':sha(Path(__file__))}
    save(base/'analysis/relationship-evidence.json',result);render(base,result);return result


def render(base,data):
    esc=lambda x:html.escape(str(x),quote=True)
    def table(headers,rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
    def source(row):
        text='<strong>'+esc(row['case_id'])+'</strong><div class="source">'+esc(row['text'])+'</div>'
        if 'whole_cosine_to_other_whole_profile' in row:
            text+=f'<p class="small">This review against the fixed other game’s whole-review profile: whole {row["whole_cosine_to_other_whole_profile"]:.3f} → reconstructed sections {row["section_cosine_to_other_whole_profile"]:.3f}.</p>'
        if 'sections' in row:
            text+='<details><summary>Sections ('+str(len(row['sections']))+')</summary>'+''.join('<div class="source section">'+esc(r['text'])+'</div>' for r in row['sections'])+'</details>'
        return text
    body='<h1>Reviews behind the relationships</h1><p>All stored reviews for the bounded 63-game cohort. No new embeddings or segmentation. Whole reviews and section reconstructions use exactly the same source IDs.</p><p><a href="index.html">Map</a> · <a href="comparison.html">Pilot comparison</a> · <a href="../analysis/relationship-evidence.json">Complete evidence JSON</a></p><p class="notice">A closest passage is an example, not an explanation of a pooled game score. Start with exact review-deletion effects and inspect multiple sources. Positive deletion drops indicate a review supports the pair’s cosine; they do not measure semantic relevance.</p>'
    body+='<h2>Cohort-wide context</h2><p>Section pooling raises cosine for '+f'{100*data["fraction_all_game_pairs_with_higher_section_cosine"]:.1f}%'+ ' of all 1,953 game pairs. Higher absolute cosine alone does not establish a better relationship. The section profiles are more concentrated across this cohort.</p>'
    body+=table(['Method','Mean game cosine','Median','10th–90th percentile'],[[esc(mode),f'{r["mean"]:.4f}',f'{r["median"]:.4f}',f'{r["q10_q90"][0]:.4f}–{r["q10_q90"][1]:.4f}'] for mode,r in data['cohort_cosines'].items()])
    body+='<p>Jump to: '+ ' · '.join('<a href="#pair-'+str(p['a'])+'-'+str(p['b'])+'">'+esc(p['title_a'])+' / '+esc(p['title_b'])+'</a>' for p in data['pairs'])+'</p>'
    for pair in data['pairs']:
        key=f'{pair["a"]}-{pair["b"]}'
        body+='<section id="pair-'+key+'"><h2>'+esc(pair['title_a'])+' / '+esc(pair['title_b'])+'</h2><p>'+esc(pair['role'])+f' · {pair["reviews_a"]} / {pair["reviews_b"]} sources · <a href="index.html#game-{pair["a"]}">Map anchor</a></p>'
        body+=table(['Method','Game cosine','Rank B for A / A for B','B in A’s top five across bootstraps','Largest one-review deletion drop','After targeted deletion: cosine / rank B for A','Targeted drop / random mean (10th–90th percentile)'],[
            [esc(mode),f'{r["cosine"]:.4f}',f'{r["rank_b_for_a"]} / {r["rank_a_for_b"]}',f'{100*r["bootstrap_top5_b_for_a"]:.1f}%',f'{r["largest_single_review_deletion_drop"]:.5f}',
             f'{r["targeted_deletion"]["cosine"]:.4f} / {r["targeted_deletion"]["rank_b_for_a"]}',
             f'{r["targeted_deletion"]["cosine_drop"]:.5f} / {r["targeted_deletion"]["random_100_drop_mean"]:.5f} ({r["targeted_deletion"]["random_100_drop_q10_q90"][0]:.5f}–{r["targeted_deletion"]["random_100_drop_q10_q90"][1]:.5f})'] for mode,r in pair['modes'].items()])
        body+='<p>Targeted deletion removes up to five influential reviews from each game, selected after seeing the result; all other candidate profiles stay fixed. It is a sensitivity check. Random deletions use the same source counts. Exact deleted IDs and pair distributions are in the JSON.</p>'
        for mode,r in pair['modes'].items():
            body+='<details><summary>Reviews supporting the '+esc(mode)+' relationship</summary><p>Top eight per side by exact cosine drop when that review alone is removed. Full original text and section boundaries are retained.</p><div class="cols">'
            for side,title in [('a',pair['title_a']),('b',pair['title_b'])]:
                body+='<div><h3>'+esc(title)+'</h3>'+''.join('<details><summary>'+esc(v['case_id'])+f' · drop {v["cosine_drop_if_removed"]:.5f} · {v["content_tokens"]} tokens</summary>'+source(v)+'</details>' for v in r['influential_'+side])+'</div>'
            body+='</div></details>'
        body+='<details><summary>Reviews accounting for the section-minus-whole change ('+f'{pair["method_delta"]:+.5f}'+')</summary><p>Largest absolute terms of an exact symmetric decomposition, including normalization. These terms sum over all reviews on both sides to the observed cosine change; displayed examples are a subset. They are accounting terms, not independent deletion effects.</p><div class="cols">'
        for side,title in [('a',pair['title_a']),('b',pair['title_b'])]:
            body+='<div><h3>'+esc(title)+'</h3>'+''.join('<details><summary>'+esc(v['case_id'])+f' · delta {v["additive_cosine_delta"]:+.6f}</summary>'+source(v)+'</details>' for v in pair['method_attribution'][side])+'</div>'
        body+='</div></details><details><summary>Closest passages, including tiny fragments</summary><p>'+esc(pair['passage_scope'])+'</p>'
        body+=table(['Cosine',esc(pair['title_a']),esc(pair['title_b'])],[[f'{r["cosine"]:.4f}',source(r['left']),source(r['right'])] for r in pair['passage_matches']])+'</details>'
        body+='<details open><summary>Longer passage matches (at least 24 content tokens on each side)</summary><p>The same ranking and distinct-source policy with a length-only display filter. Longer text is not automatically more informative. Game profiles are unchanged.</p>'
        body+=table(['Cosine',esc(pair['title_a']),esc(pair['title_b'])],[[f'{r["cosine"]:.4f}',source(r['left']),source(r['right'])] for r in pair['longer_passage_matches']])+'</details></section>'
    body+='<p>'+esc(data['scope'])+'</p>'
    out=base/'report';out.mkdir(exist_ok=True)
    (out/'evidence.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review evidence for game relationships</title><style>'+(ROOT/'bounded_map.css').read_text()+'</style><main>'+body+'</main></html>')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True)
    build(p.parse_args().base.resolve())
