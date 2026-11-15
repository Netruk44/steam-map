#!/usr/bin/env python3
"""Summarize completed page-order effects against between-shuffle packing variation."""
import argparse
import html
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from run import ROOT,load,sha,save
from paging_math import unit


PAIRS=[(1472660,832720),(413150,526870),(3240220,730),(1366540,1472660),
       (1472660,1856030),(413150,1432860),(526870,427520)]


def compare(output):
    verified=load(output/'report/verification.json');manifest=output/'report/manifest.json'
    assert verified['status']=='verified' and verified['manifest_sha256']==sha(manifest)
    pinned=load(manifest)
    for path,digest in pinned['inputs'].items():assert sha(path)==digest,path
    for name,digest in pinned['files'].items():assert sha(output/('report' if name=='index.html' else 'analysis')/name)==digest,name
    data=load(output/'analysis/results.json');plan=load(output/'plan.json');z=np.load(output/'analysis/profiles.npz',allow_pickle=False)
    methods=list(z['methods']);apps=list(map(int,z['appids']));profiles=unit(z['vectors']);index={a:i for i,a in enumerate(apps)}
    def metrics(a,b):
        ra,rb=data['methods'][a],data['methods'][b]
        by_game=[len(set(x)&set(y))/5 for x,y in zip(ra['top5'],rb['top5'])]
        return {'a':a,'b':b,'top5_overlap':float(np.mean(by_game)),
                'top10_overlap':float(np.mean([len(set(x)&set(y))/10 for x,y in zip(ra['top10'],rb['top10'])])),
                'top1_changed':float(np.mean([x[0]!=y[0] for x,y in zip(ra['top5'],rb['top5'])])),
                'per_game_top5_overlap':by_game,
                'mean_same_game_profile_cosine':float(np.einsum('id,id->i',profiles[methods.index(a)],profiles[methods.index(b)],optimize=False).mean())}
    pools={}
    for weight,control in [('tokens','snippet_token_mean'),('review_mass_approx','snippet_review_mass')]:
        shuffled=[f'shuffle-{s}/'+weight for s in range(3)]
        ordered=[metrics('pca1/'+weight,key) for key in shuffled]
        between=[metrics(a,b) for a,b in combinations(shuffled,2)]
        pools[weight]={'ordered_vs_shuffle':ordered,'between_shuffles':between,
                       'mean_ordered_vs_shuffle_top5_overlap':float(np.mean([r['top5_overlap'] for r in ordered])),
                       'mean_between_shuffle_top5_overlap':float(np.mean([r['top5_overlap'] for r in between])),
                       'vs_weight_matched_unpaged':[metrics(key,control) for key in ['pca1/'+weight]+shuffled]}
    cosines={}
    for i,name in enumerate(methods):
        allpairs=np.einsum('id,jd->ij',profiles[i],profiles[i],optimize=False)[np.triu_indices(len(apps),1)]
        cosines[name]={'mean_off_diagonal':float(allpairs.mean()),'std_off_diagonal':float(allpairs.std())}
    pairs=[]
    for a,b in PAIRS:
        record={'a':a,'b':b,'methods':{}}
        for name in methods:
            scores=data['methods'][name]['cosines']
            def rank(anchor,other):
                order=sorted((app for app in apps if app!=anchor),key=lambda app:(-scores[index[anchor]][index[app]],app))
                return order.index(other)+1
            record['methods'][name]={'rank_b_for_a':rank(a,b),'rank_a_for_b':rank(b,a),'cosine':scores[index[a]][index[b]]}
        pairs.append(record)
    result={'kind':'ordered_vs_random_packing_summary','pools':pools,'cohort_cosines':cosines,'pairs':pairs,
            'scope':'Descriptive comparison on one frozen 50-review bank across 63 games. Three shuffle seeds provide packing controls, not independent review samples or a significance test. Greater agreement with unpaged or whole-review profiles is not semantic accuracy. Token and approximate review-mass weights answer different questions. No embeddings, source changes or map fits.',
            'inputs':{str(path):sha(path) for path in [output/'analysis/results.json',output/'analysis/profiles.npz',output/'plan.json',output/'report/manifest.json',output/'report/verification.json']},
            'implementation_sha256':sha(Path(__file__))}
    save(output/'analysis/packing-comparison.json',result)
    esc=lambda s:html.escape(str(s),quote=True)
    pct=lambda x:f'{100*x:.1f}%'
    def table(headers,rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
    body='<h1>What did ordering change?</h1><p>Completed and verified: 63 games, 3,137 reviews, 8,880 snippets and 2,713 distinct page inputs. <a href="index.html">Detailed rankings and page examples</a> · <a href="../analysis/packing-comparison.json">Comparison JSON</a> · <a href="verification.json">Source experiment verification</a></p>'
    body+='<p class="notice">PCA ordering changes profiles more than switching shuffle seeds does. Whether those changes improve relevance needs the actual cases. Paging itself makes several previously inspected neighborhoods more coherent, under both ordered and shuffled packing. A preference for PCA ordering is not established.</p>'
    body+=table(['Pooling','PCA/shuffle top-five overlap','Between-shuffle top-five overlap'],[[esc(weight),pct(v['mean_ordered_vs_shuffle_top5_overlap']),pct(v['mean_between_shuffle_top5_overlap'])] for weight,v in pools.items()])
    body+='<h2>Compare with matching unpaged weights</h2><p>These are geometric agreement measures, not relevance scores. Keeping token mass fixed isolates joint page encoding from switching whose reviews receive more weight.</p>'
    body+=table(['Pooling','Page order','Top-five overlap with unpaged control','Mean same-game profile cosine'],[[esc(weight),esc(row['a']),pct(row['top5_overlap']),f'{row["mean_same_game_profile_cosine"]:.4f}'] for weight,v in pools.items() for row in v['vs_weight_matched_unpaged']])
    body+='<h2>Original-space neighborhood examples</h2><p>These are the same selected bank as v1, not the full-review v2 bank. Compare within this table before drawing conclusions about ordering.</p>'
    names={g['appid']:g['title'] for g in data['games']}
    selected=['whole_equal','snippet_token_mean','pca1/tokens','shuffle-0/tokens','shuffle-1/tokens','shuffle-2/tokens']
    for app in [1472660,832720,413150,526870,427520,1366540,3240220,240]:
        i=index[app];body+='<details open><summary>'+esc(names[app])+'</summary>'
        body+=table(['Profile','Top five'],[[esc(name),'<ol>'+''.join('<li>'+esc(names[a])+'</li>' for a in data['methods'][name]['top5'][i])+'</ol>'] for name in selected])
        body+='<p><a href="index.html#game-'+str(app)+'">Inspect source pages and other pooling controls</a></p></details>'
    body+='<h2>Previously inspected game pairs</h2><p>Cells give B’s rank for A / A’s rank for B. A low rank can reflect shared review subjects rather than shared mechanics.</p>'
    body+=table(['A / B']+[esc(n) for n in selected],[[esc(names[p['a']])+' / '+esc(names[p['b']])]+[f'{p["methods"][name]["rank_b_for_a"]} / {p["methods"][name]["rank_a_for_b"]}' for name in selected] for p in pairs])
    body+='<h2>Absolute cosine background</h2><p>Mean cosine across all 1,953 unordered pairs. Smaller or larger values do not themselves establish semantic quality.</p>'
    body+=table(['Profile','Mean pair cosine','Standard deviation'],[[esc(name),f'{r["mean_off_diagonal"]:.4f}',f'{r["std_off_diagonal"]:.4f}'] for name,r in cosines.items()])
    body+='<p>'+esc(result['scope'])+'</p>'
    report=output/'report/packing-comparison.html'
    report.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ordered paging comparison</title><style>'+(ROOT.parent/'12_plotly-map/bounded_map.css').read_text()+'</style><main>'+body+'</main></html>')
    save(output/'report/packing-comparison-manifest.json',{'inputs':result['inputs'],'implementation_sha256':sha(Path(__file__)),
        'files':{'packing-comparison.html':sha(report),'packing-comparison.json':sha(output/'analysis/packing-comparison.json')},'scope':'Supplement to the unchanged verified experiment report.'})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/ordered-pages-v1');a=p.parse_args();r=compare(a.output.resolve());print(json.dumps({k:{n:v[n] for n in ['mean_ordered_vs_shuffle_top5_overlap','mean_between_shuffle_top5_overlap']} for k,v in r['pools'].items()},indent=2))
