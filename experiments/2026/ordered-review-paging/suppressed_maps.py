#!/usr/bin/env python3
"""Matched original-space and multi-seed maps for old/new page constructions."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import warnings

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
os.environ.setdefault('NUMBA_CACHE_DIR',str(REPO/'12_plotly-map/.numba-cache'));os.environ.setdefault('NUMBA_NUM_THREADS','1')
sys.path.insert(0,str(REPO/'12_plotly-map'))
from prepare_bounded_map import save,sha
from bounded_map_math import unit,cosine_distance,euclidean_distance,neighbors,overlap
from paging_math import page_weights
from suppressed_pages import load,CORRECTIONS,DEFAULT_OUTPUT
import numpy as np

LABELS={'whole_equal':'Whole reviews · equal review mean','sections_equal':'Unpaged sections · equal review mean',
        'snippet_token_mean':'Unpaged sections · token mean','snippet_review_mass':'Unpaged sections · review input mass'}
ARM_LABELS={'pca1':'Original PCA order','shuffle-0':'Shuffle 0','shuffle-1':'Shuffle 1','shuffle-2':'Shuffle 2',
            'length_full':'Length projection → PCA','length_regression':'Length regression → PCA','leace_bins':'LEACE bins → PCA'}
for arm,label in ARM_LABELS.items():
    LABELS[arm+'/tokens']=label+' · token mean'
    LABELS[arm+'/review_mass_approx']=label+' · approximate review mass'


def analyze(output):
    p=load(output/'plan.json');ep=load(output/'embeddings/plan.json');old=Path(p['previous_paging'])
    if ep['status']!='complete':raise ValueError('New page embeddings incomplete')
    for path,digest in {**p['upstream_pins'],**ep['upstream_pins']}.items():
        if sha(path)!=digest:raise ValueError('Pinned source changed: '+path)
    if sha(output/'embeddings/embeddings.npz')!=ep['embeddings']['sha256']:raise ValueError('Page vector cache changed')
    prior=np.load(old/'analysis/profiles.npz',allow_pickle=False);apps=list(map(int,prior['appids']));methods=list(prior['methods']);vectors=list(prior['vectors'])
    if apps!=[g['appid'] for g in p['games']]:raise ValueError('Game order differs')
    raw=np.load(output/'embeddings/embeddings.npz',allow_pickle=False);lookup={str(key):unit(v) for key,v in zip(raw['document_ids'],raw['embeddings'])}
    for method in CORRECTIONS:
        for field in ['tokens','review_mass_approx']:
            values=[]
            for g in p['games']:
                rows=[r for r in p['snippets'] if r['case_id'] in set(g['ordered_case_ids'])];pages=g['arms'][method]['pages']
                weights=np.asarray(page_weights(rows,pages)[field]);v=np.stack([lookup[pg['document_id']] for pg in pages])
                values.append(unit(np.einsum('n,nd->d',weights/weights.sum(),v,optimize=False)))
            methods.append(method+'/'+field);vectors.append(np.stack(values))
    vectors=np.asarray(vectors);out=output/'analysis';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'profiles.npz',appids=np.asarray(apps),methods=np.asarray(methods),vectors=vectors)
    baseline=load(Path(p['source_base'])/'analysis/metrics.json');games=baseline['games'];settings=baseline['umap_settings'];seeds=baseline['umap_seeds']
    rankings={};distances={};comparisons=[];frames=[];summaries=[]
    for mi,method in enumerate(methods):
        d=cosine_distance(vectors[mi]);distances[method]=d
        rankings[method]={'neighbors':{str(k):neighbors(d,apps,k) for k in [5,10]},'cosines':(1-d).tolist()}
        held=[i for i,a in enumerate(apps) if a in load(Path(p['correction_base'])/'plan.json')['splits']['evaluation']]
        rankings[method]['evaluation_only_top5']=neighbors(d[np.ix_(held,held)],[apps[i] for i in held],5)
    for correction in CORRECTIONS:
        for field in ['tokens','review_mass_approx']:
            a=correction+'/'+field
            for arm in ['pca1','shuffle-0','shuffle-1','shuffle-2']:
                b=arm+'/'+field
                comparisons.append({'new':a,'reference':b,'top5_overlap':float(np.mean(overlap(rankings[a]['neighbors']['5'],rankings[b]['neighbors']['5']))),
                                    'top10_overlap':float(np.mean(overlap(rankings[a]['neighbors']['10'],rankings[b]['neighbors']['10']))),
                                    'mean_same_game_profile_cosine':float(np.einsum('id,id->i',unit(vectors[methods.index(a)]),unit(vectors[methods.index(b)]),optimize=False).mean())})
    import umap
    from sklearn.manifold import trustworthiness
    runtime={n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn','umap-learn','numba','plotly']}
    source_fingerprint=hashlib.sha256(vectors.tobytes()+json.dumps(settings,sort_keys=True).encode()+json.dumps(runtime,sort_keys=True).encode()+Path(__file__).read_bytes()).hexdigest()
    cache=out/'projection-cache';cache.mkdir(exist_ok=True);maps=output/'maps';maps.mkdir(exist_ok=True)
    for mi,method in enumerate(methods):
        selected=[]
        for seed in seeds:
            key=method.replace('/','--')+f'--seed-{seed}';path=cache/(key+'.json')
            if path.exists():
                entry=load(path)
                if entry['source_fingerprint']!=source_fingerprint:raise ValueError('Projection cache identity differs')
                coordinates=np.asarray(entry['coordinates'],float)
            else:
                with warnings.catch_warnings(record=True) as notices:
                    coordinates=umap.UMAP(**settings,random_state=seed,transform_seed=seed).fit_transform(distances[method].copy())
                save(path,{'source_fingerprint':source_fingerprint,'coordinates':coordinates.tolist(),'warnings':[str(w.message) for w in notices]})
            if coordinates.shape!=(len(apps),2) or not np.isfinite(coordinates).all():raise ValueError('Invalid projection')
            md=euclidean_distance(coordinates);metrics={};n={}
            for k in [5,10]:
                key_k=str(k);n[key_k]=neighbors(md,apps,k);preserved=overlap(rankings[method]['neighbors'][key_k],n[key_k])
                metrics[key_k]={'preservation':float(np.mean(preserved)),'per_game':preserved,
                    'trustworthiness':float(trustworthiness(distances[method],coordinates,n_neighbors=k,metric='precomputed'))}
            frame={'method':method,'seed':seed,'coordinates':coordinates.tolist(),'neighbors':n,'metrics':metrics}
            frames.append(frame);selected.append(frame)
            save(maps/(key+'.json'),{'xs':coordinates[:,0].tolist(),'ys':coordinates[:,1].tolist(),'appids':apps})
        summaries.append({'method':method,'top5_preserved_mean':float(np.mean([f['metrics']['5']['preservation'] for f in selected])),
            'top5_preserved_range':[min(f['metrics']['5']['preservation'] for f in selected),max(f['metrics']['5']['preservation'] for f in selected)],
            'top10_preserved_mean':float(np.mean([f['metrics']['10']['preservation'] for f in selected])),
            'between_seed_top5_overlap':float(np.mean([overlap(a['neighbors']['5'],b['neighbors']['5']) for i,a in enumerate(selected) for b in selected[i+1:]]))})
        print('Mapped',method,'at five seeds',flush=True)
    ordering={}
    previous=load(old/'plan.json')
    for arm in list(previous['games'][0]['arms'])+CORRECTIONS:
        records=[g['arms'][arm] for g in (p['games'] if arm in CORRECTIONS else previous['games'])]
        coherence=[g['coherence_original' if arm in CORRECTIONS else 'coherence']['page_mean'] for g in records]
        rho=[abs(g['ordering']['spearman_score_vs_token_length']) for g in records if 'spearman_score_vs_token_length' in g['ordering'] and g['ordering']['spearman_score_vs_token_length'] is not None]
        ordering[arm]={'pages':sum(len(g['pages']) for g in records),'mean_game_original_space_page_coherence':float(np.mean([v for v in coherence if v is not None])),
                       'median_absolute_order_length_spearman':float(np.median(rho)) if rho else None,
                       'oversize_pages':sum(pg['oversize'] for g in records for pg in g['pages'])}
    result={'kind':'suppressed_order_paging_maps','games':games,'methods':methods,'labels':LABELS,'source_reviews':p['source_reviews'],'source_snippets':p['source_snippets'],
        'rankings':rankings,'comparisons':comparisons,'ordering':ordering,'frames':frames,'map_summaries':summaries,'umap_settings':settings,'umap_seeds':seeds,
        'source_fingerprint':source_fingerprint,'runtime':runtime,'correction_evaluation_games':load(Path(p['correction_base'])/'plan.json')['splits']['evaluation'],
        'scope':p['scope']+' Maps use exact cosine distances without PCA, the prior UMAP settings and seeds. Coordinates are independent; evaluate neighbor retention and recurrence, not coordinate displacement. No source-resampling map panels are created: mixed pages cannot be review-bootstrapped without new encoding.',
        'inputs':{str(f):sha(f) for f in [output/'plan.json',output/'embeddings/plan.json',output/'embeddings/embeddings.npz',out/'profiles.npz']}}
    save(out/'results.json',result);render(output,p,result);return result


def render(output,p,result):
    import html
    from plotly.offline import get_plotlyjs
    esc=lambda value:html.escape(str(value),quote=True)
    def table(headers,rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
    report=output/'report';report.mkdir(exist_ok=True)
    body='<h1>Length-suppressed ordering → original-text pages → maps</h1><p>'+f'{p["source_reviews"]:,} matched reviews · {p["source_snippets"]:,} snippets · 63 games · 512-token soft page target · 18 profiles · 5 map seeds'+'</p><p class="notice">Suppression chooses page order only. Page text is unchanged and fresh page vectors are not length-corrected. Source membership and weighting are matched with the previous PCA/shuffled pages. Inspect original-space neighbors before maps; coordinates do not share axes.</p><p><a href="../analysis/results.json">All metrics</a> · <a href="../plan.json">Frozen orders and pages</a> · <a href="verification.json">Verification</a> · <a href="pages.html">Inspect page contents</a></p>'
    body+='<div class="controls"><label>Game <select id="anchor"></select></label><label>Left profile <select id="left"></select></label><label>Right profile <select id="right"></select></label><label>Seed <select id="seed"></select></label><label>Neighbors <select id="k"></select></label><p id="detail"></p></div><div id="original" class="cols"></div><div class="cols"><div id="map-left" class="plot"></div><div id="map-right" class="plot"></div></div><div id="map-metrics" class="cols"></div><div id="mapped" class="cols"></div>'
    body+='<h2>Original-space comparison with previous page profiles</h2><p>Agreement is not a relevance score. Token pooling is primary; approximate review-mass pooling remains a separate sensitivity.</p>'
    body+=table(['New order/profile','Previous profile','Top-five overlap','Top-ten overlap','Same-game profile cosine'],[[esc(result['labels'][r['new']]),esc(result['labels'][r['reference']]),f'{100*r["top5_overlap"]:.1f}%',f'{100*r["top10_overlap"]:.1f}%',f'{r["mean_same_game_profile_cosine"]:.4f}'] for r in result['comparisons']])
    body+='<h2>Ordering diagnostics</h2><p>Coherence is measured in the same original snippet space across all orders. It remains an in-sample descriptive metric. The plan also saves old/new orders scored within each correction’s geometry.</p>'
    body+=table(['Order','Pages','Oversize singleton pages','Original-space page coherence','Median |order/length correlation|'],[[esc(ARM_LABELS[arm]),r['pages'],r['oversize_pages'],f'{r["mean_game_original_space_page_coherence"]:.4f}','—' if r['median_absolute_order_length_spearman'] is None else f'{r["median_absolute_order_length_spearman"]:.3f}'] for arm,r in result['ordering'].items()])
    body+='<h2>Map retention and stability across five seeds</h2><p>Preservation compares each map with its own original-space neighbors. Neither preservation nor trustworthiness measures semantic correctness.</p>'
    body+=table(['Profile','Top five retained','Seed range','Top ten retained','Between-seed top-five overlap'],[[esc(result['labels'][r['method']]),f'{100*r["top5_preserved_mean"]:.1f}%',f'{100*r["top5_preserved_range"][0]:.1f}–{100*r["top5_preserved_range"][1]:.1f}%',f'{100*r["top10_preserved_mean"]:.1f}%',f'{100*r["between_seed_top5_overlap"]:.1f}%'] for r in result['map_summaries']])
    body+='<details><summary>Correction evaluation games: original-space rankings restricted to held-out candidates</summary>'
    names={g['appid']:g['title'] for g in result['games']}
    for i,app in enumerate(result['correction_evaluation_games']):
        body+='<details><summary>'+esc(names[app])+'</summary>'+table(['Profile','Top five, held-out candidates'],[[esc(result['labels'][m]),'<ol>'+''.join('<li>'+esc(names[a])+'</li>' for a in result['rankings'][m]['evaluation_only_top5'][i])+'</ol>'] for m in result['methods']])+'</details>'
    body+='</details><p>'+esc(result['scope'])+'</p>'
    payload=json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    css=(REPO/'12_plotly-map/bounded_map.css').read_text()
    (report/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Suppressed-order paging maps</title><style>'+css+'</style><main>'+body+'</main><script>'+get_plotlyjs()+'</script><script type="application/json" id="map-data">'+payload+'</script><script id="map-viewer">'+(ROOT/'suppressed_map_viewer.js').read_text()+'</script></html>')
    previous=load(Path(p['previous_paging'])/'plan.json');snippets={r['id']:r for r in p['snippets']};page_body='<h1>Pages grouped with length-suppressed embeddings</h1><p><a href="index.html">Back to maps</a>. All original characters and source IDs remain matched. First/middle/last pages are shown; all pages are in the plan.</p>'
    for gi,g in enumerate(p['games']):
        page_body+='<details id="game-'+str(g['appid'])+'"><summary>'+esc(g['title'])+'</summary>'
        arms={'original_pca':previous['games'][gi]['arms']['pca1'],**g['arms']}
        for arm,r in arms.items():
            pages=r['pages'];page_body+='<details><summary>'+esc(arm)+f' · {len(pages)} pages</summary>'
            for pi in dict.fromkeys([0,len(pages)//2,len(pages)-1]):
                page=pages[pi];page_body+=f'<details><summary>Page {pi+1} · {page["source_tokens"]} source tokens</summary>'
                for key in page['snippet_ids']:
                    s=snippets[key];page_body+='<p class="small">'+esc(key)+f' · {s["start"]}–{s["end"]}</p><div class="source">'+esc(s['text'])+'</div>'
                page_body+='</details>'
            page_body+='</details>'
        page_body+='</details>'
    (report/'pages.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Suppressed-order page evidence</title><style>'+css+'</style><main>'+page_body+'</main></html>')
    save(report/'manifest.json',{'inputs':result['inputs'],'implementation':p['implementation_sha256'],
        'files':{name:sha(report/name) for name in ['index.html','pages.html']},'scope':'Offline bundled Plotly runtime; no browser visual QA claimed.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args();analyze(a.output.resolve())
