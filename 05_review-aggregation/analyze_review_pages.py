#!/usr/bin/env python3
"""Verify, cache and compare seeded review pages with matched individual reviews."""

import argparse
import contextlib
import hashlib
import html
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

import cluster_length_analysis as lengths
from cluster_stability import adjusted_rand, seed_for, summarize
import clustering
import neighbors
import pool
import review_pages
import sqlite_helpers
from run import ROOT, positive_int, sha256_file, utc_now, write_json, write_manifest


BASELINE = 'Individual reviews'


def unit_analysis(vectors, units, appid, variant, args, output):
    vectors = neighbors.unit_vectors(vectors)
    token_counts = np.asarray([item['review_text_token_count'] for item in units],dtype=float)
    if token_counts.sum() <= 0:
        raise ValueError('Page comparison requires positive total source-text token weight')
    characters = np.asarray([item['characters'] for item in units],dtype=float)
    counts = np.asarray([item['review_count'] for item in units],dtype=float)
    distances = np.clip(squareform(pdist(vectors,'cosine')),0,2)
    nearest = []
    for index,row in enumerate(distances):
        order = np.lexsort((np.arange(len(units)),row))
        nearest.append([int(other) for other in order if other!=index][:3])
    results,_ = clustering.cluster_grid(vectors,args.clusters,min_reviews=1,min_cluster_size=3,
        min_silhouette=.05,backend='spherical-kmeans',seeds=range(args.restarts),max_iterations=200)
    metrics = {'unit_count':len(units),'review_text_tokens':lengths.quantiles(token_counts),
        'source_characters':lengths.quantiles(characters),'source_reviews_per_unit':lengths.quantiles(counts),
        'single_review_unit_fraction':float(np.mean(counts==1)),
        'pairwise_cosine':lengths.quantiles(1-distances[np.triu_indices(len(units),1)]),
        'mean_resultant_length':float(np.linalg.norm(vectors.mean(axis=0))),'cuts':{}}
    assignments,cut_evidence = {},{}
    for k,result in results.items():
        key = str(k)
        if not result['proposal_available']:
            metrics['cuts'][key] = {'available':False,'fallback_reason':result['fallback_reason']}
            continue
        labels = result['proposed_labels']
        assignments[key] = labels
        seed = int.from_bytes(hashlib.sha256(f'42:{appid}:{k}'.encode()).digest()[:8],'big')
        stats = {'available':True,'retained':result['fallback_reason'] is None,
            'fallback_reason':result['fallback_reason'],'silhouette':result['silhouette'],
            'counts':np.bincount(labels).tolist(),'optimization':result['optimization'],
            'log_tokens':lengths.association(np.log1p(token_counts),labels),
            'log_characters':lengths.association(np.log1p(characters),labels),
            'log_review_count':lengths.association(np.log1p(counts),labels),
            'token_length_cv':lengths.length_classifier(token_counts,labels,seed),
            'character_length_cv':lengths.length_classifier(characters,labels,seed)}
        refits,subsamples,trial_records = [],[],[]
        cache = {'unit_indices':np.arange(len(labels),dtype=np.int64),'proposed_labels':labels}
        for kind,number in (('refit',args.refits),('subsample',args.subsamples)):
            for repeat in range(number):
                trial_seed = seed_for(args.seed,appid,k,kind,repeat)
                indices = (np.sort(np.random.default_rng(trial_seed).choice(len(labels),max(k,int(.8*len(labels))),replace=False))
                    if kind=='subsample' else np.arange(len(labels)))
                start = seed_for(args.seed,appid,k,kind+'-fit',repeat)
                predicted,optimization,_ = clustering.spherical_kmeans(vectors[indices],k,
                    range(start,start+args.restarts),200,1-distances[np.ix_(indices,indices)])
                trial = {'kind':kind,'repeat':repeat,'seed':trial_seed,'optimization':optimization,
                    'status':'no_converged_restart' if predicted is None else 'complete','unit_count':len(indices)}
                if predicted is not None:
                    trial['ari'] = adjusted_rand(labels[indices],predicted)
                    (refits if kind=='refit' else subsamples).append(trial['ari'])
                    full = np.full(len(labels),-1,dtype=np.int64);full[indices] = predicted
                    cache[f'{kind}_{repeat}'] = full
                trial_records.append(trial)
        stats['reliability'] = {'independent_refit':summarize(refits),'subsample':summarize(subsamples),'trials':trial_records}
        filename = f'assignments/{variant}-{appid}-k{k}.npz'
        np.savez(output/filename,**cache)
        stats['assignments'] = {'file':filename,'file_sha256':sha256_file(output/filename)}
        means = np.asarray([vectors[labels==group].mean(axis=0) for group in range(k)])
        scores = np.einsum('ij,kj->ik',vectors,neighbors.unit_vectors(means),optimize=False)
        margins = clustering.assignment_margins(vectors,labels)
        evidence = []
        for group in range(k):
            members = np.flatnonzero(labels==group)
            source_tokens = {}
            for index in members:
                unit = units[index]
                spans = unit.get('spans',[{'review_id':unit['review_ids'][0],'text_token_count':unit['review_text_token_count']}])
                for span in spans:
                    rid = span['review_id']
                    source_tokens[rid] = source_tokens.get(rid,0)+span['text_token_count']
            source_total = sum(source_tokens.values())
            top_sources = sorted(source_tokens.items(),key=lambda item:(-item[1],item[0]))
            central = members[np.lexsort((members,-scores[members,group]))[:2]]
            selected = {}
            def add(index,role):selected.setdefault(int(index),[]).append(role)
            for index in central:add(index,'central')
            add(members[np.argmin(scores[members,group])],'boundary')
            if margins is not None:add(members[np.argmin(margins[members])],'low margin')
            random = np.random.default_rng(seed_for(42,appid,k,variant,group)).choice(members,min(2,len(members)),replace=False)
            for index in random:add(index,'random')
            if len(members)<=6:
                for index in members:add(index,'all members of small cluster')
            evidence.append({'cluster':group,'count':len(members),'share':float(len(members)/len(labels)),
                'text_token_share':float(token_counts[members].sum()/token_counts.sum()),
                'unique_source_reviews':len(source_tokens),
                'largest_source_token_share':top_sources[0][1]/source_total if source_total else None,
                'top_sources':[{'review_id':rid,'text_tokens':weight} for rid,weight in top_sources[:5]],
                'review_text_tokens':lengths.quantiles(token_counts[members]),
                'source_reviews_per_unit':lengths.quantiles(counts[members]),
                'examples':[{'unit_index':index,'roles':roles,'centroid_cosine':float(scores[index,group]),
                    'nearest_units':nearest[index]} for index,roles in selected.items()]})
        cut_evidence[key] = {'clusters':evidence,'assignments':labels.tolist()}
        metrics['cuts'][key] = stats
    return metrics,{'units':units,'cuts':cut_evidence,'nearest_units':nearest},assignments


def game_comparisons(appids, methods):
    rankings = {name:neighbors.exact_neighbors(appids,values,appids.tolist()) for name,values in methods.items()}
    comparisons = []
    for left,right in itertools.combinations(methods,2):
        rows = []
        for index,appid in enumerate(appids.tolist()):
            rows.append({'appid':appid,'cosine':float(neighbors.cosine_scores(methods[left][index:index+1],methods[right][index])[0]),
                'top3':neighbors.compare_rankings(rankings[left][appid],rankings[right][appid],min(3,len(appids)-1))})
        comparisons.append({'reference':left,'candidate':right,'games':rows,
            'cosine':summarize([row['cosine'] for row in rows]),
            'mean_top3_overlap':float(np.mean([row['top3']['overlap_fraction'] for row in rows]))})
    return {'candidate_count':len(appids),'scope':'Only the frozen panel; rankings are stability diagnostics, not recommendation accuracy',
        'rankings':rankings,'comparisons':comparisons}


def summary_for(games, variants, ks):
    summary = {'variants':{},'matched_diagnostics':{}}
    for variant in variants:
        cases = [game['variants'][variant] for game in games]
        summary['variants'][variant] = {'unit_count':sum(case['unit_count'] for case in cases),'cuts':{}}
        for k in map(str,ks):
            cuts = [case['cuts'][k] for case in cases if case['cuts'][k]['available']]
            summary['variants'][variant]['cuts'][k] = {'games':len(cuts),'retained':sum(cut['retained'] for cut in cuts),
                'median_largest_cluster_share':float(np.median([max(cut['counts'])/sum(cut['counts']) for cut in cuts])) if cuts else None,
                'independent_refit_ari':summarize([cut['reliability']['independent_refit']['median'] for cut in cuts if cut['reliability']['independent_refit']]),
                'subsample_ari':summarize([cut['reliability']['subsample']['median'] for cut in cuts if cut['reliability']['subsample']])}
    fields = [('log_tokens','adjusted_eta2'),('log_characters','adjusted_eta2'),
              ('token_length_cv','balanced_accuracy'),('character_length_cv','balanced_accuracy')]
    for k in map(str,ks):
        summary['matched_diagnostics'][k] = {}
        for field,value in fields:
            common = [game for game in games if all(game['variants'][variant]['cuts'][k].get(field,{}).get(value) is not None for variant in variants)]
            summary['matched_diagnostics'][k][field] = {'appids':[game['appid'] for game in common],
                'median':{variant:float(np.median([game['variants'][variant]['cuts'][k][field][value] for game in common])) if common else None for variant in variants}}
    return summary


def plot(output, metrics, sizes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax,bx) = plt.subplots(1,2,figsize=(13,6))
    colors = ['#687287','#087d78','#ba7436','#744fad']
    for (variant,values),color in zip(sizes.items(),colors):
        ordered = np.sort(values)
        ax.step(np.maximum(ordered,1),np.arange(1,len(ordered)+1)/len(ordered),where='post',color=color,label=variant)
    ax.set_xscale('log');ax.set_xlabel('Review-text tokens per unit (zero plotted at 1)');ax.set_ylabel('Cumulative share of units')
    ax.axvline(metrics['target'],color='#888',linestyle=':',linewidth=1)
    ax.set_title('Paging narrows the input-length range',loc='left',fontweight='bold');ax.grid(alpha=.15)
    k = str(metrics['configuration']['clusters'][-1])
    for index,(variant,color) in enumerate(zip(metrics['variants'],colors)):
        points = [(game['variants'][variant]['cuts'][k].get('log_tokens',{}).get('adjusted_eta2'),row) for row,game in enumerate(metrics['games'])]
        points = [(value,row) for value,row in points if value is not None]
        if points:bx.scatter([value for value,_ in points],[row+(index-1.5)*.15 for _,row in points],s=28,color=color)
    bx.set_yticks(range(len(metrics['games'])),[game['title'] if len(game['title'])<24 else game['title'][:21]+'…' for game in metrics['games']])
    bx.invert_yaxis();bx.set_xlabel('Adjusted cluster / log-token association');bx.grid(axis='x',alpha=.15)
    bx.set_title(f'k={k}: length effects by game',loc='left',fontweight='bold')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=min(4,len(sizes)),frameon=False)
    fig.tight_layout(rect=(0,.08,1,1));fig.savefig(output/'page-diagnostics.png',dpi=160);plt.close(fig)


def render(metrics):
    e = html.escape
    fmt = lambda value:'undefined' if value is None else f'{value:.3f}'
    variants = metrics['variants']
    headers = ''.join('<th>'+e(variant)+'</th>' for variant in variants)
    style = '<style>body{font:15px/1.55 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#193b3a;background:#f3f6f5}h1{font-size:30px}h2{font-size:21px;margin-top:30px}table{border-collapse:collapse;background:white;width:100%}th,td{padding:9px;text-align:right;border-bottom:1px solid #d4dedb}th:first-child,td:first-child{text-align:left}th{font-size:12px}a{color:#087b78}img{max-width:100%}.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}details{padding:14px;background:white;margin:14px 0}summary{cursor:pointer;font-weight:600}</style>'
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Seeded review-page experiment</title>'+style,
        f'<h1>{metrics["target"]}-token review pages</h1>',
        f'<p>Verified {len(metrics["games"])} frozen games and {metrics["review_count"]:,} original reviews per packing. '+html.escape(metrics.get('generation_note','Same saved template, model/tokenizer/software, source snapshots and preparation implementation as the fresh individual-review baseline. Only page mode, target and packing seed differ.'))+' Packing seeds are distinct from k-means restart seeds.</p>',
        '<p><a href="evidence.html">Inspect page contents, nearest pages and cluster evidence</a> · <a href="metrics.json">Full numerical results</a> · <a href="verification.json">Generation verification</a></p>',
        '<h2>Actual page sizes</h2><table><tr><th>Packing seed</th><th>Pages</th><th>Text tokens: p25 / median / p75</th><th>Reviews/page: median</th><th>One-review pages</th><th>Under half target</th><th>Maximum full input</th></tr>']
    for seed,item in metrics['page_sizes'].items():
        q=item['review_text_tokens']
        parts.append(f'<tr><td>{seed}</td><td>{item["page_count"]}</td><td>{q["p25"]:.0f} / {q["median"]:.0f} / {q["p75"]:.0f}</td><td>{item["reviews_per_page"]["median"]:.0f}</td><td>{item["single_review_fraction"]:.1%}</td><td>{item["under_half_target_fraction"]:.1%}</td><td>{item["max_input_tokens"]}</td></tr>')
    parts.append('</table><p>The target counts source-span review tokens, excluding prefix and separators. Full model inputs can exceed the target but remain within the model context. Whole-review boundaries and final short pages prevent exact uniformity. Long reviews are split without losing/repeating source characters; the number of page embeddings is not the number of original reviews. Token counts are checksum-verified generator records with arithmetic/coverage checks; this analysis does not rerun the tokenizer.</p><img src="page-diagnostics.png" alt="Input-token distributions and per-game cluster token-length associations">')
    parts.append('<h2>Length and optimization diagnostics</h2><p>These compare different units: reviews in the baseline, pages in each packing. Lower length association or reduced spread alone is not a semantic improvement. All rows use the same measurable games across every variant. A narrow token range can still separate clusters. Balanced-accuracy chance is 1/k.</p>')
    for k,items in metrics['summary']['matched_diagnostics'].items():
        parts.append(f'<h3>k={k}</h3><div class="scroll"><table><tr><th>Median across games</th>{headers}<th>Games</th></tr>')
        for name,item in items.items():
            parts.append('<tr><td>'+e(name.replace('_',' '))+'</td>'+''.join('<td>'+fmt(item['median'][variant])+'</td>' for variant in variants)+f'<td>{len(item["appids"])}</td></tr>')
        parts.append('</table></div><table><tr><th>Variant</th><th>Proposals passing page/review-unit gates</th><th>Refit median ARI</th><th>80% unit-subsample median ARI</th></tr>')
        for variant in variants:
            item=metrics['summary']['variants'][variant]['cuts'][k]
            parts.append('<tr><td>'+e(variant)+f'</td><td>{item["retained"]} / {item["games"]}</td><td>'+fmt((item['independent_refit_ari'] or {}).get('median'))+'</td><td>'+fmt((item['subsample_ari'] or {}).get('median'))+'</td></tr>')
        parts.append('</table>')
    parts.append('<p>Clustering is unweighted spherical k-means on unit directions, with k-means restarts 0–'+str(metrics['configuration']['restarts']-1)+'. Every game/cut with at least 3k units is attempted; page counts do not inherit the old 50-review threshold. Gates remain minimum three units per cluster and cosine silhouette ≥0.05. Proposed partitions are always diagnosed before fallback. A cluster of several pages can come from one long review; the evidence viewer reports distinct source counts and the largest source token share. Independent fits use three best-of-ten trials by default; 80% subsampling drops pages for paged variants and reviews for the baseline, so those perturbations are not equivalent samples of source reviews.</p>')
    parts.append('<h2>Pooled game vectors and packing sensitivity</h2><p>Individual reviews are pooled equally and by their whole-review text-token count. Page embeddings are pooled by the sum of source-span text tokens; final short pages receive their actual weight. Prefix/separator tokens never count toward pooling. Splitting can change tokenization at boundaries, so span-token totals can differ slightly from whole-review totals. Embedding joint text is nonlinear; weighted individual means are a verbosity control, not an algebraic equivalent of page embeddings.</p><table><tr><th>Reference</th><th>Candidate</th><th>Median same-game cosine</th><th>Minimum cosine</th><th>Mean top-3 game-neighbor overlap</th></tr>')
    for comparison in metrics['game_geometry']['comparisons']:
        parts.append('<tr><td>'+e(comparison['reference'])+'</td><td>'+e(comparison['candidate'])+'</td><td>'+fmt(comparison['cosine']['median'])+'</td><td>'+fmt(comparison['cosine']['min'])+'</td><td>'+f'{comparison["mean_top3_overlap"]:.1%}'+'</td></tr>')
    parts.append('</table><p>Only these '+str(len(metrics['games']))+' games are candidates, with self excluded and app-ID tie breaking. Stable rankings here do not establish recommendation quality across the catalog.</p><h3>Source-review topic allocation across packings</h3><p>Pages differ across seeds, so their row numbers cannot be compared with ARI. Instead, each original review receives fractional cluster membership from its span-token allocation; labels are matched to maximize shared review mass. This overlap is descriptive and unadjusted for chance, excludes zero-token sources, and reconstructs no individual-review embeddings. High overlap alone can also reflect generic mixed pages.</p><table><tr><th>Game</th><th>Seed pair</th>'+''.join(f'<th>k={k} matched source mass</th>' for k in metrics['configuration']['clusters'])+'</tr>')
    for game in metrics['games']:
        for pair in game['packing_comparisons']:
            parts.append('<tr><td>'+e(game['title'])+'</td><td>'+e(pair['seeds'])+'</td>'+''.join('<td>'+fmt((pair['cuts'].get(str(k)) or {}).get('matched_source_mass'))+'</td>' for k in metrics['configuration']['clusters'])+'</tr>')
    parts.append('</table><h2>All panel game rankings</h2><p>Expand a game to inspect all 11 available neighbors under both individual controls and each packing seed. These are exploratory panel rankings, not a semantic benchmark.</p>')
    for game in metrics['games']:
        parts.append('<details><summary>'+e(game['title'])+'</summary><div class="scroll"><table><tr><th>Method</th><th>Ranked neighbors, closest first</th></tr>')
        for name,rankings in metrics['game_geometry']['rankings'].items():
            rows=rankings[game['appid']]
            titles={item['appid']:item['title'] for item in metrics['games']}
            parts.append('<tr><td>'+e(name)+'</td><td>'+e(' → '.join(titles[row['appid']] for row in rows))+'</td></tr>')
        parts.append('</table></div></details>')
    parts.append('<p>Page semantic quality remains unjudged. Inspect central, random, boundary and low-margin pages and their nearest pages across seeds. The fixed individual-review pair checklist is not scored using page membership: reviews packed together share a vector by construction. No new inference, database writes, mixture weighting or full-catalog run was performed.</p><p><a href="manifest.json">Provenance and output checksums</a></p></html>')
    return ''.join(parts)


def analyze(args):
    baseline = args.baseline.expanduser().resolve(strict=True)
    source,frozen = pool.load_inputs(baseline)
    snapshot_path = pool.input_path(baseline,source['generation_sources']['file'])
    if sha256_file(snapshot_path) != source['generation_sources']['file_sha256']:
        raise ValueError('Baseline generation-source checksum mismatch')
    snapshots = json.loads(snapshot_path.read_text())
    recipe = snapshots['recipe']
    if recipe['configuration'].get('mode') != 'individual_review_control':
        raise ValueError('Expected a fresh individual-review baseline')
    db = (args.db or Path(source['source']['path'])).expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    for directory in ('pages','assignments','unit-vectors'):(output/directory).mkdir()
    manifest = {'format_version':1,'kind':'review_page_analysis','status':'running','started_at':utc_now(),
        'input':{'baseline':str(baseline),'manifest_sha256':sha256_file(baseline/'manifest.json'),
            'generation_sources_sha256':sha256_file(snapshot_path),'cohort_sha256':sha256_file(baseline/'cohort.json')},
        'configuration':{'clusters':args.clusters,'restarts':args.restarts,'refits':args.refits,'subsamples':args.subsamples,
            'subsample_fraction':.8,'seed':args.seed,'max_iterations':200,'min_units_per_cluster':3,'min_silhouette':.05,
            'clustering_weight':'Equal page/review units; token weights apply only to pooled game vectors',
            'page_pooling_weight':'Sum of source-span text tokens, excluding prefix/separators'},
        'implementation_sha256':{name:sha256_file(ROOT/name) for name in ('analyze_review_pages.py','review_pages.py','review_pages.template.html','clustering.py','pool.py')},
        'recipes':[],'games':[]}
    write_manifest(output,manifest)
    try:
        with contextlib.closing(sqlite_helpers.create_connection(db)) as conn:
            manifest['database'] = sqlite_helpers.snapshot_metadata(conn,db,False)
            references = getattr(args,'execution_reference_recipe',None)
            if references and len(references)!=len(args.recipe_id):
                raise ValueError('Supply one execution-reference recipe per candidate recipe, in the same order')
            recipes = sorted([review_pages.recipe_for_pages(conn,rid,recipe,reference)
                for rid,reference in zip(args.recipe_id,references or [None]*len(args.recipe_id))],key=lambda item:item['configuration']['order_seed'])
            seeds = [item['configuration']['order_seed'] for item in recipes]
            if len(set(seeds))!=len(seeds) or len({item['configuration']['target_review_text_tokens'] for item in recipes})!=1:
                raise ValueError('Use unique packing seeds at one page target per comparison')
            manifest['recipes'] = recipes
            variants = [BASELINE]+[f'Pages seed {seed}' for seed in seeds]
            metrics = {'target':recipes[0]['configuration']['target_review_text_tokens'],'variants':variants,
                'review_count':sum(len(game['review_ids']) for game in frozen['games']),
                'configuration':manifest['configuration'],'page_sizes':{},'games':[]}
            execution_changed = any('execution_reference' in item for item in recipes)
            metrics['generation_note'] = ('Same template, model revision/configuration, tokenizer/software, source snapshots and preparation implementation. '
                'The MPS padding/cache policy and wrapper fingerprint differ from the individual control. This is an explicitly audited execution-policy variant, not identical generation provenance. '
                'Exact-input comparisons with the earlier interrupted page run are recorded in execution-audit.json.' if execution_changed else
                'Same saved template, model/tokenizer/software, source snapshots and preparation implementation as the fresh individual-review baseline. Only page mode, target and packing seed differ.')
            metrics['execution_audit'] = []
            evidence = {'variants':variants,'games':[],'target':metrics['target'],'configuration':manifest['configuration']}
            evidence['generation_note'] = metrics['generation_note']
            all_sizes = {variant:[] for variant in variants}
            page_records = {seed:[] for seed in seeds}
            methods = {'Individual equal review':[],'Individual text weighted':[],**{f'Pages seed {seed} text weighted':[] for seed in seeds}}
            for record,game in zip(source['games'],frozen['games']):
                appid = game['appid'];saved = snapshots['games'][str(appid)]
                original_text = {item['review_id']:item['text'] or '' for item in saved['reviews']}
                chunks,offsets = pool.load_cache(baseline,record,game)
                reviews = clustering.review_vectors(chunks,offsets)
                original_tokens = [review_pages.integer(item['text_token_count'],'source token count') for item in saved['reviews']]
                units = [{'unit_index':index,'review_ids':[item['review_id']],'review_count':1,
                    'body':item['text'] or '', 'characters':len((item['text'] or '').strip()),
                    'review_text_token_count':original_tokens[index]} for index,item in enumerate(saved['reviews'])]
                if [item['review_id'] for item in saved['reviews']] != game['review_ids']:
                    raise ValueError('Baseline source IDs differ from frozen review membership')
                current = dict(conn.execute('SELECT recommendationid,review FROM appreviews WHERE appid=?',(appid,)))
                if any(item['review_id'] not in current or current[item['review_id']]!=item['text'] for item in saved['reviews']):
                    raise ValueError('Baseline evidence text differs from saved generation source')
                title = saved['variables'].get('app_name',str(appid))
                item = {'appid':appid,'title':title,'original_review_count':len(units),'variants':{},'packing_comparisons':[]}
                shown = {'appid':appid,'title':title,'variants':{}}
                baseline_metrics,baseline_evidence,_ = unit_analysis(reviews,units,appid,'individual',args,output)
                item['variants'][BASELINE] = baseline_metrics
                shown['variants'][BASELINE] = {'unit_kind':'review',**baseline_evidence}
                all_sizes[BASELINE].extend(original_tokens)
                methods['Individual equal review'].append(review_pages.weighted_mean(reviews,np.ones(len(reviews))))
                methods['Individual text weighted'].append(review_pages.weighted_mean(reviews,original_tokens))
                np.savez(output/f'unit-vectors/individual-{appid}.npz',unit_vectors=reviews)
                allocations = {}
                for page_recipe in recipes:
                    seed = page_recipe['configuration']['order_seed'];label = f'Pages seed {seed}'
                    batch = review_pages.load_page_batch(conn,page_recipe,game,saved,source['dimensions'])
                    pages,vectors = batch['pages'],batch['vectors']
                    np.savez(output/f'unit-vectors/seed-{seed}-{appid}.npz',page_indices=np.arange(len(pages),dtype=np.int64),page_vectors=vectors)
                    page_file = f'pages/seed-{seed}-{appid}.json'
                    write_json(output/page_file,{'batch_id':batch['batch_id'],'recipe_id':page_recipe['recipe_id'],'appid':appid,'pages':pages})
                    units = [{**page,'unit_index':page['page_index'],
                        'review_ids':list(dict.fromkeys(span['review_id'] for span in page['spans'])),
                        'characters':sum(len(original_text[span['review_id']][span['source_start']:span['source_end']].strip()) for span in page['spans'])} for page in pages]
                    stats,details,labels = unit_analysis(vectors,units,appid,f'seed-{seed}',args,output)
                    if 'execution_reference' in page_recipe:
                        reference_recipe = page_recipe['execution_reference']
                        count = conn.execute("SELECT count(*) FROM embedding_batches WHERE recipe_id=? AND appid=? AND status='complete'",(reference_recipe['recipe_id'],appid)).fetchone()[0]
                        audit = {'appid':appid,'seed':seed,'reference_recipe_id':reference_recipe['recipe_id'],
                            'candidate_recipe_id':page_recipe['recipe_id'],'status':'no_complete_reference'}
                        if count:
                            prior = review_pages.load_page_batch(conn,reference_recipe,game,saved,source['dimensions'])
                            audit.update(review_pages.audit_execution_vectors(batch,prior))
                            prior_cuts,_ = clustering.cluster_grid(neighbors.unit_vectors(prior['vectors']),args.clusters,
                                min_reviews=1,min_cluster_size=3,min_silhouette=.05,backend='spherical-kmeans',seeds=range(args.restarts),max_iterations=200)
                            audit['proposed_partition_ari'] = {k:adjusted_rand(value,prior_cuts[int(k)]['proposed_labels'])
                                for k,value in labels.items() if prior_cuts[int(k)]['proposal_available']}
                        metrics['execution_audit'].append(audit)
                    item['variants'][label] = stats
                    shown['variants'][label] = {'unit_kind':'page',**details}
                    allocations[seed] = {k:review_pages.review_allocations(pages,value,game['review_ids'],int(k)) for k,value in labels.items()}
                    weights = [page['review_text_token_count'] for page in pages]
                    methods[f'Pages seed {seed} text weighted'].append(review_pages.weighted_mean(vectors,weights))
                    all_sizes[label].extend(weights);page_records[seed].extend(pages)
                    manifest['games'].append({'appid':appid,'packing_seed':seed,'batch_id':batch['batch_id'],
                        'original_review_count':len(game['review_ids']),'page_count':len(pages),'split_review_count':batch['split_review_count'],
                        'input_embeddings_sha256':batch['input_embeddings_sha256'],'page_file':page_file,
                        'page_file_sha256':sha256_file(output/page_file),'vector_file':f'unit-vectors/seed-{seed}-{appid}.npz'})
                for left,right in itertools.combinations(seeds,2):
                    comparison = {'seeds':f'{left} / {right}','cuts':{}}
                    for k in map(str,args.clusters):
                        if k in allocations[left] and k in allocations[right]:
                            a,valid_a = allocations[left][k];b,valid_b = allocations[right][k]
                            comparison['cuts'][k] = review_pages.allocation_overlap(a,b,valid_a & valid_b)
                    item['packing_comparisons'].append(comparison)
                metrics['games'].append(item);evidence['games'].append(shown)
                write_manifest(output,manifest)
                print(f'Verified and analyzed app {appid}: '+', '.join(f'seed {seed}: {item["variants"][f"Pages seed {seed}"]["unit_count"]} pages' for seed in seeds),flush=True)
            manifest['database']['files_after'] = sqlite_helpers.source_files(db)
        if execution_changed:
            for page_recipe in recipes:
                if ('execution_reference' in page_recipe and not any(item['candidate_recipe_id']==page_recipe['recipe_id']
                        and item['status']=='audited_execution_variant' for item in metrics['execution_audit'])):
                    raise ValueError('Each execution-policy variant needs at least one complete exact-input reference batch')
            write_json(output/'execution-audit.json',{'status':'audited_execution_variant','note':metrics['generation_note'],
                'cases':metrics['execution_audit']})
            manifest['generation_comparison'] = {'status':'audited_execution_variant','note':metrics['generation_note'],
                'audit_file':'execution-audit.json','audit_sha256':sha256_file(output/'execution-audit.json')}
        for seed,pages in page_records.items():
            tokens = np.asarray([page['review_text_token_count'] for page in pages])
            counts = np.asarray([page['review_count'] for page in pages])
            metrics['page_sizes'][str(seed)] = {'page_count':len(pages),'review_text_tokens':lengths.quantiles(tokens),
                'reviews_per_page':lengths.quantiles(counts),'single_review_fraction':float(np.mean(counts==1)),
                'under_half_target_fraction':float(np.mean(tokens<metrics['target']/2)),
                'max_input_tokens':max(page['input_token_count'] for page in pages),'span_token_total':int(tokens.sum())}
        methods = {name:np.asarray(values,dtype=float) for name,values in methods.items()}
        appids = np.asarray([game['appid'] for game in frozen['games']],dtype=np.int64)
        np.savez(output/'game-vectors.npz',appids=appids,method_names=np.asarray(list(methods)),vectors=np.asarray(list(methods.values())))
        metrics['game_geometry'] = game_comparisons(appids,methods)
        metrics['summary'] = summary_for(metrics['games'],variants,args.clusters)
        write_json(output/'metrics.json',metrics)
        write_json(output/'evidence.json',evidence)
        write_json(output/'source-cohort.json',frozen)
        write_json(output/'verification.json',{'status':'verified','baseline_recipe':recipe,'page_recipes':recipes,
            'generation_note':metrics['generation_note'],
            'game_count':len(frozen['games']),'original_review_count':metrics['review_count'],'page_sizes':metrics['page_sizes'],
            'checks':['Exact frozen review IDs and source snapshots','Matching template/model revision/tokenizer/software/preparation; execution differences separately disclosed',
                'Every saved rendered input and original source span','Complete nonoverlapping source coverage including empty reviews',
                'Recipe/batch/input identities and vector checksums/dimensions/finite nonzero directions',
                'Recorded token arithmetic, page target and full-input context limits','Current evidence text matches generation'],
            'token_count_scope':'Checks saved generator counts and arithmetic; tokenizer not rerun','database_access':'Read-only snapshot; no inference'})
        plot(output,metrics,all_sizes)
        (output/'index.html').write_text(render(metrics),encoding='utf-8')
        encoded = json.dumps(evidence,ensure_ascii=True,allow_nan=False).replace('<','\\u003c')
        (output/'evidence.html').write_text((ROOT/'review_pages.template.html').read_text().replace('__PAGE_DATA__',encoded),encoding='utf-8')
        manifest['summary'] = {'games':len(frozen['games']),'original_reviews':metrics['review_count'],'page_sizes':metrics['page_sizes']}
        manifest['files'] = {str(path.relative_to(output)):sha256_file(path) for path in sorted(output.rglob('*')) if path.is_file() and path.name!='manifest.json'}
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest['status'],manifest['error'] = 'failed',f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['finished_at'] = utc_now();write_manifest(output,manifest)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True,help='Matched imported individual-review extraction')
    parser.add_argument('--db',type=Path)
    parser.add_argument('--recipe-id',action='append',required=True,help='One explicit grouped-page recipe per packing seed; repeat')
    parser.add_argument('--execution-reference-recipe',action='append',help='Explicit earlier page recipe with the same target/seed and baseline model; each changed execution policy must pass exact-input parity audit')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--clusters',type=positive_int,nargs='+',default=[2,4])
    parser.add_argument('--restarts',type=positive_int,default=10)
    parser.add_argument('--refits',type=positive_int,default=3)
    parser.add_argument('--subsamples',type=positive_int,default=5)
    parser.add_argument('--seed',type=int,default=1000,help='Independent fit/subsample seed; not the packing seed')
    args = parser.parse_args(argv)
    if args.seed<0 or len(set(args.clusters))!=len(args.clusters):parser.error('Use a nonnegative seed and distinct cluster counts')
    return args


if __name__=='__main__':
    print(analyze(parse_args()))
