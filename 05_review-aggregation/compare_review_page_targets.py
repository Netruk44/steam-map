#!/usr/bin/env python3
"""Compare completed page targets with exact frozen sources and shared controls."""

import argparse
import html
import itertools
import json
import os
from pathlib import Path

import numpy as np

import analyze_review_pages as analysis
import review_pages
from run import ROOT, sha256_file, utc_now, write_json, write_manifest


def load_analysis(path):
    path=path.expanduser().resolve(strict=True)
    manifest=json.loads((path/'manifest.json').read_text())
    if manifest.get('status')!='complete' or manifest.get('kind')!='review_page_analysis':
        raise ValueError('Expected a completed page analysis')
    for name in ('metrics.json','evidence.json','game-vectors.npz','source-cohort.json'):
        if sha256_file(path/name)!=manifest['files'][name]:raise ValueError('Page analysis checksum mismatch: '+name)
    return path,manifest,json.loads((path/'metrics.json').read_text()),json.loads((path/'evidence.json').read_text()),json.loads((path/'source-cohort.json').read_text())


def render(data,links):
    e=html.escape
    number=lambda value:'undefined' if value is None else f'{value:.3f}'
    labels=data['variants'];heads=''.join('<th>'+e(label)+'</th>' for label in labels)
    style='<style>body{font:15px/1.55 system-ui,sans-serif;max-width:1350px;margin:32px auto;padding:0 20px;color:#193b3a;background:#f3f6f5}h1{font-size:30px}h2{font-size:21px;margin-top:30px}table{border-collapse:collapse;background:white;width:100%}th,td{padding:9px;text-align:right;border-bottom:1px solid #d4dedb}th:first-child,td:first-child{text-align:left}th{font-size:12px}a{color:#087b78}img{max-width:100%}.scroll{overflow:auto}details{background:white;padding:14px;margin:14px 0}summary{cursor:pointer;font-weight:600}</style>'
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review-page target comparison</title>'+style,
        '<h1>Review-page size comparison</h1>',
        f'<p>{len(data["games"])} identical frozen games and {data["review_count"]:,} source reviews. All page game vectors use source-text-token weights, with equal-review and text-weighted individual controls. Page clustering gives each page one unit.</p>',
        '<p>'+e(data['generation_note'])+'</p>',
        '<p><a href="evidence.html">Switch among all targets, seeds and individual-review evidence</a> · <a href="metrics.json">Full comparison JSON</a></p>']
    for label,path in links.items():parts.append('<p><a href="'+e(path,quote=True)+'">'+e(label)+'</a></p>')
    parts.append('<h2>Input sizes and available clustering units</h2><table><tr><th>Target</th><th>Seed</th><th>Pages</th><th>Median review-text tokens</th><th>Median reviews/page</th><th>Single-review pages</th></tr>')
    for target,sizes in data['page_sizes'].items():
        for seed,size in sizes.items():parts.append(f'<tr><td>{target}</td><td>{seed}</td><td>{size["page_count"]}</td><td>{size["review_text_tokens"]["median"]:.1f}</td><td>{size["reviews_per_page"]["median"]:.1f}</td><td>{size["single_review_fraction"]:.1%}</td></tr>')
    parts.append('</table><p>Targets exclude prefix/separator tokens. Pages preserve whole reviews when possible and retain final short pages. Reduced length range is not semantic accuracy. The units differ from the original individual-review baseline.</p><table><tr><th>Game</th><th>Original reviews</th>'+''.join('<th>'+target+' pages, min–max across seeds</th>' for target in data['page_sizes'])+'</tr>')
    for game in data['games']:
        parts.append('<tr><td>'+e(game['title'])+f'</td><td>{game["original_review_count"]}</td>'+''.join(f'<td>{min(game["unit_counts"][target])}–{max(game["unit_counts"][target])}</td>' for target in data['page_sizes'])+'</tr>')
    parts.append('</table><p>k=2 requires at least six units; k=4 requires twelve, before fitting. The same minimum-three-units/group and silhouette ≥0.05 gates are then applied. Games with insufficient pages are not assigned fabricated topic groups; their page contents and nearest pages remain inspectable.</p><img src="target-comparison.png" alt="Length association and independent-refit agreement on the same eligible games across every page target and packing seed">')
    for k,diagnostics in data['summary']['matched_diagnostics'].items():
        parts.append(f'<h2>k={k}: comparisons on the same games</h2><div class="scroll"><table><tr><th>Median across matched games</th>{heads}<th>Games</th></tr>')
        for field,item in diagnostics.items():
            parts.append('<tr><td>'+e(field.replace('_',' '))+'</td>'+''.join('<td>'+number(item['median'][label])+'</td>' for label in labels)+f'<td>{len(item["appids"])}</td></tr>')
        for field,item in data['matched_reliability'][k].items():
            parts.append('<tr><td>'+e(field.replace('_',' '))+'</td>'+''.join('<td>'+number(item['median'][label])+'</td>' for label in labels)+f'<td>{len(item["appids"])}</td></tr>')
        parts.append('</table></div>')
    parts.append('<p>Length association is adjusted scalar log-length variance separated by clusters; negative adjusted values are retained. Length-only prediction is held-out balanced accuracy, with chance 1/k. Each row uses the intersection of measurable games across all targets/seeds, not different full-panel medians. Empty intersections are undefined. Independent-refit ARI compares the same fixed units within a packing. Page/review subsamples retain different source text, so their perturbations are not equivalent.</p>')
    parts.append('<h2>Proposal availability and gates</h2><table><tr><th>Variant</th><th>Cut</th><th>Games attempted</th><th>Passing gates</th></tr>')
    for label,variant in data['summary']['variants'].items():
        for k,cut in variant['cuts'].items():parts.append('<tr><td>'+e(label)+f'</td><td>{k}</td><td>{cut["games"]}</td><td>{cut["retained"]}</td></tr>')
    parts.append('</table><h2>Pooled game vectors</h2><p>All '+str(len(data['games']))+' games remain in these comparisons, including games with no cluster proposal. Only this frozen panel supplies candidate neighbors. Directions and top-3 overlap measure movement/stability, not game recommendation accuracy. Shared text-token weighting does not make joint page embedding equivalent to weighted individual embedding.</p><div class="scroll"><table><tr><th>Reference</th><th>Candidate</th><th>Median same-game cosine</th><th>Minimum cosine</th><th>Mean top-3 overlap</th></tr>')
    for item in data['game_geometry']['comparisons']:
        parts.append('<tr><td>'+e(item['reference'])+'</td><td>'+e(item['candidate'])+'</td><td>'+f'{item["cosine"]["median"]:.6f}'+'</td><td>'+number(item['cosine']['min'])+'</td><td>'+f'{item["mean_top3_overlap"]:.1%}'+'</td></tr>')
    parts.append('</table></div><details><summary>Final-page influence diagnostic</summary><p>The final short page remains in every actual fit and pooled vector. This diagnostic drops it only from a fixed-assignment length statistic, without refitting. Dropping it omits source text, so the result is not an alternative complete-data method or a quality score. Token weights reduce a short page’s influence on game pooling; unweighted page clustering still gives it one unit.</p><table><tr><th>Game</th><th>Variant</th><th>Last-page text tokens</th><th>Share of game text tokens</th><th>Cut</th><th>Size of last-page cluster</th><th>Full length association</th><th>Fixed labels, last page excluded</th></tr>')
    for game in data['games']:
        for label,tail in game['tail_checks'].items():
            for k,cut in tail['cuts'].items():
                parts.append('<tr><td>'+e(game['title'])+'</td><td>'+e(label)+f'</td><td>{tail["text_tokens"]}</td><td>{tail["text_token_share"]:.1%}</td><td>{k}</td><td>{cut["cluster_size"]}</td><td>'+number(cut['full_length_association'])+'</td><td>'+number(cut['fixed_labels_excluding_last'])+'</td></tr>')
    parts.append('</table></details><h2>Source-topic membership across targets</h2><p>Pages differ in membership and count, so page-index ARI across targets would be invalid. Span-token allocations give each original positive-token review a fractional cluster membership. Label-matched shared source mass is descriptive and not chance-adjusted; it reconstructs no review embeddings. Only available proposed cuts are compared.</p><table><tr><th>Game</th><th>Target pair</th><th>Packing seed</th><th>Cut</th><th>Matched source mass</th></tr>')
    for game in data['games']:
        for item in game['source_allocation_comparisons']:
            parts.append('<tr><td>'+e(game['title'])+'</td><td>'+e(item['targets'])+f'</td><td>{item["seed"]}</td><td>{item["k"]}</td><td>'+number(item['matched_source_mass'])+'</td></tr>')
    parts.append('</table><h2>All panel rankings</h2>')
    titles={game['appid']:game['title'] for game in data['games']}
    for game in data['games']:
        parts.append('<details><summary>'+e(game['title'])+'</summary><table><tr><th>Method</th><th>Closest neighbors first</th></tr>')
        for method,rankings in data['game_geometry']['rankings'].items():parts.append('<tr><td>'+e(method)+'</td><td>'+e(' → '.join(titles[row['appid']] for row in rankings[game['appid']]))+'</td></tr>')
        parts.append('</table></details>')
    parts.append('<p>No new inference, database writes, source filtering, mixture weighting or catalog-wide evaluation was performed. Selected page evidence remains unjudged; reduced length effects or more similar pooled vectors do not establish useful topics.</p><p><a href="manifest.json">Input/output checksums</a></p></html>')
    return ''.join(parts)


def make_plot(output,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k=str(data['clusters'][-1])
    common=data['summary']['matched_diagnostics'][k]['log_tokens']['appids']
    games=[game for game in data['games'] if game['appid'] in common]
    fig,axes=plt.subplots(1,2,figsize=(13,6.5),sharey=True)
    colors=['#657184','#40918c','#1e746f','#004e49','#d89a55','#ba6e2e','#80400f']
    for index,label in enumerate(data['variants']):
        color=colors[index%len(colors)]
        ys=np.arange(len(games))+(index-(len(data['variants'])-1)/2)*.08
        axes[0].scatter([game['cuts'][k][label]['log_tokens']['adjusted_eta2'] for game in games],ys,s=27,color=color,label=label)
        axes[1].scatter([game['cuts'][k][label]['reliability']['independent_refit']['median'] for game in games],ys,s=27,color=color)
    axes[0].set_yticks(range(len(games)),[game['title'] for game in games]);axes[0].invert_yaxis()
    axes[0].set_xlabel('Adjusted cluster / log-token association');axes[1].set_xlabel('Independent-refit median ARI');axes[1].set_xlim(-.05,1.05)
    axes[0].set_title(f'k={k}: length association',loc='left',fontweight='bold');axes[1].set_title(f'k={k}: fixed-unit optimization stability',loc='left',fontweight='bold')
    for ax in axes:ax.grid(axis='x',alpha=.15)
    fig.suptitle(f'The same {len(games)} eligible games across all targets and seeds',x=.03,ha='left',fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.16,1,.93));fig.savefig(output/'target-comparison.png',dpi=160);plt.close(fig)


def compare(args):
    runs=sorted([load_analysis(path) for path in args.input],key=lambda run:run[2]['target'])
    if len(runs)<2 or len({run[2]['target'] for run in runs})!=len(runs):raise ValueError('Supply at least two distinct page targets')
    for _,manifest,metrics,_,frozen in runs[1:]:
        if (frozen!=runs[0][4] or manifest['input']!=runs[0][1]['input'] or metrics['configuration']!=runs[0][2]['configuration']):
            raise ValueError('Page-target comparisons require identical frozen sources, baseline and analysis configuration')
    output=args.output.expanduser().resolve();output.mkdir(parents=True,exist_ok=False)
    manifest={'format_version':1,'kind':'page_target_comparison','status':'running','started_at':utc_now(),
        'inputs':[{'directory':str(path),'manifest_sha256':sha256_file(path/'manifest.json'),'target':metrics['target']} for path,_,metrics,_,_ in runs],
        'implementation_sha256':{name:sha256_file(ROOT/name) for name in ('compare_review_page_targets.py','review_pages.template.html','review_pages.py','analyze_review_pages.py')}}
    write_manifest(output,manifest)
    try:
        note='Recorded MPS execution policies differ between the earlier controls and an explicitly audited page run. Exact-input parity evidence is disclosed in the linked execution audit; this is not identical generation provenance.' if any(run[1].get('generation_comparison') for run in runs) else 'All targets use matching recorded generation settings apart from page target and packing seed.'
        reference=runs[0][2];baseline=analysis.BASELINE
        variants=[baseline];games=[];shown=[];methods={};appids=None;pages={};links={}
        for game in reference['games']:
            games.append({'appid':game['appid'],'title':game['title'],'original_review_count':game['original_review_count'],
                'variants':{baseline:game['variants'][baseline]},'unit_counts':{},'source_allocation_comparisons':[]})
            original=next(item for item in runs[0][3]['games'] if item['appid']==game['appid'])
            shown.append({'appid':game['appid'],'title':game['title'],'variants':{baseline:original['variants'][baseline]}})
        evidence={'variants':variants,'games':shown,'configuration':reference['configuration'],'generation_note':note}
        by_app={game['appid']:game for game in games};shown_by={game['appid']:game for game in shown}
        for path,source,metrics,raw,frozen in runs:
            target=str(metrics['target']);pages[target]=metrics['page_sizes']
            links[target+'-token detailed analysis']=os.path.relpath(path/'index.html',output)
            if source.get('generation_comparison'):
                record=source['generation_comparison']
                if sha256_file(path/record['audit_file'])!=record['audit_sha256']:raise ValueError('Execution audit checksum mismatch')
                links[target+'-token execution-policy audit']=os.path.relpath(path/record['audit_file'],output)
            rename={name:f'{target} · seed {name.split()[-1]}' for name in metrics['variants'] if name!=baseline}
            variants.extend(rename.values())
            for game,raw_game in zip(metrics['games'],raw['games']):
                if game['appid']!=raw_game['appid']:raise ValueError('Evidence/metrics game membership differs')
                current=by_app[game['appid']];current['unit_counts'][target]=[]
                for name,new in rename.items():
                    current['variants'][new]=game['variants'][name]
                    current['unit_counts'][target].append(game['variants'][name]['unit_count'])
                    shown_by[game['appid']]['variants'][new]=raw_game['variants'][name]
            with np.load(path/'game-vectors.npz',allow_pickle=False) as cache:
                if appids is not None and not np.array_equal(appids,cache['appids']):raise ValueError('Game vector membership differs')
                appids=cache['appids'].copy()
                for name,values in zip(cache['method_names'].tolist(),cache['vectors']):
                    if name.startswith('Individual '):
                        if name in methods and not np.allclose(methods[name],values,rtol=0,atol=1e-12):raise ValueError('Shared individual control vectors differ')
                        methods[name]=values.copy()
                    else:methods[f'{target} · seed {name.split()[2]}']=values.copy()
        cohort=runs[0][4];ids_by={game['appid']:game['review_ids'] for game in cohort['games']}
        for game,display in zip(games,shown):
            game['cuts']={str(k):{label:game['variants'][label]['cuts'][str(k)] for label in variants} for k in reference['configuration']['clusters']}
            game['tail_checks']={}
            for label,variant in display['variants'].items():
                if label==baseline:continue
                tokens=np.asarray([unit['review_text_token_count'] for unit in variant['units']])
                tail={'page_index':variant['units'][-1]['unit_index'],'text_tokens':int(tokens[-1]),
                    'text_token_share':float(tokens[-1]/tokens.sum()),'source_review_ids':variant['units'][-1]['review_ids'],'cuts':{}}
                for k,cut in variant['cuts'].items():
                    assigned=np.asarray(cut['assignments'])
                    tail['cuts'][k]={'cluster_size':int(np.count_nonzero(assigned==assigned[-1])),
                        'full_length_association':game['cuts'][k][label]['log_tokens']['adjusted_eta2'],
                        'fixed_labels_excluding_last':analysis.lengths.association(np.log1p(tokens[:-1]),assigned[:-1])['adjusted_eta2']}
                game['tail_checks'][label]=tail
            for left,right in itertools.combinations(runs,2):
                a,b=str(left[2]['target']),str(right[2]['target'])
                for seed in sorted(set(left[2]['page_sizes']) & set(right[2]['page_sizes']),key=int):
                    av,bv=display['variants'][f'{a} · seed {seed}'],display['variants'][f'{b} · seed {seed}']
                    for k in map(str,reference['configuration']['clusters']):
                        if k not in av['cuts'] or k not in bv['cuts']:continue
                        x,vx=review_pages.review_allocations(av['units'],av['cuts'][k]['assignments'],ids_by[game['appid']],int(k))
                        y,vy=review_pages.review_allocations(bv['units'],bv['cuts'][k]['assignments'],ids_by[game['appid']],int(k))
                        overlap=review_pages.allocation_overlap(x,y,vx & vy)
                        if overlap:game['source_allocation_comparisons'].append({'targets':a+' / '+b,'seed':seed,'k':int(k),**overlap})
        data={'variants':variants,'games':games,'review_count':reference['review_count'],'clusters':reference['configuration']['clusters'],
            'generation_note':note,'page_sizes':pages,'summary':analysis.summary_for(games,variants,reference['configuration']['clusters']),
            'matched_reliability':{},'game_geometry':analysis.game_comparisons(appids,methods)}
        for k in map(str,data['clusters']):
            data['matched_reliability'][k]={}
            for kind in ('independent_refit','subsample'):
                common=[game for game in games if all(game['cuts'][k][label].get('reliability',{}).get(kind) for label in variants)]
                data['matched_reliability'][k][kind+'_ari']={'appids':[game['appid'] for game in common],
                    'median':{label:float(np.median([game['cuts'][k][label]['reliability'][kind]['median'] for game in common])) if common else None for label in variants}}
        evidence['initial_variant']=next(reversed(variants))
        write_json(output/'metrics.json',data);write_json(output/'evidence.json',evidence)
        encoded=json.dumps(evidence,ensure_ascii=True,allow_nan=False).replace('<','\\u003c')
        (output/'evidence.html').write_text((ROOT/'review_pages.template.html').read_text().replace('__PAGE_DATA__',encoded))
        make_plot(output,data);(output/'index.html').write_text(render(data,links))
        manifest['files']={path.name:sha256_file(path) for path in output.iterdir() if path.is_file() and path.name!='manifest.json'}
        manifest['status']='complete'
    except BaseException as exc:
        manifest['status'],manifest['error']='failed',f'{type(exc).__name__}: {exc}';raise
    finally:manifest['finished_at']=utc_now();write_manifest(output,manifest)
    return output


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    return parser.parse_args(argv)


if __name__=='__main__':print(compare(parse_args()))
