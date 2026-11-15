#!/usr/bin/env python3
"""Compare matched review geometry and cluster-length effects across embeddings."""

import argparse
import difflib
import html
import json
import os
from pathlib import Path
from string import Formatter

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

import cluster_length_analysis as length_audit
from cluster_diagnostics import load_partition, load_reviews
from cluster_stability import adjusted_rand
import pool
from run import ROOT, sha256_file, utc_now, write_json, write_manifest


def generation_sources(manifest):
    path = Path(manifest['input']['run_directory']).expanduser().resolve(strict=True)
    extracted,frozen = pool.load_inputs(path)
    record = extracted.get('generation_sources')
    if not record:
        return None
    source = pool.input_path(path,record['file'])
    if sha256_file(source) != record['file_sha256']:
        raise ValueError('Generation source snapshot checksum mismatch')
    return extracted,frozen,json.loads(source.read_text())


def generation_comparison(reference, candidate):
    left,right = generation_sources(reference),generation_sources(candidate)
    if left is None or right is None:
        return {'matched':False,'status':'historical_provenance_unknown',
            'note':'Historical model/revision/prompt provenance is incomplete; changes cannot be attributed solely to the template edit.'}
    a,b = left[2],right[2]
    old,new = a['recipe'],b['recipe']
    config_a,config_b = old['configuration'],new['configuration']
    structural = lambda cfg:{key:value for key,value in cfg.items() if key!='implementation_sha256'}
    preparation = lambda cfg:{key:value for key,value in cfg.get('implementation_sha256',{}).items() if key!='review_experiments.py'}
    model_equal = old['model']==new['model']
    source_equal = a['games']==b['games']
    config_equal = structural(config_a)==structural(config_b) and preparation(config_a)==preparation(config_b)
    matched = model_equal and source_equal and config_equal
    block = 'Game Description:\n\n{short_description}\n\n------\n\n'
    only_description = (old['template_text'].replace(block,'',1)==new['template_text'] and old['template_text'].count(block)==1
        or new['template_text'].replace(block,'',1)==old['template_text'] and new['template_text'].count(block)==1)
    split_ids = sorted({split['review_id'] for extraction in (left[0],right[0]) for game in extraction['games'] for split in game.get('split_reviews',[])})
    note = ('Matched fresh generation: identical recorded model/tokenizer/software, source texts, game fields and preparation settings. '
            'Template differences and runner fingerprints are recorded for audit. '
            'Long-review split boundaries can depend on template length.' if matched else
            'Both variants have recorded provenance, but their source snapshots, model or preparation settings differ; this is not a template-only comparison.')
    return {'matched':matched,'status':'matched_fresh_generation' if matched else 'generation_settings_differ',
        'model_identical':model_equal,'source_snapshots_identical':source_equal,'preparation_identical':config_equal,
        'template_difference_only_description_section':bool(only_description),'split_review_ids':split_ids,
        'reference_recipe_id':old['recipe_id'],'candidate_recipe_id':new['recipe_id'],
        'runner_fingerprints':[config_a.get('implementation_sha256',{}).get('review_experiments.py'),config_b.get('implementation_sha256',{}).get('review_experiments.py')],
        'template_diff':''.join(difflib.unified_diff(old['template_text'].splitlines(True),new['template_text'].splitlines(True),fromfile='reference',tofile='candidate')),
        'note':note}


def load_run(directory):
    directory = directory.expanduser().resolve(strict=True)
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('Cluster run must be complete')
    path = pool.input_path(directory,manifest['cohort']['file'])
    if sha256_file(path) != manifest['cohort']['file_sha256']:
        raise ValueError('Cluster cohort checksum mismatch')
    return directory,manifest,json.loads(path.read_text())


def length_metrics(directory, clusters, output):
    if directory is None:
        directory = length_audit.build_analysis(length_audit.parse_args(['--input',str(clusters),'--output',str(output)]))
    directory = directory.expanduser().resolve(strict=True)
    manifest = json.loads((directory/'manifest.json').read_text())
    if (manifest.get('status') != 'complete' or Path(manifest['input']['directory']).resolve() != clusters
            or manifest['input']['manifest_sha256'] != sha256_file(clusters/'manifest.json')
            or sha256_file(directory/'metrics.json') != manifest['files']['metrics.json']):
        raise ValueError('Length audit does not match its cluster run')
    return directory,json.loads((directory/'metrics.json').read_text())


def nearest(distances, ids, k=10):
    output = []
    for index,scores in enumerate(distances):
        order = np.lexsort((ids,scores))
        output.append(order[order != index][:min(k,len(ids)-1)])
    return np.asarray(output,dtype=np.int64)


def geometry_summary(vectors, lengths):
    distances = np.clip(squareform(pdist(vectors,'cosine')),0,2)
    a,b = np.triu_indices(len(vectors),1)
    contrast = np.abs(np.log1p(lengths[a])-np.log1p(lengths[b]))
    rho = (float(spearmanr(distances[a,b],contrast).statistic)
           if len(contrast)>2 and np.ptp(contrast)>0 and np.ptp(distances[a,b])>0 else None)
    return {'pairwise_cosine':length_audit.quantiles(1-distances[a,b]),
            'mean_resultant_length':float(np.linalg.norm(vectors.mean(axis=0))),
            'pair_distance_vs_log_length_difference_spearman':rho},distances


def render(data, links):
    e = html.escape
    number = lambda value:'undefined' if value is None else f'{value:.3f}'
    labels = data['labels']
    fields = {field for _,field,_,_ in Formatter().parse(data['experiment']['template_text']) if field is not None}
    kept = ', '.join(sorted(fields-{'content'})) or 'none'
    pieces = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Embedding input comparison</title>',
        '<style>body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;background:#f3f6f5;color:#173a3b}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;border-bottom:1px solid #d3dfdb;text-align:right}td:first-child,th:first-child{text-align:left}th{font-size:12px}a{color:#087a78}img{max-width:100%;height:auto}details{padding:16px;background:white;margin:15px 0;border:1px solid #d3dfdb}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}.scroll{overflow:auto}h1{font-size:29px}</style>',
        f'<h1>{e(labels["reference"])} vs {e(labels["candidate"])}</h1>',
        f'<p>{data["review_count"]:,} matched reviews across {len(data["games"])} frozen games. The experiment has {data["document_count"]:,} documents; split reviews are pooled back into one review representation before clustering.</p>',
        '<p>Saved experimental metadata fields: '+e(kept)+'. '+e(data['generation_comparison']['note'])+'</p>']
    for label,path in links.items():
        pieces.append(f'<p><a href="{e(path,quote=True)}">{e(label)}</a></p>')
    pieces.append(f'<h2>Matched-panel results</h2><table><tr><th>Metric · median across games</th><th>{e(labels["reference"])}</th><th>{e(labels["candidate"])}</th><th>Matched games</th></tr>')
    for name,item in data['summary'].items():
        if not isinstance(item,dict) or 'reference' not in item:
            continue
        pieces.append(f'<tr><td>{e(name.replace("_"," "))}</td><td>{number(item["reference"])}</td><td>{number(item["candidate"])}</td><td>{item["games"]}</td></tr>')
    pieces.append('</table><p>Length association is the group-count-adjusted fraction of log-character-count variance separated by clusters, not embedding variance or semantic accuracy. Length-only prediction uses three held-out folds and balanced accuracy (chance: 0.50 at k=2, 0.25 at k=4). Prediction summaries use only games measurable in both variants; tiny groups are not assigned invented scores.</p><img src="length-comparison.png" alt="Historical and new cluster length association by game">')
    pieces.append('<h2>Review neighborhoods and partitions</h2><p>Top-10 overlap describes within-game review neighbors, with self excluded and ties broken by review ID. ARI compares original proposed memberships and is invariant to cluster numbering. Neither movement nor lower length association establishes semantic improvement.</p><div class="scroll"><table><tr><th>Game</th><th>Median matched-review cosine</th><th>Mean review-neighbor overlap</th><th>k=2 ARI</th><th>k=4 ARI</th></tr>')
    for game in data['games']:
        pieces.append(f'<tr><td>{e(game["title"])}</td><td>{number(game["matched_review_cosine"]["median"])}</td><td>{game["mean_review_top10_overlap"]:.1%}</td><td>{number(game["cuts"]["2"]["adjusted_rand"])}</td><td>{number(game["cuts"]["4"]["adjusted_rand"])}</td></tr>')
    pieces.append('</table></div>')
    for game in data['games']:
        pieces.append(f'<details><summary>{e(game["title"])} · {game["review_count"]} reviews</summary><table><tr><th>Cut</th><th>{e(labels["reference"])} counts</th><th>{e(labels["candidate"])} counts</th><th>{e(labels["reference"])} length association</th><th>{e(labels["candidate"])} length association</th></tr>')
        for k,cut in game['cuts'].items():
            pieces.append(f'<tr><td>k={k}</td><td>{e(str(cut["reference_counts"]))}</td><td>{e(str(cut["candidate_counts"]))}</td><td>{number(cut["reference_length"])}</td><td>{number(cut["candidate_length"])}</td></tr>')
        pieces.append('</table><p>Median pairwise review cosine: '+number((game['reference_geometry']['pairwise_cosine'] or {}).get('median'))+' → '+number((game['candidate_geometry']['pairwise_cosine'] or {}).get('median'))+'. Pair-distance versus log-length-difference Spearman: '+number(game['reference_geometry']['pair_distance_vs_log_length_difference_spearman'])+' → '+number(game['candidate_geometry']['pair_distance_vs_log_length_difference_spearman'])+'.</p></details>')
    if data.get('pairs'):
        pieces.append('<h2>Fixed semantic review-pair checks</h2><p>These are provisional subject relationships, not a semantic accuracy benchmark. Ranks are within the same game, exclude self and break ties by review ID. Shared cluster membership does not distinguish subject from opinion.</p>')
        for pair in data['pairs']:
            pieces.append('<details><summary>'+e(pair['id'])+'</summary><p>'+e(pair['relationship_to_check'])+'</p>')
            for review in pair['reviews']:
                pieces.append(f'<p>Review {review["review_id"]} · {review["characters"]} characters</p><pre>{e(review["excerpt"])}</pre>')
            pieces.append('<table><tr><th>Variant</th><th>Pair cosine</th><th>Second review rank from first</th><th>First review rank from second</th><th>Same k=2 cluster</th><th>Same k=4 cluster</th></tr>')
            for key in ('reference','candidate'):
                observation = pair[key]
                pieces.append(f'<tr><td>{e(labels[key])}</td><td>{observation["cosine"]:.4f}</td><td>{observation["rank_second_from_first"]}</td><td>{observation["rank_first_from_second"]}</td><td>{observation["same_cluster"]["2"]}</td><td>{observation["same_cluster"]["4"]}</td></tr>')
            pieces.append('</table></details>')
    pieces.append('<details><summary>Generation verification and template difference</summary><pre>'+e(json.dumps(data['generation_comparison'],indent=2))+'</pre></details>')
    pieces.append('<details><summary>Saved experimental template and model</summary><pre>'+e(data['experiment']['template_text'])+'</pre><pre>'+e(json.dumps(data['experiment']['model'],indent=2))+'</pre></details><p><a href="metrics.json">Full metrics JSON</a> · <a href="manifest.json">Provenance manifest</a></p></html>')
    return ''.join(pieces)


def build_comparison(args):
    reference,old,old_cohort = load_run(args.reference)
    candidate,new,new_cohort = load_run(args.candidate)
    signature = lambda frozen:[(game['appid'],game['review_ids']) for game in frozen['games']]
    if signature(old_cohort) != signature(new_cohort) or old_cohort['selection'] != new_cohort['selection']:
        raise ValueError('Embedding comparison requires identical frozen game/review membership and groups')
    keys = ('backend','clusters','min_reviews','min_cluster_size','min_silhouette','seeds','max_iterations')
    if any(old['configuration'].get(key)!=new['configuration'].get(key) for key in keys):
        raise ValueError('Embedding comparison requires identical clustering settings')
    context = generation_comparison(old,new)
    if args.require_matched_generation and not context['matched']:
        raise ValueError('Comparison requires matching recorded model, source snapshots and preparation settings')
    pairs = json.loads(args.pairs.read_text())['pairs'] if args.pairs else []
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest = {'format_version':1,'kind':'embedding_variant_comparison','status':'running','started_at':utc_now(),
        'inputs':{'reference':{'directory':str(reference),'manifest_sha256':sha256_file(reference/'manifest.json')},
                  'candidate':{'directory':str(candidate),'manifest_sha256':sha256_file(candidate/'manifest.json')}},
        'generation_comparison':context,
        'implementation_sha256':sha256_file(ROOT/'compare_embedding_variants.py')}
    write_manifest(output,manifest)
    try:
        old_length_path,old_length = length_metrics(args.reference_length,reference,output/'historical-length')
        new_length_path,new_length = length_metrics(args.candidate_length,candidate,output/'candidate-length')
        old_by_id = {game['appid']:game for game in old_length['games']}
        new_by_id = {game['appid']:game for game in new_length['games']}
        extraction = Path(new['input']['run_directory'])
        imported,frozen = pool.load_inputs(extraction)
        if frozen['games'] != new_cohort['games'] or frozen['selection'] != new_cohort['selection']:
            raise ValueError('Candidate extraction must match its cluster cohort')
        source_path = pool.input_path(extraction,imported['generation_sources']['file'])
        if sha256_file(source_path) != imported['generation_sources']['file_sha256']:
            raise ValueError('Generation source snapshot checksum mismatch')
        sources = json.loads(source_path.read_text())
        data = {'format_version':1,'experiment':sources['recipe'],'document_count':imported['summary']['document_count'],
            'review_count':imported['summary']['review_count'],'games':[],'summary':{},
            'labels':{'reference':args.reference_label,'candidate':args.candidate_label},'generation_comparison':context,'pairs':[]}
        for old_record,new_record,game in zip(old['games'],new['games'],old_cohort['games']):
            appid = game['appid']
            if old_record['appid'] != appid or new_record['appid'] != appid:
                raise ValueError('Cluster game order differs from cohort')
            ids,left = load_reviews(reference,old_record,game)
            new_game = next(item for item in new_cohort['games'] if item['appid']==appid)
            other_ids,right = load_reviews(candidate,new_record,new_game)
            if not np.array_equal(ids,other_ids) or left.shape != right.shape:
                raise ValueError('Review IDs or embedding widths differ')
            text = {item['review_id']:item['text'] or '' for item in sources['games'][str(appid)]['reviews']}
            lengths = np.asarray([len(text[rid].strip()) for rid in ids])
            reference_geometry,left_dist = geometry_summary(left,lengths)
            candidate_geometry,right_dist = geometry_summary(right,lengths)
            before,after = nearest(left_dist,ids),nearest(right_dist,ids)
            overlap = [len(set(a)&set(b))/len(a) if len(a) else 1. for a,b in zip(before,after)]
            item = {'appid':appid,'title':old_by_id[appid]['title'],'review_count':len(ids),
                'matched_review_cosine':length_audit.quantiles(np.clip(np.sum(left*right,axis=1),-1,1)),
                'mean_review_top10_overlap':float(np.mean(overlap)),
                'reference_geometry':reference_geometry,'candidate_geometry':candidate_geometry,'cuts':{},
                'reference_pc1_length':(old_by_id[appid].get('embedding_length') or {}).get('absolute_spearman_pc1_vs_chars'),
                'candidate_pc1_length':(new_by_id[appid].get('embedding_length') or {}).get('absolute_spearman_pc1_vs_chars')}
            partition_labels = {}
            for k in ('2','4'):
                _,a,_ = load_partition(reference,old_record['cuts'][k],ids,int(k))
                _,b,_ = load_partition(candidate,new_record['cuts'][k],ids,int(k))
                partition_labels[k] = (a,b)
                before_cut,after_cut = old_by_id[appid]['cuts'][k],new_by_id[appid]['cuts'][k]
                item['cuts'][k] = {'adjusted_rand':adjusted_rand(a,b),'reference_counts':np.bincount(a).tolist(),
                    'candidate_counts':np.bincount(b).tolist(),'reference_length':before_cut['log_chars']['adjusted_eta2'],
                    'candidate_length':after_cut['log_chars']['adjusted_eta2'],
                    'reference_positive_length':before_cut['recommended_only_log_chars']['adjusted_eta2'],
                    'candidate_positive_length':after_cut['recommended_only_log_chars']['adjusted_eta2'],
                    'reference_length_cv':before_cut['length_only_cv'].get('balanced_accuracy'),
                    'candidate_length_cv':after_cut['length_only_cv'].get('balanced_accuracy')}
            for spec in pairs:
                if spec['appid'] != appid:
                    continue
                if len(spec['review_ids'])!=2 or not set(spec['review_ids']).issubset(ids.tolist()):
                    raise ValueError('Semantic pair must contain two reviews from its frozen game')
                first,second = [int(np.flatnonzero(ids==rid)[0]) for rid in spec['review_ids']]
                check = {**spec,'reviews':[{'review_id':int(ids[index]),'characters':int(lengths[index]),'excerpt':text[int(ids[index])][:1200]} for index in (first,second)]}
                for side,(key,distances) in enumerate((('reference',left_dist),('candidate',right_dist))):
                    def rank(query,other):
                        order = np.lexsort((ids,distances[query]))
                        return int(np.flatnonzero(order[order!=query]==other)[0])+1
                    check[key] = {'cosine':float(1-distances[first,second]),
                        'rank_second_from_first':rank(first,second),'rank_first_from_second':rank(second,first),
                        'same_cluster':{k:bool(labels[side][first]==labels[side][second]) for k,labels in partition_labels.items()}}
                data['pairs'].append(check)
            data['games'].append(item)
        for k in ('2','4'):
            for key in ('length','positive_length','length_cv'):
                pairs = [(game['cuts'][k]['reference_'+key],game['cuts'][k]['candidate_'+key]) for game in data['games']]
                pairs = [(a,b) for a,b in pairs if a is not None and b is not None]
                data['summary'][f'k{k}_{key}'] = {'reference':float(np.median([a for a,b in pairs])) if pairs else None,
                    'candidate':float(np.median([b for a,b in pairs])) if pairs else None,'games':len(pairs),
                    'candidate_lower':sum(b<a for a,b in pairs)}
        pairs = [(game['reference_pc1_length'],game['candidate_pc1_length']) for game in data['games']]
        pairs = [(a,b) for a,b in pairs if a is not None and b is not None]
        data['summary']['pc1_length_correlation'] = {'reference':float(np.median([a for a,b in pairs])) if pairs else None,
            'candidate':float(np.median([b for a,b in pairs])) if pairs else None,'games':len(pairs)}
        data['summary']['mean_review_top10_overlap'] = float(np.mean([game['mean_review_top10_overlap'] for game in data['games']]))
        import os as _os
        _os.environ.setdefault('MPLCONFIGDIR','/private/tmp/steam-review-analysis-mpl')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(1,2,figsize=(13,6.5),constrained_layout=True)
        y = np.arange(len(data['games']))
        for ax,k in zip(axes,('2','4')):
            left = [game['cuts'][k]['reference_length'] for game in data['games']]
            right = [game['cuts'][k]['candidate_length'] for game in data['games']]
            for index,(a,b) in enumerate(zip(left,right)):
                if a is not None and b is not None:
                    ax.plot([a,b],[index,index],color='#acbbb6')
            ax.scatter([value if value is not None else np.nan for value in left],y,label=data['labels']['reference'],color='#738394',s=35)
            ax.scatter([value if value is not None else np.nan for value in right],y,label=data['labels']['candidate'],color='#117f78',s=35)
            ax.set(yticks=y,yticklabels=[game['title'][:38] for game in data['games']] if k=='2' else [],
                   xlabel='Adjusted cluster / log-length association',title=f'k={k}',xlim=(-.05,1))
            ax.invert_yaxis()
            ax.legend(fontsize=9)
        fig.savefig(output/'length-comparison.png',dpi=150)
        plt.close(fig)
        write_json(output/'metrics.json',data)
        link = lambda path:Path(os.path.relpath(path,output)).as_posix()
        links = {'Inspect and switch cluster evidence':link(args.cluster_report.resolve(strict=True))} if args.cluster_report else {}
        links.update({args.reference_label+' length audit':link(old_length_path/'index.html'),args.candidate_label+' length audit':link(new_length_path/'index.html')})
        manifest['related_reports'] = []
        for spec in args.related_report:
            label,separator,filename = spec.partition('=')
            if not separator or not label.strip():
                raise ValueError('Related reports must use LABEL=PATH')
            path = Path(filename).expanduser().resolve(strict=True)
            if not path.is_file():
                raise ValueError('Related report must be a file')
            links[label] = link(path)
            manifest['related_reports'].append({'label':label,'file':str(path),'file_sha256':sha256_file(path)})
        (output/'index.html').write_text(render(data,links),encoding='utf-8')
        manifest['length_audits'] = {name:{'directory':str(path),'manifest_sha256':sha256_file(path/'manifest.json')}
                                   for name,path in (('reference',old_length_path),('candidate',new_length_path))}
        manifest['files'] = {name:sha256_file(output/name) for name in ('metrics.json','index.html','length-comparison.png')}
        manifest['summary'] = data['summary']
        if args.pairs:
            manifest['pairs'] = {'file':str(args.pairs.resolve()),'file_sha256':sha256_file(args.pairs)}
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest['status'],manifest['error'] = 'failed',f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['finished_at'] = utc_now()
        write_manifest(output,manifest)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--reference-length',type=Path)
    parser.add_argument('--candidate-length',type=Path)
    parser.add_argument('--cluster-report',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference-label',default='Historical')
    parser.add_argument('--candidate-label',default='Experiment')
    parser.add_argument('--require-matched-generation',action='store_true',help='Require recorded model, source snapshots and preparation settings to match')
    parser.add_argument('--pairs',type=Path,help='Provisional semantic review-pair checklist')
    parser.add_argument('--related-report',action='append',default=[],help='Additional local report link, LABEL=PATH')
    return parser.parse_args(argv)


if __name__ == '__main__':
    print(build_comparison(parse_args()))
