#!/usr/bin/env python3
"""Combine same-panel cluster evidence, reliability and a small review-pair checklist."""

import argparse
import contextlib
import csv
import json
from pathlib import Path
import sys

import numpy as np

import cluster_diagnostics as diagnostic
import pool
from report import read_text
import sqlite_helpers
from run import ROOT, sha256_file, utc_now, write_json, write_manifest


def build_comparison(args):
    runs=[]
    reference=None
    names=set()
    embedding_variants=getattr(args,'embedding_variants',False)
    labels=getattr(args,'label',None)
    if labels and (not embedding_variants or len(labels)!=len(args.input)):
        raise ValueError('Supply one --label per --input with --embedding-variants')
    if embedding_variants and args.stability:
        raise ValueError('Embedding variants currently require separate stability reports; one stability input cannot describe multiple recipes')
    reference_configuration=None
    for index,path in enumerate(args.input):
        path=path.expanduser().resolve(strict=True)
        manifest=json.loads((path/"manifest.json").read_text())
        if manifest.get("status")!="complete":raise ValueError("All input runs must be complete")
        frozen=json.loads((path/"cohort.json").read_text())
        if sha256_file(path/"cohort.json")!=manifest["cohort"]["file_sha256"]:raise ValueError("Cohort checksum mismatch")
        if reference is not None:
            if embedding_variants:
                signature=lambda value:{'include_descriptions':value['include_descriptions'],'selection':value['selection'],
                    'games':[{'appid':game['appid'],'review_ids':game['review_ids']} for game in value['games']]}
                if signature(frozen)!=signature(reference):raise ValueError('Embedding variants must preserve exactly the same game/review IDs and groups')
            elif frozen!=reference:raise ValueError("All comparison inputs must share exactly the same frozen panel")
        reference=frozen
        backend=manifest["configuration"].get("backend","average-linkage")
        name=(labels[index] if labels else path.name) if embedding_variants else backend
        if backend not in {"average-linkage","ward","spherical-kmeans"} or not name.strip() or name in names:raise ValueError("Use unique labels and supported backends")
        if embedding_variants:
            keys=('backend','clusters','min_reviews','min_cluster_size','min_silhouette','seeds','max_iterations')
            configuration={key:manifest['configuration'].get(key) for key in keys}
            if reference_configuration is not None and configuration!=reference_configuration:
                raise ValueError('Embedding-variant comparisons require the same clustering configuration')
            reference_configuration=configuration
        names.add(name);runs.append((name,path,manifest))
    initial=args.initial_backend or ("spherical-kmeans" if "spherical-kmeans" in names else runs[0][0])
    if initial not in names:raise ValueError("Initial backend must exist")
    output=args.output.expanduser().resolve();output.mkdir(parents=True,exist_ok=False)
    manifest={"format_version":1,"kind":"local_objective_comparison","status":"running","started_at":utc_now(),
              "inputs":[{"backend":name,"directory":str(path),"manifest_sha256":sha256_file(path/"manifest.json")} for name,path,_ in runs],
              "semantic_quality_status":"Unjudged; evidence and provisional pair checks, not an accuracy benchmark",
              "comparison_kind":"embedding_variants" if embedding_variants else "clustering_objectives",
              "implementation_sha256":{name:sha256_file(ROOT/name) for name in ("compare_cluster_panel.py","cluster_diagnostics.py","cluster_diagnostics.template.html")}}
    write_manifest(output,manifest)
    try:
        variants=[];children=[]
        for index,(name,path,source_manifest) in enumerate(runs):
            child_directory=output/f'variant-{index+1}' if embedding_variants else output/name
            options=["--input",str(path),"--output",str(child_directory),"--excerpt-chars",str(args.excerpt_chars)]
            if args.db:options.extend(["--db",str(args.db)])
            child=diagnostic.build_diagnostics(diagnostic.parse_args(options))
            children.append(child)
            payload=json.loads((child/"clusters.json").read_text())
            variants.append({"name":name,"games":payload["games"],"summary":payload["summary"],"thresholds":payload["thresholds"],
                "embedding_provenance":source_manifest.get('embedding_provenance')})
        root={**payload,"games":variants[0]["games"],"summary":variants[0]["summary"],"thresholds":variants[0]["thresholds"],
              "variants":variants,"initial_backend":initial,"initial_status":"all","initial_appid":3240220 if any(game['appid']==3240220 for game in payload['games']) else payload['games'][0]['appid']}
        if embedding_variants:
            root['variant_label']='Embedding variant'
            root['comparison_note']='Same frozen reviews and clustering settings; embedding inputs differ. Historical model/prompt provenance is incomplete, so this comparison does not isolate the store description as the sole cause.'
            from compare_embedding_variants import generation_comparison
            contexts=[{'reference':runs[0][0],'candidate':name,**generation_comparison(runs[0][2],source)}
                      for name,_,source in runs[1:]]
            root['generation_comparisons']=contexts
            manifest['generation_comparisons']=contexts
            if len(runs)==2:
                context=contexts[0]
                root['generation_comparison']=context
                if context['status']!='historical_provenance_unknown':root['comparison_note']=context['note']
            elif contexts and all(context['matched'] for context in contexts):
                root['comparison_note']='All variants use matched fresh generation: identical recorded model/tokenizer/software, source texts, game fields and preparation settings. Templates differ; runner fingerprints and template differences are recorded in clusters.json. Long-review split boundaries can depend on template length.'
            elif contexts and not any(context['status']=='historical_provenance_unknown' for context in contexts):
                root['comparison_note']='All variants have recorded provenance, but source snapshots, model or preparation settings differ. This is not a template-only comparison; see generation_comparisons in clusters.json.'
        stability_cases={};stability_source=None
        if args.stability:
            stability_root=args.stability.expanduser().resolve(strict=True)
            stability_manifest=json.loads((stability_root/"manifest.json").read_text())
            if stability_manifest.get("status")!="complete":raise ValueError("Stability run must be complete")
            stability_source=Path(stability_manifest["input"]["directory"])
            if not any(name=="spherical-kmeans" and path==stability_source and sha256_file(path/'manifest.json')==stability_manifest['input']['manifest_sha256'] for name,path,_ in runs):
                raise ValueError("Stability source differs from this spherical panel run")
            if sha256_file(stability_root/"stability.json")!=stability_manifest["files"]["stability.json"]:raise ValueError("Stability checksum mismatch")
            stability=json.loads((stability_root/"stability.json").read_text())
            stability_cases={(item['appid'],item['k']):item for item in stability['games'] if item['status']=='complete'}
            for variant in variants:
                if variant['name']=='spherical-kmeans':
                    for game in variant['games']:
                        for k,cut in game['cuts'].items():
                            case=stability_cases.get((game['appid'],int(k)))
                            if case:
                                if [item['count'] for item in cut['proposed']]!=case['reference_counts']:raise ValueError('Stability reference partition differs')
                                cut['stability']={'summary':case['summary']}
            manifest['stability']={'directory':str(stability_root),'manifest_sha256':sha256_file(stability_root/'manifest.json')}
            write_json(output/'stability.json',stability)
        variant_stability_files=[]
        for spec in getattr(args,'variant_stability',[]) or []:
            if not embedding_variants:raise ValueError('--variant-stability requires --embedding-variants')
            label,separator,folder=spec.partition('=')
            if not separator or label not in names:raise ValueError('Variant stability must use an existing LABEL=PATH')
            if any(item['label']==label for item in manifest.get('variant_stability',[])):raise ValueError('Duplicate stability source for variant')
            stability_root=Path(folder).expanduser().resolve(strict=True)
            stability_manifest=json.loads((stability_root/'manifest.json').read_text())
            source_path=next(path for name,path,_ in runs if name==label)
            if (stability_manifest.get('status')!='complete'
                    or Path(stability_manifest['input']['directory']).resolve()!=source_path
                    or stability_manifest['input']['manifest_sha256']!=sha256_file(source_path/'manifest.json')):
                raise ValueError('Variant stability source differs from its cluster run')
            if sha256_file(stability_root/'stability.json')!=stability_manifest['files']['stability.json']:raise ValueError('Stability checksum mismatch')
            stable=json.loads((stability_root/'stability.json').read_text())
            cases={(item['appid'],str(item['k'])):item for item in stable['games'] if item['status']=='complete'}
            variant=next(item for item in variants if item['name']==label)
            for game in variant['games']:
                for k,cut in game['cuts'].items():
                    case=cases.get((game['appid'],k))
                    if case:
                        if [item['count'] for item in cut['proposed']]!=case['reference_counts']:raise ValueError('Variant stability partition differs')
                        cut['stability']={'summary':case['summary']}
            filename=f'stability-variant-{len(variant_stability_files)+1}.json'
            write_json(output/filename,stable)
            variant_stability_files.append(filename)
            manifest.setdefault('variant_stability',[]).append({'label':label,'directory':str(stability_root),
                'manifest_sha256':sha256_file(stability_root/'manifest.json')})
        root['pairs']=[]
        if args.pairs:
            pair_config=json.loads(args.pairs.read_text())
            db=(args.db or Path(reference['source']['path'])).expanduser().resolve(strict=True)
            frozen_by_id={game['appid']:set(game['review_ids']) for game in reference['games']}
            assignment_cache={}
            with contextlib.closing(sqlite_helpers.create_connection(db)) as conn:
                manifest['pair_evidence_database']=sqlite_helpers.snapshot_metadata(conn,db,False)
                for spec in pair_config['pairs']:
                    appid=spec['appid'];ids=spec['review_ids']
                    if len(ids)!=2 or not set(ids)<=frozen_by_id.get(appid,set()):raise ValueError('Pair must contain two reviews from the same frozen panel game')
                    pair={**spec,'reviews':[read_text(conn,appid,review_id,args.excerpt_chars) for review_id in ids], 'observations':[],'stability':{}}
                    if spec['status']=='verify_exact_duplicate':
                        pair['exact_duplicate_verified']=all(review['available'] for review in pair['reviews']) and pair['reviews'][0]['text_sha256']==pair['reviews'][1]['text_sha256']
                        if not pair['exact_duplicate_verified']:raise ValueError('Proposed exact-duplicate pair does not have matching full text')
                    for variant in variants:
                        game=next(game for game in variant['games'] if game['appid']==appid)
                        for k,cut in game['cuts'].items():
                            labels={review_id:item['cluster'] for item in cut['proposed'] for review_id in item['review_ids']}
                            pair['observations'].append({'backend':variant['name'],'k':int(k),'same_cluster':labels.get(ids[0])==labels.get(ids[1]) if all(review_id in labels for review_id in ids) else None})
                    if args.stability:
                        for (case_appid,k),case in stability_cases.items():
                            if case_appid!=appid:continue
                            for kind in ('initial_restart','refit','subsample'):
                                shared,same=0,0
                                for trial in case['trials']:
                                    if trial['kind']!=kind or trial['status']!='complete':continue
                                    key=trial['file']
                                    if key not in assignment_cache:
                                        path=pool.input_path(stability_root,key)
                                        if sha256_file(path)!=trial['file_sha256']:raise ValueError('Stability assignment checksum mismatch')
                                        with np.load(path,allow_pickle=False) as cache:assignment_cache[key]=dict(zip(cache['review_ids'].tolist(),cache['labels'].tolist()))
                                    assigned=assignment_cache[key]
                                    if all(review_id in assigned for review_id in ids):shared+=1;same+=assigned[ids[0]]==assigned[ids[1]]
                                pair['stability'][f'{kind}_k{k}']={'k':k,'shared_trials':shared,'same_cluster':int(same)}
                    root['pairs'].append(pair)
            manifest['pairs']={'file':str(args.pairs.resolve()),'file_sha256':sha256_file(args.pairs)}
        write_json(output/'clusters.json',root)
        write_json(output/'pair-checks.json',{'status':'Provisional semantic checks; exact duplicates verified separately','pairs':root['pairs']})
        for filename in ('game-summary.csv','clusters.csv','review-evidence.csv'):
            all_rows=[]
            for (name,_,_),child in zip(runs,children):
                with (child/filename).open(newline='',encoding='utf-8') as file:
                    all_rows.extend({'backend':name,**row} for row in csv.DictReader(file))
            with (output/filename).open('w',newline='',encoding='utf-8') as file:
                writer=csv.DictWriter(file,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
        for variant in variants:
            for game in variant['games']:
                for cut in game['cuts'].values():
                    for partition in ('proposed','retained'):
                        for item in cut[partition]:item.pop('review_ids',None)
        encoded=json.dumps(root,ensure_ascii=True,allow_nan=False).replace('<','\\u003c')
        (output/'index.html').write_text((ROOT/'cluster_diagnostics.template.html').read_text().replace('__DIAGNOSTIC_DATA__',encoded),encoding='utf-8')
        files=['index.html','clusters.json','pair-checks.json','game-summary.csv','clusters.csv','review-evidence.csv']
        files.extend(variant_stability_files)
        if args.stability:files.append('stability.json')
        manifest['files']={filename:sha256_file(output/filename) for filename in files}
        manifest['summary']={'game_count':len(reference['games']),'backends':[name for name,_,_ in runs], 'pair_checks':len(root['pairs'])}
        manifest['status']='complete'
    except BaseException as exc:
        manifest['status']='failed';manifest['error']=f'{type(exc).__name__}: {exc}';raise
    finally:manifest['finished_at']=utc_now();write_manifest(output,manifest)
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stability',type=Path)
    parser.add_argument('--pairs',type=Path)
    parser.add_argument('--db',type=Path)
    parser.add_argument('--initial-backend')
    parser.add_argument('--embedding-variants',action='store_true',help='Explicitly compare different embeddings with identical frozen review IDs and clustering settings')
    parser.add_argument('--label',action='append',help='One display label per input in embedding-variant mode')
    parser.add_argument('--variant-stability',action='append',help='Per-variant stability output, LABEL=PATH; repeat for each embedding variant')
    parser.add_argument('--excerpt-chars',type=int,default=1200)
    try:output=build_comparison(parser.parse_args(argv))
    except (OSError,ValueError,KeyError) as exc:
        print(f'Panel comparison failed: {exc}',file=sys.stderr);return 1
    print(f'Panel comparison saved to {output/"index.html"}');return 0


if __name__=='__main__':sys.exit(main())
