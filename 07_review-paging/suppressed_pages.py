#!/usr/bin/env python3
"""Length-suppressed ordering, original-text pages, matched prior packing controls."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
sys.path.insert(0,str(REPO/'12_plotly-map'));sys.path.insert(0,str(REPO/'08_length-correction'))
from prepare_bounded_map import save,sha
from paging_math import unit,order_snippets,pack,page_weights,validate_sources,coherence
from length_math import transform

CORRECTIONS=['length_full','length_regression','leace_bins']
PREVIOUS=ROOT/'outputs/ordered-pages-v1'
CORRECTION_BASE=REPO/'08_length-correction/outputs/length-v1'
DEFAULT_OUTPUT=REPO/'12_plotly-map/outputs/suppressed-pages-v1'


def load(p):return json.loads(Path(p).read_bytes())


def check_verified(base):
    verification=load(base/'report/verification.json');manifest=base/'report/manifest.json'
    if verification['status']!='verified' or verification['manifest_sha256']!=sha(manifest):raise ValueError('Requires a verified source experiment')
    for p,digest in load(manifest)['inputs'].items():
        if sha(p)!=digest:raise ValueError('Source report input changed: '+p)


def fit_from_archive(archive,method):
    fit={k.split('__',1)[1]:archive[k] for k in archive.files if k.startswith(method+'__')}
    if not fit:raise ValueError('Missing fitted correction')
    fit['kind']='regression' if method=='length_regression' else 'projection'
    if fit['kind']=='projection':fit['alpha']=1.
    return fit


def prepare(previous,correction_base,output):
    if output.exists():raise ValueError('Use a new output directory')
    check_verified(previous);check_verified(correction_base)
    old=load(previous/'plan.json');old_embed=load(previous/'embeddings/plan.json');cp=load(correction_base/'plan.json')
    if sha(ROOT/'paging_math.py')!=old['implementation_sha256']['paging_math.py'] or sha(REPO/'08_length-correction/length_math.py')!=cp['implementation_sha256']['length_math.py']:raise ValueError('Frozen paging/correction implementation differs')
    source=Path(old['source_base']);se=load(source/'embeddings/plan.json');cases={c['id']:c for c in se['panel']['cases']}
    # A full-population correction is reused unchanged; the page source bank stays the pilot.
    full=load(Path(cp['source_base'])/'embeddings/plan.json');fullcases={c['id']:c for c in full['panel']['cases']}
    if se['model']!=full['model'] or se['model']!=old_embed['model'] or old['template_text']!=full['template_text']:raise ValueError('Embedding recipes differ')
    for cid,c in cases.items():
        if fullcases[cid]!=c or full['mappings']['sections'][cid]!=se['mappings']['sections'][cid]:raise ValueError('Pilot not an unchanged correction-bank subset')
    raw=np.load(source/'embeddings/embeddings.npz',allow_pickle=False);lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
    corrections=np.load(correction_base/'fits/sections.npz',allow_pickle=False)
    output.mkdir(parents=True);(output/'implementation').mkdir();(output/'fits').mkdir();(output/'embeddings/implementation').mkdir(parents=True);(output/'embeddings/vectors').mkdir()
    shutil.copy2(correction_base/'fits/sections.npz',output/'fits/sections.npz')
    implementation={}
    sources={'suppressed_pages.py':ROOT/'suppressed_pages.py','suppressed_maps.py':ROOT/'suppressed_maps.py',
             'suppressed_map_viewer.js':ROOT/'suppressed_map_viewer.js','verify_suppressed_pages.py':ROOT/'verify_suppressed_pages.py',
             'paging_math.py':ROOT/'paging_math.py','length_math.py':REPO/'08_length-correction/length_math.py'}
    for name,path in sources.items():shutil.copy2(path,output/'implementation'/name);implementation[name]=sha(path)
    for name in ['qwen3_model.py','embed_split_reviews.py']:shutil.copy2(previous/'embeddings/implementation'/name,output/'embeddings/implementation'/name)
    games=[];documents={};mappings={};snippets=old['snippets']
    for oldgame in old['games']:
        app=oldgame['appid'];ids=set(oldgame['ordered_case_ids']);rows=[r for r in snippets if r['case_id'] in ids]
        vectors=np.stack([lookup[r['document_id']] for r in rows]);tokens=np.asarray([r['content_tokens'] for r in rows],float)
        record={k:oldgame[k] for k in ['appid','title','anchor','ordered_case_ids','snippets']};record['arms']={}
        for method in CORRECTIONS:
            corrected=transform(vectors,tokens,fit_from_archive(corrections,method),normalize=True)
            order,metadata=order_snippets(rows,corrected,'pca1',0,app);pages=pack(rows,order,old['target_source_tokens'])
            validate_sources({cid:cases[cid] for cid in ids},rows,pages);weights=page_weights(rows,pages)
            for i,page in enumerate(pages):
                text=old['template_text'].replace('{content}',page['body']);key=hashlib.sha256(text.encode()).hexdigest()
                documents[key]={'id':key,'text':text,'content_text':page['body']}
                page.update(page_index=i,document_id=key,review_mass_approx=weights['review_mass_approx'][i],
                            distinct_reviews=len({r['case_id'] for r in rows if r['id'] in page['snippet_ids']}))
            values=[metadata['scores'][r['id']] for r in rows]
            metadata.update(correction=method,normalization='Normalize corrected snippet before fitting PCA',
                spearman_score_vs_token_length=float(spearmanr(values,tokens).statistic) if len(set(values))>1 and len(set(tokens))>1 else None)
            comparable={name:coherence(rows,g['pages'],corrected) for name,g in oldgame['arms'].items()}
            record['arms'][method]={'ordering':metadata,'pages':pages,'coherence_original':coherence(rows,pages,vectors),
                'coherence_suppressed':coherence(rows,pages,corrected),'previous_orders_in_same_suppressed_geometry':comparable}
            mappings.setdefault(method,{})[str(app)]=[{'document_id':p['document_id'],'content_tokens':p['source_tokens']} for p in pages]
        games.append(record);print('Prepared corrected orders:',app,oldgame['title'],flush=True)
    pins={str(p):sha(p) for p in [previous/'plan.json',previous/'embeddings/plan.json',previous/'embeddings/embeddings.npz',
          previous/'analysis/results.json',previous/'analysis/profiles.npz',previous/'report/verification.json',
          correction_base/'plan.json',correction_base/'fits/sections.npz',correction_base/'report/verification.json',
          source/'embeddings/plan.json',source/'embeddings/embeddings.npz',source/'analysis/metrics.json']}
    plan={'kind':'suppressed_order_original_text_pages','previous_paging':str(previous),'correction_base':str(correction_base),'source_base':str(source),
        'source_reviews':old['source_reviews'],'source_snippets':old['source_snippets'],'target_source_tokens':old['target_source_tokens'],
        'games':games,'snippets':snippets,'template_text':old['template_text'],'corrections':CORRECTIONS,
        'upstream_pins':pins,'implementation_sha256':implementation,
        'runtime':{n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn','umap-learn']},
        'scope':'Identical 50-review pilot membership and original snippet text as prior paging. Frozen full-bank correction fits reused only to order snippets within each game by PCA1. The same greedy soft token budget, separators, template and model are reused. Fresh page vectors receive no post-embedding length correction. Old page vectors/profiles reused exactly. Correction evaluation games retained for a separately labeled ranking view. Coherence is in-sample, and geometries are compared only within themselves. Pages cannot be resampled as independent source reviews.'}
    save(output/'plan.json',plan)
    ep={'kind':'suppressed_order_page_embeddings','status':'prepared','model':se['model'],'template_text':old['template_text'],
        'documents':sorted(documents.values(),key=lambda d:d['id']),'mappings':mappings,'upstream_pins':{**pins,str(output/'plan.json'):sha(output/'plan.json')},
        'implementation_sha256':{name:sha(output/'embeddings/implementation'/name) for name in ['qwen3_model.py','embed_split_reviews.py']}}
    save(output/'embeddings/plan.json',ep)
    # Run only the already-tested tokenizer preflight in its existing environment.
    module_spec=importlib.util.spec_from_file_location('old_page_helpers',ROOT/'run.py');module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    subprocess.run([str(REPO/'02_embeddingdataset/.venv/bin/python'),'-c',module.TOKEN_WORKER,str(output)],check=True)
    reused=0;reused_by_source={}
    for key in documents:
        for bank in [previous,source]:
            src=bank/'embeddings/vectors'/(key+'.npy')
            if not src.exists():continue
            meta=load(src.with_suffix('.json'))
            if sha(src)!=meta['vector_sha256']:raise ValueError('Cached vector changed')
            dest=output/'embeddings/vectors'/src.name;shutil.copy2(src,dest)
            save(dest.with_suffix('.json'),{**meta,'reuse_origin':{'file':str(src),'sha256':sha(src)}})
            reused+=1;reused_by_source[str(bank)]=reused_by_source.get(str(bank),0)+1;break
    summary={'status':'prepared','source_reviews':old['source_reviews'],'source_snippets':old['source_snippets'],
        'unique_inputs':len(documents),'cached_inputs':reused,'fresh_inputs':len(documents)-reused,
        'page_occurrences':{m:sum(len(g['arms'][m]['pages']) for g in games) for m in CORRECTIONS},'cache_sources':reused_by_source}
    save(output/'preparation-summary.json',summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--previous',type=Path,default=PREVIOUS);p.add_argument('--correction-base',type=Path,default=CORRECTION_BASE);p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    a=p.parse_args();print(json.dumps(prepare(a.previous.resolve(),a.correction_base.resolve(),a.output.absolute()),indent=2))
