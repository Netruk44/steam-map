#!/usr/bin/env python3
"""Prepare, embed and compare matched PCA-ordered versus shuffled snippet pages."""
import argparse
import hashlib
import html
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
sys.path.insert(0,str(REPO/'12_plotly-map'))
from prepare_bounded_map import save,sha
from bounded_map_math import cosine_distance,neighbors,overlap
from paging_math import unit,order_snippets,pack,validate_sources,page_weights,coherence

ARMS=[('pca1',0),('shuffle',0),('shuffle',1),('shuffle',2)]
TOKEN_WORKER=r'''
import json,sys
from pathlib import Path
b=Path(sys.argv[1]);sys.path.insert(0,str(b/'embeddings/implementation'))
from embed_split_reviews import load_model_class,save
p=json.loads((b/'embeddings/plan.json').read_bytes());i=p['model']
m=load_model_class(b/'embeddings/implementation/qwen3_model.py')(model_name=i['model_name'],revision=i['resolved_revision'],max_length=i['max_length'],local_files_only=True,load_weights=False)
assert m.get_provenance()==i
for d in p['documents']:
 d['content_tokens']=len(m.tokenize_content(d['content_text']));d['input_tokens']=m.count_document_tokens(d['text'])
 if d['input_tokens']>i['max_length']:raise ValueError('Page exceeds context; no truncation permitted')
save(b/'embeddings/plan.json',p)
print(json.dumps({'documents':len(p['documents']),'maximum_input_tokens':max(d['input_tokens'] for d in p['documents']),'model_weights_loaded':False}))
'''


def load(path):return json.loads(path.read_bytes())


def source_bank(base):
    ep=load(base/'embeddings/plan.json');data=load(base/'analysis/metrics.json')
    if ep['status']!='complete' or sha(base/'embeddings/embeddings.npz')!=ep['embeddings']['sha256']:raise ValueError('Incomplete or changed source bank')
    raw=np.load(base/'embeddings/embeddings.npz',allow_pickle=False)
    lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
    return ep,data,lookup


def prepare(base,output,target):
    if output.exists():raise ValueError('Use a new output directory')
    if target not in [512,1024,2048,4096]:raise ValueError('Unsupported page target')
    ep,data,lookup=source_bank(base);cases={c['id']:c for c in ep['panel']['cases']}
    output.mkdir(parents=True);emb=output/'embeddings';(emb/'implementation').mkdir(parents=True);(emb/'vectors').mkdir()
    for name in ['qwen3_model.py','embed_split_reviews.py']:shutil.copy2(base/'embeddings/implementation'/name,emb/'implementation'/name)
    (output/'implementation').mkdir()
    for name in ['run.py','paging_math.py']:shutil.copy2(ROOT/name,output/'implementation'/name)
    games=[];documents={};mappings={};allrows=[]
    for game in data['games']:
        app=game['appid'];ids=game['ordered_case_ids']
        rows=[{**r,'id':f'{cid}:{r["section_index"]}','case_id':cid} for cid in ids for r in ep['mappings']['sections'][cid]]
        vectors=np.stack([lookup[r['document_id']] for r in rows]);allrows.extend(rows)
        record={'appid':app,'title':game['title'],'anchor':game['anchor'],'ordered_case_ids':ids,'snippets':len(rows),'arms':{}}
        from scipy.stats import spearmanr
        for method,seed in ARMS:
            arm='pca1' if method=='pca1' else f'shuffle-{seed}'
            order,metadata=order_snippets(rows,vectors,method,seed,app);pages=pack(rows,order,target)
            validate_sources({cid:cases[cid] for cid in ids},rows,pages)
            weights=page_weights(rows,pages)
            coh=coherence(rows,pages,vectors)
            for pi,page in enumerate(pages):
                text=ep['template_text'].replace('{content}',page['body']);key=hashlib.sha256(text.encode()).hexdigest()
                documents[key]={'id':key,'text':text,'content_text':page['body']}
                page.update(page_index=pi,document_id=key,review_mass_approx=weights['review_mass_approx'][pi],
                            distinct_reviews=len({rows[i]['case_id'] for i in order if rows[i]['id'] in page['snippet_ids']}))
            if method=='pca1':
                values=[metadata['scores'][r['id']] for r in rows];lengths=[r['content_tokens'] for r in rows]
                metadata['spearman_score_vs_token_length']=float(spearmanr(values,lengths).statistic) if len(set(values))>1 and len(set(lengths))>1 else None
            record['arms'][arm]={'ordering':metadata,'pages':pages,'coherence':coh}
            mappings.setdefault(arm,{})[str(app)]=[{'document_id':p['document_id'],'content_tokens':p['source_tokens']} for p in pages]
        games.append(record);print('Prepared',app,game['title'],len(rows),'snippets',flush=True)
    pins={str(p):sha(p) for p in [base/'embeddings/plan.json',base/'embeddings/embeddings.npz',base/'analysis/metrics.json',base/'analysis/original-space.npz',base/'panel.json']}
    plan={'kind':'ordered_semantic_snippet_pages','source_base':str(base),'target_source_tokens':target,
          'source_reviews':len(cases),'source_snippets':len(allrows),'games':games,'snippets':allrows,
          'upstream_pins':pins,'template_text':ep['template_text'],
          'implementation_sha256':{name:sha(output/'implementation'/name) for name in ['run.py','paging_math.py']},
          'runtime':{n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn']},
          'scope':'PCA1 fitted separately within each game on existing unit snippet vectors; unweighted centered PCA/full SVD, canonical sign and ID tie breaks. Three matched seeded shuffles. Every original snippet occurrence is preserved once per arm. Greedy 512-style soft source-token budget excludes separators/prefix. Oversize snippets stay intact as standalone pages, never truncated. Orders and pages are frozen before embedding. No source database writes. Review-mass page weights are only an approximation; joint encoding cannot recover per-review contributions.'}
    save(output/'plan.json',plan)
    frozen_names=['qwen3_model.py','embed_split_reviews.py']
    save(emb/'plan.json',{'kind':'ordered_snippet_page_embeddings','status':'prepared','model':ep['model'],'template_text':ep['template_text'],
        'documents':sorted(documents.values(),key=lambda d:d['id']),'mappings':mappings,'upstream_pins':{**pins,str(output/'plan.json'):sha(output/'plan.json')},
        'implementation_sha256':{n:sha(emb/'implementation'/n) for n in frozen_names}})
    subprocess.run([str(REPO/'02_embeddingdataset/.venv/bin/python'),'-c',TOKEN_WORKER,str(output)],check=True)
    # Exact-input cache reuse is safe; snippet/source multiplicity is kept in the pages.
    reused=0
    for key in documents:
        src=base/'embeddings/vectors'/(key+'.npy');meta=src.with_suffix('.json')
        if not src.exists():continue
        prior=load(meta)
        if sha(src)!=prior['vector_sha256']:raise ValueError('Source cache differs')
        dest=emb/'vectors'/src.name;shutil.copy2(src,dest)
        save(dest.with_suffix('.json'),{**prior,'reuse_origin':{'file':str(src),'sha256':sha(src)}});reused+=1
    summary={'status':'prepared','source_reviews':len(cases),'snippets':len(allrows),'unique_page_inputs':len(documents),'exact_cache_hits':reused,
             'page_occurrences':{arm:sum(len(g['arms'][arm]['pages']) for g in games) for arm in mappings}}
    save(output/'preparation-summary.json',summary);return summary


def pooled(vectors,weights):
    w=np.asarray(weights,dtype=float)
    if not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:raise ValueError('Invalid pooling weights')
    return unit(np.einsum('i,id->d',w/w.sum(),unit(vectors),optimize=False))


def analyze(output):
    plan=load(output/'plan.json');base=Path(plan['source_base']);ep=load(output/'embeddings/plan.json')
    if ep['status']!='complete':raise ValueError('Embedding generation incomplete')
    for path,digest in {**plan['upstream_pins'],**ep['upstream_pins']}.items():
        if sha(path)!=digest:raise ValueError('Pinned input changed: '+path)
    for name,digest in plan['implementation_sha256'].items():
        if sha(output/'implementation'/name)!=digest or sha(ROOT/name)!=digest:raise ValueError('Experiment implementation changed')
    if sha(output/'embeddings/embeddings.npz')!=ep['embeddings']['sha256']:raise ValueError('Page vectors changed')
    raw=np.load(output/'embeddings/embeddings.npz',allow_pickle=False);lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
    old,data,oldvectors=source_bank(base);case_lookup={c['id']:c for c in old['panel']['cases']}
    references=np.load(base/'analysis/original-space.npz',allow_pickle=False)['vectors'][0]
    apps=[g['appid'] for g in plan['games']];snippets={r['id']:r for r in plan['snippets']};profiles={};checks=0
    for gi,game in enumerate(plan['games']):
        rows=[r for r in plan['snippets'] if r['case_id'] in set(game['ordered_case_ids'])]
        vectors=np.stack([oldvectors[r['document_id']] for r in rows]);source_totals={cid:sum(r['content_tokens'] for r in rows if r['case_id']==cid) for cid in game['ordered_case_ids']}
        controls={'whole_equal':references[0,gi],'sections_equal':references[1,gi],
                  'snippet_token_mean':pooled(vectors,[r['content_tokens'] for r in rows]),
                  'snippet_review_mass':pooled(vectors,[r['content_tokens']/source_totals[r['case_id']] for r in rows])}
        for name,v in controls.items():profiles.setdefault(name,[]).append(v)
        for arm,record in game['arms'].items():
            pages=record['pages'];validate_sources({cid:case_lookup[cid] for cid in game['ordered_case_ids']},rows,pages)
            method='pca1' if arm=='pca1' else 'shuffle';seed=record['ordering']['seed']
            order,metadata=order_snippets(rows,vectors,method,seed,game['appid'])
            replay=pack(rows,order,plan['target_source_tokens'])
            if [p['snippet_ids'] for p in replay]!=[p['snippet_ids'] for p in pages]:raise ValueError('Ordering/page replay differs')
            weights=page_weights(rows,pages);newvectors=np.stack([lookup[p['document_id']] for p in pages])
            for field in ['tokens','review_mass_approx']:
                profiles.setdefault(arm+'/'+field,[]).append(pooled(newvectors,weights[field]))
            checks+=1
    result={'kind':'ordered_page_game_comparison','games':plan['games'],'source_reviews':plan['source_reviews'],'source_snippets':plan['source_snippets'],
            'methods':{},'ordering':{},'comparisons':[],'scope':plan['scope'],
            'verification':{'source_coverage_and_order_replayed':checks,'games':len(apps),'embedding_inputs':len(ep['documents'])},
            'inputs':{str(p):sha(p) for p in [output/'plan.json',output/'embeddings/plan.json',output/'embeddings/embeddings.npz']}}
    for name,values in profiles.items():
        values=np.stack(values);d=cosine_distance(values)
        result['methods'][name]={'top5':neighbors(d,apps,5),'top10':neighbors(d,apps,10),'cosines':(1-d).tolist()}
    reference=result['methods']['whole_equal']['top5']
    for name,row in result['methods'].items():
        row['top5_overlap_whole_mean']=float(np.mean(overlap(reference,row['top5'])))
    for arm in plan['games'][0]['arms']:
        records=[g['arms'][arm] for g in plan['games']]
        vals=[r['coherence']['page_mean'] for r in records if r['coherence']['page_mean'] is not None]
        result['ordering'][arm]={'mean_game_cross_review_page_cosine':float(np.mean(vals)),
                                'pages':sum(len(r['pages']) for r in records),'oversize_pages':sum(p['oversize'] for r in records for p in r['pages'])}
    for weight in ['tokens','review_mass_approx']:
        ordered=result['methods']['pca1/'+weight]['top5']
        for seed in [0,1,2]:
            shuffled=result['methods'][f'shuffle-{seed}/'+weight]['top5']
            result['comparisons'].append({'ordered':'pca1/'+weight,'shuffled':f'shuffle-{seed}/'+weight,
                'top5_overlap':float(np.mean(overlap(ordered,shuffled)))})
    (output/'analysis').mkdir(exist_ok=True)
    np.savez_compressed(output/'analysis/profiles.npz',appids=np.asarray(apps),methods=np.asarray(list(profiles)),vectors=np.stack([np.stack(v) for v in profiles.values()]))
    save(output/'analysis/results.json',result);render(output,result,plan);return result


def render(output,data,plan):
    esc=lambda s:html.escape(str(s),quote=True)
    def table(headers,rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>'
    names={g['appid']:g['title'] for g in data['games']};snips={r['id']:r for r in plan['snippets']}
    body='<h1>Embedding-ordered snippet pages</h1><p>'+f'{data["source_reviews"]:,} matched reviews · {data["source_snippets"]:,} snippets · 63 games · {plan["target_source_tokens"]}-token soft target'+'</p><p>Per-game PCA1 versus three shuffled orders. Identical source snippets, template, token budget and embedding model. Oversize snippets remain intact. Ordering coherence is measured in the embeddings used to choose that order; it is not an independent quality evaluation.</p>'
    body+='<p><a href="../analysis/results.json">Metrics and rankings</a> · <a href="../plan.json">Frozen sources, orders and every page</a></p>'
    body+=table(['Order','Pages','Oversize singleton pages','Mean game page coherence (cross-review pairs)'],[[esc(arm),r['pages'],r['oversize_pages'],f'{r["mean_game_cross_review_page_cosine"]:.4f}'] for arm,r in data['ordering'].items()])
    body+='<p>Token pooling is the primary matched comparison. Review-mass page pooling is only an approximation: scalar weights cannot undo mixing different reviews in one embedding. Unpaged snippet-token and snippet-review-mass controls isolate that change of weights; whole/section equal-review profiles remain references.</p>'
    body+=table(['Profile','Top-five overlap with whole-review equal mean'],[[esc(name),f'{100*r["top5_overlap_whole_mean"]:.1f}%'] for name,r in data['methods'].items()])
    body+=table(['Ordered profile','Shuffle','Top-five overlap'],[[esc(r['ordered']),esc(r['shuffled']),f'{100*r["top5_overlap"]:.1f}%'] for r in data['comparisons']])
    for gi,game in enumerate(data['games']):
        body+='<details id="game-'+str(game['appid'])+'"><summary>'+esc(game['title'])+f' · {len(game["ordered_case_ids"])} reviews / {game["snippets"]} snippets'+'</summary>'
        meta=game['arms']['pca1']['ordering'];rho=meta['spearman_score_vs_token_length']
        body+=f'<p>PCA explained variance: {100*meta["explained_variance_fraction"]:.1f}%. Score/token-length Spearman correlation: '+('undefined' if rho is None else f'{rho:+.3f}')+'. Sign is conventional; inspect absolute correlation.</p>'
        body+=table(['Profile','Original-space top five'],[[esc(name),'<ol>'+''.join('<li>'+esc(names[a])+'</li>' for a in r['top5'][gi])+'</ol>'] for name,r in data['methods'].items()])
        for arm,record in game['arms'].items():
            pages=record['pages'];eligible=[i for i,x in enumerate(record['coherence']['per_page']) if x is not None]
            chosen=list(dict.fromkeys([0,len(pages)//2,len(pages)-1]+([max(eligible,key=lambda i:record['coherence']['per_page'][i]),min(eligible,key=lambda i:record['coherence']['per_page'][i])] if eligible else [])))
            body+='<details><summary>'+esc(arm)+f' · {len(pages)} pages · first/middle/last and coherence extrema</summary>'
            for i in chosen:
                page=pages[i];body+=f'<details><summary>Page {i+1} · {page["source_tokens"]} source tokens · {page["distinct_reviews"]} reviews</summary>'
                for key in page['snippet_ids']:
                    row=snips[key];body+='<p class="small">'+esc(key)+f' · offsets {row["start"]}–{row["end"]}</p><div class="source">'+esc(row['text'])+'</div>'
                body+='</details>'
            body+='</details>'
        body+='</details>'
    body+='<p>'+esc(data['scope'])+'</p>'
    report=output/'report';report.mkdir(exist_ok=True)
    (report/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ordered snippet paging</title><style>'+(REPO/'12_plotly-map/bounded_map.css').read_text()+'</style><main>'+body+'</main></html>')
    save(report/'manifest.json',{'inputs':data['inputs'],'implementation':{n:sha(output/'implementation'/n) for n in ['run.py','paging_math.py']},
                               'files':{'index.html':sha(report/'index.html'),'results.json':sha(output/'analysis/results.json'),'profiles.npz':sha(output/'analysis/profiles.npz')}})


def embed(output):
    frozen=output/'embeddings/implementation'
    sys.path.insert(0,str(frozen))
    spec=importlib.util.spec_from_file_location('frozen_page_embed',frozen/'embed_split_reviews.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.run(output/'embeddings',72)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','embed','analyze']);p.add_argument('--base',type=Path,default=REPO/'12_plotly-map/outputs/bounded-map-v1');p.add_argument('--output',type=Path,default=ROOT/'outputs/ordered-pages-v1');p.add_argument('--target',type=int,default=512)
    a=p.parse_args();start=time.time()
    if a.action=='prepare':r=prepare(a.base.resolve(),a.output.absolute(),a.target)
    elif a.action=='embed':r=embed(a.output.resolve())
    else:r=analyze(a.output.resolve())
    print(json.dumps({'action':a.action,'wall_seconds':time.time()-start,'status':r.get('status','complete')},indent=2))
