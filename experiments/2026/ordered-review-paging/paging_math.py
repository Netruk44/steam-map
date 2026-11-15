"""Source-preserving packing of existing snippets; ordering never edits source text."""
import hashlib
import random
import numpy as np

SEPARATOR='\n\n-----\n\n'


def unit(v):
    v=np.asarray(v,dtype=float)
    norm=np.sqrt(np.einsum('...d,...d->...',v,v,optimize=False))
    if not np.isfinite(v).all() or np.any(norm<=0):raise ValueError('Invalid vector')
    return v/np.expand_dims(norm,-1)


def order_snippets(rows,vectors,method,seed,appid):
    """Canonical IDs break ties; fix PCA sign using the largest absolute loading."""
    if len(rows)!=len(vectors):raise ValueError('Snippet/vector membership differs')
    canonical=sorted(range(len(rows)),key=lambda i:rows[i]['id'])
    metadata={'method':method,'seed':seed}
    if method=='shuffle':
        state=int.from_bytes(hashlib.sha256(f'{seed}:snippet-page-order:{appid}'.encode()).digest(),'big')
        random.Random(state).shuffle(canonical)
        return canonical,metadata
    if method!='pca1':raise ValueError('Unknown ordering')
    from sklearn.decomposition import PCA
    x=unit(np.asarray(vectors)[canonical])
    if len(rows)<2 or np.all(x==x[0]):
        scores=np.zeros(len(rows));explained=0.;loadings=np.zeros(x.shape[1])
    else:
        fit=PCA(n_components=1,svd_solver='full').fit(x)
        loadings=fit.components_[0]
        if loadings[np.argmax(np.abs(loadings))]<0:loadings=-loadings
        scores=np.einsum('id,d->i',x-fit.mean_,loadings,optimize=False)
        explained=float(fit.explained_variance_ratio_[0])
    metadata.update(explained_variance_fraction=explained,scores={rows[i]['id']:float(score) for i,score in zip(canonical,scores)},
                    sign_policy='Largest-absolute loading positive; ID ties ascending',solver='full',
                    observation_weights='One observation per source snippet; repeated text/long reviews retain multiplicity')
    return sorted(canonical,key=lambda i:(metadata['scores'][rows[i]['id']],rows[i]['id'])),metadata


def pack(rows,order,target):
    if target<=0 or sorted(order)!=list(range(len(rows))):raise ValueError('Invalid budget or non-permutation order')
    pages=[];pending=[];tokens=0
    def flush():
        nonlocal pending,tokens
        if pending:
            pages.append({'snippet_ids':[r['id'] for r in pending],
                          'body':SEPARATOR.join(r['text'] for r in pending),
                          'source_tokens':tokens,'oversize':tokens>target})
        pending=[];tokens=0
    for index in order:
        row=rows[index];count=row['content_tokens']
        if count<0:raise ValueError('Negative token count')
        if pending and tokens+count>target:flush()
        pending.append(row);tokens+=count
        if tokens>=target:flush()
    flush()
    if any(p['oversize'] and len(p['snippet_ids'])!=1 for p in pages):raise ValueError('Oversize snippet must stand alone')
    return pages


def validate_sources(cases,rows,pages):
    by_id={r['id']:r for r in rows}
    if len(by_id)!=len(rows):raise ValueError('Duplicate snippet IDs')
    seen=[key for page in pages for key in page['snippet_ids']]
    if sorted(seen)!=sorted(by_id):raise ValueError('Snippet omitted or repeated')
    if any(page['body']!=SEPARATOR.join(by_id[key]['text'] for key in page['snippet_ids']) for page in pages):
        raise ValueError('Page altered its snippets')
    coverage={cid:[] for cid in cases}
    for r in rows:
        if r['case_id'] not in cases or r['text']!=cases[r['case_id']]['text'][r['start']:r['end']]:raise ValueError('Source text changed')
        coverage[r['case_id']].append((r['start'],r['end']))
    for cid,spans in coverage.items():
        pos=0
        for start,end in sorted(spans):
            if start!=pos or end<=start:raise ValueError('Missing/overlapping source span')
            pos=end
        if pos!=len(cases[cid]['text']):raise ValueError('Source coverage differs')


def page_weights(rows,pages):
    """A review-mass scalar is an approximation after joint encoding, not equal-review recovery."""
    by_id={r['id']:r for r in rows};totals={}
    for r in rows:totals[r['case_id']]=totals.get(r['case_id'],0)+r['content_tokens']
    if any(n<=0 for n in totals.values()):raise ValueError('Zero source token mass')
    mass=[sum(by_id[key]['content_tokens']/totals[by_id[key]['case_id']] for key in p['snippet_ids']) for p in pages]
    if not np.isclose(sum(mass),len(totals)):raise ValueError('Review mass changed')
    return {'tokens':[p['source_tokens'] for p in pages],'review_mass_approx':mass}


def coherence(rows,pages,vectors):
    """Only cross-review snippet pairs; repeated text across review IDs retains its frequency."""
    index={r['id']:i for i,r in enumerate(rows)};v=unit(vectors);scores=[];perpage=[]
    for page in pages:
        indices=[index[key] for key in page['snippet_ids']];values=[]
        for offset,i in enumerate(indices):
            for j in indices[offset+1:]:
                if rows[i]['case_id']!=rows[j]['case_id']:
                    values.append(float(np.einsum('d,d->',v[i],v[j],optimize=False)))
        scores.extend(values);perpage.append(float(np.mean(values)) if values else None)
    return {'cross_review_pairs':len(scores),'pair_weighted_mean':float(np.mean(scores)) if scores else None,
            'page_mean':float(np.mean([v for v in perpage if v is not None])) if scores else None,
            'per_page':perpage,'scope':'In-sample ordering diagnostic in the same embeddings used for PCA; not semantic accuracy. Only pairs from different source reviews.'}
