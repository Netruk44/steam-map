#!/usr/bin/env python3
"""Fixed subject probes and held-out passage retrieval with distinct source ownership."""
import argparse
import json
from pathlib import Path
import sqlite3
import numpy as np
from analyze_profile_stability import load_bank, save, digest
from split_embedding_math import cosine


def best_distinct(scores, rows, exclude=None, limit=10):
    order=sorted(range(len(rows)),key=lambda i:(-float(scores[i]),rows[i]['case_id'],rows[i]['section_index']))
    seen=set(); result=[]
    for i in order:
        cid=rows[i]['case_id']
        if cid==exclude or cid in seen: continue
        seen.add(cid); result.append({**rows[i],'score':float(scores[i])})
        if len(result)==limit: break
    return result


def build(base):
    ep,lookup=load_bank(base)
    if not ep['include_thinking']: raise ValueError('Thinking embedding phase not yet collected')
    cases={c['id']:c for c in ep['panel']['cases']}; primary=set(ep['primary_case_ids'])
    thinking=json.loads((base/'thinking-subset.json').read_bytes()); thinking_ids={c['id'] for c in thinking['cases']}
    matched=thinking_ids & set(ep['mappings']['thinking']) & set(ep['mappings']['cheap'])
    def bank(condition,ids):
        return [dict(r,case_id=cid,appid=cases[cid]['appid'],title=cases[cid]['title'],review_id=cases[cid]['review_id'],selection_role=cases[cid]['selection_role'])
            for cid in sorted(ids) for r in ep['mappings'][condition][cid]]
    banks={'primary_whole':bank('unsplit',primary),'primary_cheap':bank('cheap',primary),
           'bounded_whole':bank('unsplit',matched),'bounded_cheap':bank('cheap',matched),'bounded_thinking':bank('thinking',matched)}
    bank_vectors={k:np.stack([lookup[r['document_id']] for r in rows]) for k,rows in banks.items() if rows}
    probes=[]
    for q in ep['queries']['rows']:
        matches={}
        for k,rows in banks.items():
            matches[k]=best_distinct(cosine(np.array([lookup[q['document_id']]]),bank_vectors[k])[0],rows) if rows else []
        probes.append({**q,'matches':matches})
    passage_queries=[]
    for case in thinking['cases']:
        cid=case['id']
        if cid not in matched: continue
        item={'case_id':cid,'title':cases[cid]['title'],'selection_role':cases[cid]['selection_role'],'text':cases[cid]['text'],'modes':{}}
        for condition in ('cheap','thinking'):
            query_rows=ep['mappings'][condition][cid]; results=[]
            for q in query_rows:
                matches={k:best_distinct(cosine(np.array([lookup[q['document_id']]]),bank_vectors[k])[0],banks[k],exclude=cid,limit=5)
                    for k in ('primary_whole','primary_cheap')}
                results.append({'query':q,'matches':matches})
            item['modes'][condition]=results
        item['same_boundaries']=[r['end'] for r in ep['mappings']['cheap'][cid]]==[r['end'] for r in ep['mappings']['thinking'][cid]]
        passage_queries.append(item)
    named={}; left='427520-211006656'; right='1472660-209778886'
    for c in ('unsplit','cheap'):
        a=ep['mappings'][c][left]; b=ep['mappings'][c][right]; s=cosine(np.stack([lookup[r['document_id']] for r in a]),np.stack([lookup[r['document_id']] for r in b]))
        named[c]={'left':a,'right':b,'cosines':s.tolist(),'max_cosine':float(s.max())}
    named.update({'left_case_id':left,'right_case_id':right,'left_title':cases[left]['title'],'right_title':cases[right]['title'],
        'scope':'Named Factorio / No Place Like Home diagnostic. Both reviews excluded from primary profiles. This pair does not explain DSP / No Place Like Home.'})
    # Direct DSP/NPLH review evidence, independent of the Factorio diagnostic.
    dsp=[]
    for c in ('unsplit','cheap'):
        a=bank(c,{cid for cid in primary if cases[cid]['appid']==1366540}); b=bank(c,{cid for cid in primary if cases[cid]['appid']==1472660})
        s=cosine(np.stack([lookup[r['document_id']] for r in a]),np.stack([lookup[r['document_id']] for r in b])); seen=set(); pairs=[]
        for u,v in sorted(zip(*np.indices(s.shape).reshape(2,-1)),key=lambda uv:-s[uv]):
            key=(a[u]['case_id'],b[v]['case_id'])
            if key in seen: continue
            seen.add(key); pairs.append({'left':a[u],'right':b[v],'score':float(s[u,v])})
            if len(pairs)==24: break
        dsp.append({'condition':c,'matches':pairs})
    coverage=[]
    for g in json.loads((base/'plan.json').read_bytes())['selection']['games']:
        ids=[cid for cid in primary if cases[cid]['appid']==g['appid']]
        lengths=[len(ep['mappings']['cheap'][cid]) for cid in ids]
        coverage.append({'appid':g['appid'],'title':g['title'],'reviews':len(ids),'sections':sum(lengths),'split_reviews':sum(n>1 for n in lengths),
            'median_source_tokens':float(np.median([ep['mappings']['unsplit'][cid][0]['content_tokens'] for cid in ids]))})
    costs={}
    for mode in ('cheap','thinking'):
        r=json.loads((base/mode/'results.json').read_bytes()); rows={c['id']:c['results']['ids'] for c in r['cases']}
        def cost(ids):
            values=[rows[cid] for cid in ids if cid in rows];statuses={}
            for result in values: statuses[result['status']]=statuses.get(result['status'],0)+1
            return {'statuses':statuses,'seconds':sum(x.get('seconds',x.get('thinking',{}).get('elapsed_seconds',0)) for x in values),
                    'reasoning_tokens':sum(x.get('thinking',{}).get('reasoning_tokens',0) for x in values),
                    'sections':sum(len(x.get('chunks',[])) for x in values)}
        costs[mode]={**cost(list(rows)), 'planned18':cost(thinking_ids), 'matched':cost(matched),
            'ordinary12':cost({cid for cid in thinking_ids if cases[cid]['selection_role']=='primary_uniform'}),
            'difficult6':cost({cid for cid in thinking_ids if cases[cid]['selection_role']!='primary_uniform'})}
    result={'kind':'source_owned_passage_comparisons','scope':'Fixed probes are exploratory, not relevance labels. Return one best passage per distinct review ID; query-source review and every sibling section excluded. Primary corpus is fixed across cheap/thinking passage queries. Bounded comparisons share successful source membership; difficult cases stay out of primary game profiles.',
        'thinking_coverage':{'planned':len(thinking_ids),'matched':len(matched),'failed_or_unmatched_ids':sorted(thinking_ids-matched)},
        'bank_sizes':{k:{'passages':len(v),'reviews':len({r['case_id'] for r in v})} for k,v in banks.items()},'coverage':coverage,'costs':costs,
        'probes':probes,'passage_queries':passage_queries,'named_weak_pair':named,'dsp_nplh':dsp,
        'pins':{'embedding_plan':digest(base/'embeddings/plan.json'),'embedding_vectors':digest(base/'embeddings/embeddings.npz'),
                'script':digest(Path(__file__))}}
    save(base/'analysis/passages.json',result); export_database(base,ep); return result


def export_database(base,ep):
    """Local inspection artifact; never write to the source dataset database."""
    target=base/'analysis/embeddings.sqlite'; tmp=target.with_suffix('.tmp'); tmp.unlink(missing_ok=True)
    a=np.load(base/'embeddings/embeddings.npz',allow_pickle=False); vectors={str(k):v for k,v in zip(a['document_ids'],a['embeddings'])}
    db=sqlite3.connect(tmp)
    db.executescript('''CREATE TABLE recipes(id TEXT PRIMARY KEY, template_text TEXT, model_json TEXT);
        CREATE TABLE inputs(id TEXT PRIMARY KEY, recipe_id TEXT REFERENCES recipes(id), content TEXT, rendered_input TEXT, content_tokens INTEGER, input_tokens INTEGER, dimension INTEGER, vector_f32 BLOB);
        CREATE TABLE sources(case_id TEXT PRIMARY KEY, appid INTEGER, review_id INTEGER, title TEXT, role TEXT, text TEXT, text_sha256 TEXT, is_primary INTEGER);
        CREATE TABLE occurrences(condition TEXT, case_id TEXT REFERENCES sources(case_id), section_index INTEGER, input_id TEXT REFERENCES inputs(id), start_offset INTEGER, end_offset INTEGER, content_tokens INTEGER, PRIMARY KEY(condition,case_id,section_index));
        CREATE TABLE queries(id TEXT PRIMARY KEY, subject TEXT, text TEXT, input_id TEXT REFERENCES inputs(id));
        CREATE TABLE draws(family TEXT, repeat INTEGER, sample_size INTEGER, appid INTEGER, position INTEGER, case_id TEXT REFERENCES sources(case_id), PRIMARY KEY(family,repeat,sample_size,appid,position));
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);''')
    model=json.dumps(ep['model'],sort_keys=True)
    db.executemany('INSERT INTO recipes VALUES(?,?,?)',[('review_document',ep['template_text'],model),('retrieval_query','Instruct: '+ep['queries']['instruction']+'\nQuery:{content}',model)])
    for d in ep['documents']:
        v=np.asarray(vectors[d['id']],dtype='<f4'); db.execute('INSERT INTO inputs VALUES(?,?,?,?,?,?,?,?)',(d['id'],d['input_kind'],d['content_text'],d['text'],d['content_tokens'],d['input_tokens'],len(v),v.tobytes()))
    primary=set(ep['primary_case_ids'])
    for c in ep['panel']['cases']: db.execute('INSERT INTO sources VALUES(?,?,?,?,?,?,?,?)',(c['id'],c['appid'],c['review_id'],c['title'],c['selection_role'],c['text'],c['text_sha256'],int(c['id'] in primary)))
    for mode,mapping in ep['mappings'].items():
        for cid,rows in mapping.items():
            for r in rows: db.execute('INSERT INTO occurrences VALUES(?,?,?,?,?,?,?)',(mode,cid,r['section_index'],r['document_id'],r['start'],r['end'],r['content_tokens']))
    for q in ep['queries']['rows']: db.execute('INSERT INTO queries VALUES(?,?,?,?)',(q['id'],q['subject'],q['text'],q['document_id']))
    for draw in json.loads((base/'sampling-paths.json').read_bytes()):
        for i,cid in enumerate(draw['case_ids']): db.execute('INSERT INTO draws VALUES(?,?,?,?,?,?)',(draw['family'],draw['repeat'],draw['size'],draw['appid'],i,cid))
    db.execute('INSERT INTO metadata VALUES(?,?)',('provenance',json.dumps({'model':ep['model'],'pins':ep['upstream_pins'],'implementation':ep['implementation_sha256'],'dtype':'little-endian float32','offsets':'Python Unicode code points'},sort_keys=True)))
    db.commit(); violations=db.execute('PRAGMA foreign_key_check').fetchall(); db.close()
    if violations: raise ValueError('Broken local database references')
    tmp.replace(target)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--base',type=Path,required=True); a=p.parse_args(); build(a.base.resolve())
