#!/usr/bin/env python3
"""Bounded real-MPS recycling/parity and isolated coordinator resume check.

Source SQLite is read-only. Actual vectors are written only to a tiny fixture.
"""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace

import numpy as np
from common import SCHEMA, SOURCE_SCHEMA, QUARANTINE_SCHEMA, check_vectors, digest, dumps, put, save
from embedding_process import IsolatedPageEncoder
from embed import run


def verify(args):
    output=args.output.resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    source=args.run.resolve()
    db=sqlite3.connect((source/'pipeline.sqlite3').as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    recipe=json.loads((source/'assets/config/embedding.json').read_text())
    assets=json.loads(db.execute('SELECT value FROM meta WHERE key="assets"').fetchone()[0])
    runtime=json.loads(db.execute('SELECT value FROM meta WHERE key="embedding_runtime"').fetchone()[0])
    before=db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0]
    available=db.execute('''SELECT p.document_sha,p.body,p.input_tokens,v.vector,v.dimension,v.sha AS vector_sha
       FROM (SELECT (p.input_tokens+127)/128 AS bucket,MIN(p.id) AS id FROM pages p
         JOIN vectors v ON v.document_sha=p.document_sha GROUP BY bucket)q
       JOIN pages p ON p.id=q.id JOIN vectors v ON v.document_sha=p.document_sha ORDER BY p.input_tokens''').fetchall()
    indices=sorted({round(i*(len(available)-1)/7) for i in range(8)})
    references=[dict(available[i]) for i in indices]
    shapes=[dict(r) for r in db.execute('''SELECT p.document_sha,p.body,p.input_tokens FROM
      (SELECT (input_tokens+127)/128 AS bucket,MIN(id) AS id FROM pages
       WHERE input_tokens<=4096 GROUP BY bucket)q JOIN pages p ON p.id=q.id ORDER BY p.input_tokens''')]
    longest=dict(db.execute('SELECT document_sha,body,input_tokens FROM pages ORDER BY input_tokens DESC LIMIT 1').fetchone())
    db.close()
    reference_vectors={r['document_sha']:check_vectors(r['vector'],r['dimension'],r['vector_sha']).copy() for r in references}
    selected={r['document_sha']:r for r in [*references,*shapes]}
    jobs=[]
    for row in sorted(selected.values(),key=lambda r:(r['input_tokens'],r['document_sha'])):
        jobs.append([row])
        if row['input_tokens']<=2048:
            jobs.append([row,row])
    events=output/'shape-worker-events.jsonl'
    worst=0.
    minimum_cosine=1.
    checks=0
    samples=[]
    seen={}
    def compare(vector,ref):
        nonlocal worst,minimum_cosine,checks
        if not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1.,atol=1e-5):
            raise ValueError('Invalid normalized output')
        delta=float(np.max(np.abs(vector-ref)))
        a,b=vector.astype(float),ref.astype(float)
        cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
        worst=max(worst,delta);minimum_cosine=min(minimum_cosine,cosine);checks+=1
        if not np.allclose(vector,ref,atol=1e-5,rtol=1e-4) or cosine<.99999:
            raise ValueError('Reference/cross-worker vector parity failed')
    def call(encoder,job):
        texts=[recipe['template_text'].replace('{content}',r['body']) for r in job]
        if any(digest(t)!=r['document_sha'] for r,t in zip(job,texts)):
            raise ValueError('Source page checksum mismatch')
        vectors=encoder(texts,[r['input_tokens'] for r in job])
        for row,vector in zip(job,vectors):
            key=row['document_sha']
            if key in reference_vectors:
                compare(vector,reference_vectors[key])
            if key in seen:
                compare(vector,seen[key])
            else:
                seen[key]=vector.copy()
        sample={'step':len(samples)+1,**encoder.last_batch,**encoder.last_memory}
        samples.append(sample)
        with (output/'recycled-memory.jsonl').open('a') as log:
            log.write(dumps(sample)+'\n')
        print(dumps(sample),flush=True)
        return vectors
    with IsolatedPageEncoder(source,'mps',48.,recycle_gib=24.,max_batches=0,
                             event_path=events) as encoder:
        if encoder.runtime!=runtime:
            raise ValueError('Frozen reference runtime does not match')
        for job in jobs:
            call(encoder,job)
        encoder.max_batches=1
        call(encoder,[longest])
        call(encoder,[longest])  # Same long input in a fresh process.
        generations=encoder.generation
    if generations<2:
        raise ValueError('Real diagnostic did not exercise process recycling')
    # Resume the actual coordinator on actual source bodies in an isolated DB.
    dataset=output/'dataset'
    dataset.mkdir()
    shutil.copytree(source/'assets',dataset/'assets',ignore=shutil.ignore_patterns('__pycache__'))
    fixture=sqlite3.connect(dataset/'pipeline.sqlite3')
    fixture.executescript(SCHEMA+SOURCE_SCHEMA+QUARANTINE_SCHEMA)
    for key,value in [('assets',assets),('schema_version',3),('snapshot_status','complete'),
        ('source_sync_status','complete'),('packing_status','complete'),
        ('packing_config',{'version':1,'ordering':'shuffle','seed':0,'target_tokens':512}),
        ('embedding_runtime',runtime),('vector_dimension',references[0]['dimension'])]:
        put(fixture,key,value)
    fixture.execute('INSERT INTO games VALUES (1,"Read-only source page fixture",0,0,"{}")')
    for i,row in enumerate(references):
        fixture.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
            (f'1:{i}',1,i,row['body'],row['input_tokens'],row['input_tokens'],0,'[]',row['document_sha']))
    seed=references[0]
    fixture.execute('INSERT INTO vectors VALUES (?,?,?,?)',
        (seed['document_sha'],seed['dimension'],seed['vector'],seed['vector_sha']))
    fixture.commit();fixture.close()
    options=SimpleNamespace(run=dataset,device='mps',memory_gib=48,batch_size=2,max_batch_tokens=4096,
        lookahead=128,inference_process='isolated',worker_recycle_gib=24.,worker_max_batches=2,worker_timeout_seconds=600.)
    run(options)
    fixture=sqlite3.connect(dataset/'pipeline.sqlite3')
    saved={key:blob for key,blob in fixture.execute('SELECT document_sha,vector FROM vectors')}
    if len(saved)!=len(references) or saved[seed['document_sha']]!=seed['vector']:
        raise ValueError('Seeded vector or exact input membership changed')
    for key,blob in saved.items():
        compare(np.frombuffer(blob,dtype='<f4'),reference_vectors[key])
    fixture.close()
    # All inputs are cached: no worker should start on another invocation.
    event_file=dataset/'embedding-worker-events.jsonl'
    event_bytes=event_file.read_bytes()
    run(options)
    if event_file.read_bytes()!=event_bytes:
        raise ValueError('Cached-only resume started an unnecessary model worker')
    db=sqlite3.connect((source/'pipeline.sqlite3').as_uri()+'?mode=ro',uri=True)
    after=db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0]
    db.close()
    if before!=after:
        raise ValueError('Source vector population changed during read-only test')
    result={'status':'passed','source_database_readonly':True,'source_vectors_before':before,'source_vectors_after':after,
        'real_forwards':len(samples),'worker_generations':generations,'memory_cap_gib':48,'recycle_threshold_gib':24,
        'maximum_post_cleanup_driver_bytes':max(r['driver_allocated_bytes'] for r in samples),
        'longest_input_tokens':longest['input_tokens'],'reference_input_tokens':[r['input_tokens'] for r in references],
        'reference_and_repeat_checks':checks,'maximum_component_difference':worst,'minimum_reference_cosine':minimum_cosine,
        'fixture_seed_vector_preserved':True,'cached_only_resume_loaded_no_model':True}
    save(output/'validation.json',result)
    print(dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    verify(p.parse_args())
