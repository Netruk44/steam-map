#!/usr/bin/env python3
"""Small correctness-only MPS check while another workload may use the GPU.

Four unique short synthetic pages, batch sizes one/two, 256 padded-token budget.
The real cached 4B model is loaded once. No throughput result is produced.
"""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from common import SCHEMA, SOURCE_SCHEMA, QUARANTINE_SCHEMA, connect, digest, dumps, meta, put, save


def verify(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError('Use a new smoke-test output directory')
    output.mkdir(parents=True)
    dataset = output/'dataset'
    dataset.mkdir()
    source = args.source_run.resolve()
    with sqlite3.connect((source/'pipeline.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assets = json.loads(db.execute('SELECT value FROM meta WHERE key="assets"').fetchone()[0])
        live_before = json.loads(db.execute('SELECT value FROM meta WHERE key="segmentation_status"').fetchone()[0])
    shutil.copytree(source/'assets',dataset/'assets',ignore=shutil.ignore_patterns('__pycache__'))
    with sqlite3.connect(dataset/'pipeline.sqlite3') as db:
        db.executescript(SCHEMA+SOURCE_SCHEMA+QUARANTINE_SCHEMA)
        for key,value in [('assets',assets),('schema_version',3),('snapshot_status','complete'),
            ('source_sync_status','complete'),('packing_status','complete'),
            ('packing_config',{'version':1,'ordering':'shuffle','seed':0,'target_tokens':512})]:
            put(db,key,value)
        for appid in [1,2]:
            db.execute('INSERT INTO games VALUES (?,?,?,?,?)',(appid,'Synthetic smoke fixture',0,0,'{}'))
        db.commit()
    import torch
    from transformers import AutoModel
    from pack import tokenizer_model
    from page_embedding import PageBatchEncoder
    from embed import run
    torch.set_num_threads(2)
    if not torch.backends.mps.is_available():
        raise RuntimeError('This bounded smoke check requires MPS')
    torch.mps.set_per_process_memory_fraction(min(24*2**30/torch.mps.recommended_max_memory(),1.))
    model,recipe = tokenizer_model(dataset)
    bodies = ['Good controls.',
        'The inventory is small. Walking between areas takes a while, but the scenery is pleasant.',
        'Automation works well. I enjoyed arranging the machines and conveyors. Performance was smooth. '*2,
        '操作很好。The music is lovely! 😀 I enjoyed exploring and building a home.']
    texts = [recipe['template_text'].replace('{content}',body) for body in bodies]
    counts = [model.count_document_tokens(t) for t in texts]
    if max(counts)>128:
        raise ValueError('Smoke inputs must stay at or below 128 full-input tokens')
    with connect(dataset) as db:
        for i,(body,text,n) in enumerate(zip(bodies,texts,counts)):
            db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
                (f'1:{i}',1,i,body,n,n,0,'[]',digest(text)))
        db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
            ('2:0',2,0,bodies[0],counts[0],counts[0],0,'[]',digest(texts[0])))
        db.commit()
    ident = recipe['model']
    model.model = AutoModel.from_pretrained(ident['model_name'],revision=ident['resolved_revision'],
        config=model.config,device_map={'':'mps'},torch_dtype=torch.float32,local_files_only=True).eval()
    reference = np.stack([model._embed_texts([t],strict=True)[0].numpy() for t in texts])
    class TokenizerSpy:
        def __init__(self,inner):self.inner,self.calls,self.encodes=inner,0,0
        @property
        def padding_side(self):return self.inner.padding_side
        @padding_side.setter
        def padding_side(self,value):self.inner.padding_side=value
        def __call__(self,*a,**k):self.calls+=1;return self.inner(*a,**k)
        def encode(self,*a,**k):self.encodes+=1;return self.inner.encode(*a,**k)
        def __getattr__(self,name):return getattr(self.inner,name)
    spy=TokenizerSpy(model.tokenizer)
    model.tokenizer=spy
    encoder=PageBatchEncoder(model)
    singles=np.concatenate([encoder([t],[n]) for t,n in zip(texts,counts)])
    # Seed one historical vector; the real runner must keep its exact bytes.
    blob=reference[0].astype('<f4').tobytes()
    with connect(dataset) as db:
        put(db,'vector_dimension',reference.shape[1])
        db.execute('INSERT INTO vectors VALUES (?,?,?,?)',(digest(texts[0]),reference.shape[1],blob,digest(blob)))
        db.commit()
    options=SimpleNamespace(run=dataset,device='mps',memory_gib=24,batch_size=2,max_batch_tokens=256,lookahead=4)
    # Reuse the already loaded model, exercising the production runner without
    # a second model allocation or changing its actual forward implementation.
    with patch('embed.tokenizer_model',return_value=(model,recipe)),patch('transformers.AutoModel.from_pretrained',return_value=model.model):
        run(options)
    with connect(dataset,readonly=True) as db:
        vectors={r['document_sha']:np.frombuffer(r['vector'],dtype='<f4').copy() for r in db.execute('SELECT * FROM vectors')}
        if db.execute('SELECT vector FROM vectors WHERE document_sha=?',(digest(texts[0]),)).fetchone()[0]!=blob:
            raise ValueError('A cached vector was overwritten')
        history=meta(db,'embedding_execution_history')
        if meta(db,'embedding_status')!='complete' or len(vectors)!=4:
            raise ValueError('Embedding did not complete exact unique-input membership')
    generated=np.stack([vectors[digest(t)] for t in texts])
    for actual in [singles,generated]:
        if not np.isfinite(actual).all() or not np.allclose(np.linalg.norm(actual,axis=1),1,atol=1e-5):
            raise ValueError('Invalid normalized vectors')
        if not np.allclose(actual,reference,atol=1e-5,rtol=1e-4):
            raise ValueError('Vector drift exceeds smoke-test tolerance')
    if spy.calls!=6 or spy.encodes!=0:
        raise ValueError('Expected one tokenization per forward and no repeated encode calls')
    with patch('embed.tokenizer_model',side_effect=AssertionError('Cached run loaded model')):
        run(SimpleNamespace(**{**vars(options),'batch_size':1}))
    try:
        encoder.prepare([texts[0]],[counts[0]+1])
        raise AssertionError('Stale packed token count was accepted')
    except ValueError:
        pass
    if model.tokenizer.padding_side!='left':
        raise ValueError('Tokenizer padding side was not restored')
    with sqlite3.connect((source/'pipeline.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        live_after=json.loads(db.execute('SELECT value FROM meta WHERE key="segmentation_status"').fetchone()[0])
    cosine=np.sum(reference.astype(np.float64)*generated.astype(np.float64),axis=1)/(
        np.linalg.norm(reference.astype(np.float64),axis=1)*np.linalg.norm(generated.astype(np.float64),axis=1))
    result={'status':'passed','scope':'Correctness smoke only; concurrent segmentation invalidates performance comparisons',
        'unique_pages':4,'page_occurrences':5,'full_input_tokens':counts,'batch_sizes':[1,2],
        'max_padded_tokens_per_forward':256,'dtype':'float32','prior_vector_preserved':True,
        'minimum_reference_cosine':float(cosine.min()),'maximum_component_difference':float(np.max(np.abs(reference-generated))),
        'single_adapter_maximum_component_difference':float(np.max(np.abs(reference-singles))),
        'tokenizer_calls_for_six_new_forwards':6,'extra_encode_calls':spy.encodes,
        'cached_only_run_no_model_load':True,'stale_token_count_rejected':True,
        'source_segmentation_status_before':live_before,'source_segmentation_status_after':live_after,
        'memory_after_cleanup':model.memory_stats(),'execution_history':history}
    save(output/'validation.json',result)
    print(dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    verify(p.parse_args())
