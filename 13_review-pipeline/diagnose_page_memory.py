#!/usr/bin/env python3
"""Read-only, capped real-page MPS shape/memory investigation; no dataset writes."""
import argparse
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from common import digest, dumps
from pack import tokenizer_model
from page_embedding import PageBatchEncoder


def main(args):
    import torch
    from transformers import AutoModel
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(2)
    torch.mps.set_per_process_memory_fraction(min(args.memory_gib*2**30/torch.mps.recommended_max_memory(),1.))
    db=sqlite3.connect((args.run.resolve()/'pipeline.sqlite3').as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    # Cover more production shapes than the original four-short-page smoke.
    rows=db.execute('''SELECT p.document_sha,p.body,p.input_tokens,v.vector FROM
      (SELECT (input_tokens+127)/128 AS bucket,MIN(id) AS id FROM pages
       WHERE input_tokens<=? GROUP BY bucket) q JOIN pages p ON p.id=q.id
       LEFT JOIN vectors v ON v.document_sha=p.document_sha ORDER BY p.input_tokens''',(args.max_tokens,)).fetchall()
    # Also compare a spread of already saved singleton/batch outputs.
    refs=db.execute('''SELECT p.document_sha,p.body,p.input_tokens,v.vector FROM vectors v
       JOIN pages p ON p.document_sha=v.document_sha GROUP BY v.document_sha
       ORDER BY p.input_tokens LIMIT 6''').fetchall()
    db.close()
    model,recipe=tokenizer_model(args.run.resolve())
    identity=recipe['model']
    model.model=AutoModel.from_pretrained(identity['model_name'],revision=identity['resolved_revision'],
        config=model.config,device_map={'':'mps'},torch_dtype=torch.float32,local_files_only=True).eval()
    encoder=PageBatchEncoder(model)
    started=time.monotonic()
    def emit(value):
        print(dumps(value),flush=True)
    emit({'stage':'loaded','torch':torch.__version__,'hard_memory_gib':args.memory_gib,
          'stop_driver_gib':args.stop_gib,**model.memory_stats()})
    jobs=[]
    for row in [*refs,*rows]:
        jobs.append([row])
        if row['input_tokens']<=2048:
            jobs.append([row,row])
    for i,job in enumerate(jobs):
        texts=[recipe['template_text'].replace('{content}',p['body']) for p in job]
        if any(digest(t)!=p['document_sha'] for t,p in zip(texts,job)):
            raise ValueError('Source document checksum mismatch')
        result=encoder(texts,[p['input_tokens'] for p in job])
        comparisons=[]
        for vector,page in zip(result,job):
            if page['vector'] is not None:
                ref=np.frombuffer(page['vector'],dtype='<f4')
                comparisons.append({'max_abs_delta':float(np.max(np.abs(vector-ref))),
                    'cosine':float(np.dot(vector.astype(float),ref.astype(float))/(np.linalg.norm(vector.astype(float))*np.linalg.norm(ref.astype(float))))})
        stats=model.memory_stats()
        emit({'step':i+1,'seconds':time.monotonic()-started,**encoder.last_batch,
              'reference_comparisons':comparisons,**stats})
        if stats['driver_allocated_bytes']>=args.stop_gib*2**30:
            emit({'status':'stopped_at_diagnostic_bound','completed_forwards':i+1})
            return
    emit({'status':'complete','completed_forwards':len(jobs)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--memory-gib',type=float,default=40)
    p.add_argument('--stop-gib',type=float,default=28)
    p.add_argument('--max-tokens',type=int,default=4096)
    a=p.parse_args()
    if not 20<=a.stop_gib<a.memory_gib<=48 or not 1<=a.max_tokens<=8192:
        p.error('Use 20 <= stop < memory <= 48 GiB, and 1–8192 maximum tokens')
    main(a)
