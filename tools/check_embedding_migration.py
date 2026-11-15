#!/usr/bin/env python3
"""Bounded read-only real-model check against migrated cached page vectors."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.entrypoints import bootstrap,script_for
from shared.storage.database import connect
from shared.storage.paths import validate_destination
from shared.storage.runtime import bind


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,required=True)
    p.add_argument('--device',choices=['mps','cuda','cpu'],default='mps')
    p.add_argument('--memory-gib',type=float,default=24)
    args=p.parse_args()
    report_path=validate_destination(args.report,upstream=args.db)
    bootstrap(script_for('embed'))
    import numpy as np
    from embed import load_encoder
    from common import digest
    with bind(args.db,args.work_dir) as work:
        with closing(connect(args.db,readonly=True)) as db:
            rows=db.execute('''SELECT p.document_sha,p.body,p.input_tokens,v.dimension,v.vector,v.sha
                FROM pages p JOIN vectors v ON v.document_sha=p.document_sha
                WHERE p.input_tokens BETWEEN 256 AND 640 LIMIT 2''').fetchall()
        if len(rows)!=2:raise ValueError('Two cached representative inputs are required')
        recipe=json.loads((work/'assets/config/embedding.json').read_text())
        texts=[recipe['template_text'].replace('{content}',r['body']) for r in rows]
        for row,text in zip(rows,texts):
            if digest(text)!=row['document_sha']:raise ValueError('Rendered page hash mismatch')
            if hashlib.sha256(row['vector']).hexdigest()!=row['sha']:raise ValueError('Cached vector hash mismatch')
        started=time.monotonic();model,encoder=load_encoder(work,args.device,args.memory_gib)
        loaded=time.monotonic();actual=encoder(texts,[r['input_tokens'] for r in rows]);finished=time.monotonic()
        records=[]
        for row,vector in zip(rows,actual):
            cached=np.frombuffer(row['vector'],dtype='<f4')
            cosine=float(np.dot(vector,cached)/(np.linalg.norm(vector)*np.linalg.norm(cached)))
            error=float(np.max(np.abs(vector-cached)))
            if vector.dtype!=np.float32 or vector.shape!=(row['dimension'],) or not np.isfinite(vector).all():raise ValueError('Invalid real vector')
            if abs(float(np.linalg.norm(vector))-1)>1e-5 or cosine<.99999 or error>2e-5:raise ValueError('Real-model parity failed: '+str((cosine,error)))
            records.append({'document_sha':row['document_sha'],'input_tokens':row['input_tokens'],
                'dimension':row['dimension'],'cached_cosine':cosine,'max_absolute_error':error})
        report={'status':'complete','db':str(args.db.resolve()),'device':args.device,
            'processing_database_writes':False,'load_seconds':loaded-started,'inference_seconds':finished-loaded,
            'samples':records,'runtime':model.get_provenance()}
    report_path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='runtime'},indent=2))


if __name__=='__main__':main()
