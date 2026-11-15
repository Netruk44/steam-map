#!/usr/bin/env python3
"""Validate additive processing initialization on an authorized legacy fixture."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.paths import connect_readonly,validate_destination
from shared.storage.database import initialize
from shared.storage.resources import register


def baseline(path):
    result={'schema':[],'counts':{},'vectors':{}}
    with closing(connect_readonly(path)) as db:
        result['schema']=[tuple(r) for r in db.execute("SELECT name,type,sql FROM sqlite_master WHERE name NOT LIKE 'rp_%' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        for table,kind,_ in result['schema']:
            if kind=='table':result['counts'][table]=db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
        for table,key in [('description_embeddings','appid'),('review_embeddings','recommendationid'),('review_singledocument_embeddings','appid'),('embedding_inputs','input_id')]:
            blob='embedding'
            if table not in result['counts']:continue
            h=hashlib.sha256();rows=payload=0;last=time.monotonic()
            for row in db.execute('SELECT '+key+','+blob+' FROM '+table+' ORDER BY '+key):
                identity=str(row[0]).encode();data=row[1] or b''
                h.update(len(identity).to_bytes(8,'big'));h.update(identity)
                h.update(len(data).to_bytes(8,'big'));h.update(data)
                rows+=1;payload+=len(data)
                if time.monotonic()-last>=15:
                    print(table,rows,'rows hashed',flush=True);last=time.monotonic()
            result['vectors'][table]={'rows':rows,'payload_bytes':payload,'sha256':h.hexdigest()}
            print(table,rows,'rows verified',flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    path=validate_destination(args.db);report=validate_destination(args.report,upstream=path)
    before=baseline(path)
    initialize(path);register(path);initialize(path);register(path)
    after=baseline(path)
    if before!=after:raise ValueError('Legacy tables/schema/vector bytes changed during initialization')
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps({'db':str(path),'status':'complete','in_place':True,'legacy':after,
        'initialization_runs':2,'all_legacy_vector_payloads_hashed_twice':True},indent=2)+'\n')
    print(report)


if __name__=='__main__':main()
