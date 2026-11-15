"""Read-only, capped MPS check against saved vectors using cached Qwen weights."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import pickle
import sqlite3
import sys
import warnings

warnings.filterwarnings('ignore',message='urllib3 v2 only supports OpenSSL')

import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qwen3_model import Qwen3Model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--recipe-id',required=True)
    parser.add_argument('--appid',type=int,default=240)
    parser.add_argument('--documents',type=int,default=8)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--limit-gib',type=float,default=32)
    args=parser.parse_args()
    if min(args.documents,args.repeats)<1 or not 8<=args.limit_gib<=40:parser.error('Use positive counts and an 8–40 GiB cap')
    if not torch.backends.mps.is_available():parser.error('MPS unavailable')
    cap=int(args.limit_gib*1024**3)
    torch.mps.set_per_process_memory_fraction(min(cap/torch.mps.recommended_max_memory(),1.0))
    with contextlib.closing(sqlite3.connect(args.db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        conn.execute('PRAGMA query_only=ON');conn.execute('BEGIN')
        identity=json.loads(conn.execute('SELECT model_json FROM embedding_recipes WHERE recipe_id=?',(args.recipe_id,)).fetchone()[0])
        batches=list(conn.execute("SELECT batch_id FROM embedding_batches WHERE recipe_id=? AND appid=? AND status='complete'",(args.recipe_id,args.appid)))
        if len(batches)!=1:raise ValueError('Select exactly one complete reference batch')
        rows=list(conn.execute('SELECT input_json,embedding,embedding_sha256 FROM embedding_inputs WHERE batch_id=?',(batches[0][0],)))
    records=[]
    for raw,blob,checksum in rows:
        if hashlib.sha256(blob).hexdigest()!=checksum:raise ValueError('Saved vector checksum mismatch')
        page=json.loads(raw);records.append((page,torch.tensor(pickle.loads(blob)[0],dtype=torch.float32)))
    records.sort(key=lambda item:item[0]['input_token_count'])
    number=min(args.documents,len(records))
    indices=[round(index*(len(records)-1)/max(number-1,1)) for index in range(number)]
    selected=[records[index] for index in indices]
    model=Qwen3Model(model_name=identity['model_name'],revision=identity['resolved_revision'],
        max_length=identity['max_length'],local_files_only=True,mps_pad_multiple=128)
    if model.model.device.type!='mps':raise RuntimeError('Cached model did not load onto MPS')
    fresh=model.get_provenance()
    for key in ('model_name','resolved_revision','model_config_sha256','tokenizer_sha256','max_length','pooling',
                'document_instruction','document_special_tokens','torch_version','transformers_version'):
        if fresh[key]!=identity[key]:raise ValueError('Reference generation differs in '+key)
    print(json.dumps({'model':identity['model_name'],'recipe_id':args.recipe_id,'appid':args.appid,
        'reference_documents':number,'repeats':args.repeats,'driver_cap_bytes':cap,'model_dtype':str(next(model.model.parameters()).dtype),
        'source_token_range':[min(page['input_token_count'] for page,_ in selected),max(page['input_token_count'] for page,_ in selected)]}),flush=True)
    worst=0.;driver=[]
    for repeat in range(args.repeats):
        for page,reference in selected:
            result=torch.tensor(model.generate_embedding_for_document(page['text']),dtype=torch.float32)
            if not torch.isfinite(result).all():raise ValueError('Non-finite embedding')
            cosine=float(F.cosine_similarity(result[None,:],reference[None,:])[0])
            difference=float((result-reference).abs().max());worst=max(worst,difference)
            if cosine<.99999 or difference>1e-4:raise ValueError('Reference parity check failed')
            stats=model.memory_stats();driver.append(stats['driver_allocated_bytes'])
            print(json.dumps({'repeat':repeat,'page_index':page['page_index'],'input_tokens':page['input_token_count'],
                'reference_cosine':cosine,'max_abs_difference':difference,**stats}),flush=True)
            if stats['driver_allocated_bytes']>cap*.875:raise RuntimeError('Stopped at diagnostic driver-memory bound')
    steady=driver[number:]
    if steady and max(steady)-min(steady)>256*1024**2:raise RuntimeError('Driver memory did not plateau after first pass')
    print(json.dumps({'status':'complete','documents_checked':number*args.repeats,'worst_max_abs_difference':worst,
        'post_warmup_driver_range_bytes':max(steady)-min(steady) if steady else None,'database_access':'read-only; no vectors saved'}),flush=True)


if __name__=='__main__':main()
