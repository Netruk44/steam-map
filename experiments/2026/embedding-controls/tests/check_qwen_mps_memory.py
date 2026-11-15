"""Offline tiny-Qwen MPS parity/stability smoke test; no dataset or model downloads."""

import argparse
import gc
import json
from pathlib import Path
import random
import sys
import threading
import warnings

warnings.filterwarnings('ignore',message='urllib3 v2 only supports OpenSSL')

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model as TinyQwen

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qwen3_model import Qwen3Model, last_token_pool


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations',type=int,default=60)
    args=parser.parse_args()
    if args.iterations<1:parser.error('Use positive iterations')
    if not torch.backends.mps.is_available():parser.error('MPS unavailable')
    cap=4*1024**3
    torch.mps.set_per_process_memory_fraction(min(cap/torch.mps.recommended_max_memory(),1.0))
    vocab={'[PAD]':0,'[UNK]':1,'[EOS]':2,**{f'w{i}':i+3 for i in range(120)}}
    tokenizer=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
    tokenizer.post_processor=processors.TemplateProcessing(single='$A [EOS]',special_tokens=[('[EOS]',2)])
    fast=PreTrainedTokenizerFast(tokenizer_object=tokenizer,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]',padding_side='left',model_input_names=['input_ids','attention_mask'])
    config=Qwen3Config(vocab_size=123,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096)
    config._attn_implementation='sdpa'
    torch.manual_seed(42)
    weights=TinyQwen(config).eval().to('mps')
    wrapper=Qwen3Model.__new__(Qwen3Model)
    wrapper.model=weights;wrapper.tokenizer=fast;wrapper._tokenizer_lock=threading.Lock()
    wrapper.max_length=4096;wrapper.mps_pad_multiple=128;wrapper.memory_log_every=0
    text=' '.join(f'w{i%120}' for i in range(2053))
    def original_embedding():
        batch=fast([text],padding=True,truncation=False,return_tensors='pt').to('mps')
        with torch.inference_mode():
            outputs=weights(**batch,use_cache=True,return_dict=True)
            return F.normalize(last_token_pool(outputs.last_hidden_state,batch['attention_mask']),dim=1).cpu()
    before=original_embedding()
    gc.collect();torch.mps.synchronize();torch.mps.empty_cache()
    after=wrapper._embed_texts([text],strict=True)
    print(json.dumps({'original_finite':bool(torch.isfinite(before).all()),'bucketed_finite':bool(torch.isfinite(after).all())}),flush=True)
    torch.testing.assert_close(before,after,rtol=1e-4,atol=2e-5)
    print(json.dumps({'parity_max_abs_difference':float((before-after).abs().max()),
        'cosine':float(F.cosine_similarity(before,after)[0]),'torch':torch.__version__,
        'scope':'Random two-layer tiny Qwen; real MPS/SDPA, tokenizer masks and wrapper; no 4B weights'}),flush=True)
    # Compile both padded buckets and the exact-boundary/no-padding path.
    # A previously unseen legitimate graph can otherwise appear late in a
    # random sequence and be mistaken for continued growth after warm-up.
    for count in (1950,2047,2048,2099):
        wrapper._embed_texts([' '.join(f'w{i%120}' for i in range(count))],strict=True)
    print(json.dumps({'warmup_complete':True,**wrapper.memory_stats()}),flush=True)
    rng=random.Random(42)
    records=[]
    for index in range(args.iterations):
        text=' '.join(f'w{i%120}' for i in range(rng.randint(1950,2099)))
        result=wrapper._embed_texts([text],strict=True)
        assert result.device.type=='cpu' and torch.isfinite(result).all()
        del result
        if index<3 or (index+1)%5==0 or index+1==args.iterations:
            stats={'step':index+1,**wrapper.memory_stats()};records.append(stats)
            print(json.dumps(stats),flush=True)
            if stats['driver_allocated_bytes']>cap*.9:raise RuntimeError('Stopped at diagnostic driver-memory bound')
    # Warm-up may compile both buckets. Continued growth afterwards would fail.
    steady=[record['driver_allocated_bytes'] for record in records if record['step']>=20]
    if steady and max(steady)-min(steady)>64*1024**2:raise RuntimeError('Driver memory did not plateau within 64 MiB after warm-up')
    print(json.dumps({'status':'complete','iterations':args.iterations,
        'post_warmup_driver_range_bytes':max(steady)-min(steady) if steady else None}),flush=True)


if __name__=='__main__':main()
