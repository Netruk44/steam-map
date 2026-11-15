"""Small, memory-capped varying-shape MPS SDPA reproduction; no model/database."""

import argparse
import json
import random
import resource
import sys
import time

import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['raw','cleanup','bucketed','fixed'],required=True)
    parser.add_argument('--iterations',type=int,default=60)
    parser.add_argument('--limit-gib',type=float,default=4)
    parser.add_argument('--heads',type=int,default=4)
    args = parser.parse_args()
    if args.iterations<1 or not 1<=args.limit_gib<=8 or not 1<=args.heads<=32:parser.error('Use positive iterations, 1–32 heads and a memory cap between 1 and 8 GiB')
    if not torch.backends.mps.is_available():parser.error('MPS is unavailable')
    cap = int(args.limit_gib*1024**3)
    torch.mps.set_per_process_memory_fraction(min(cap/torch.mps.recommended_max_memory(),1.0))
    rng = random.Random(20261024)
    start = time.monotonic()
    print(json.dumps({'case':args.case,'torch':torch.__version__,'driver_cap_bytes':cap,
        'shape':f'batch 1, heads {args.heads}, head dimension 128; float32','iterations':args.iterations}),flush=True)
    def snapshot(step,length):
        torch.mps.synchronize()
        values = {'step':step,'sequence_length':length,'live_bytes':torch.mps.current_allocated_memory(),
            'driver_bytes':torch.mps.driver_allocated_memory(),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'elapsed_seconds':time.monotonic()-start}
        print(json.dumps(values),flush=True)
        return values
    snapshot(0,None)
    try:
        with torch.inference_mode():
            for step in range(1,args.iterations+1):
                length = rng.randint(1950,2099)
                if args.case=='bucketed':length = ((length+127)//128)*128
                elif args.case=='fixed':length = 2176
                q,k,v = [torch.randn(1,args.heads,length,128,device='mps') for _ in range(3)]
                result = F.scaled_dot_product_attention(q,k,v,is_causal=True)
                del result,q,k,v
                if args.case in ('cleanup','bucketed','fixed'):
                    torch.mps.synchronize();torch.mps.empty_cache()
                if step<=3 or step%5==0 or step==args.iterations:
                    values = snapshot(step,length)
                    # Stop well before physical memory pressure, even if the
                    # backend retains allocations outside its allocator cap.
                    if values['driver_bytes']>cap*.9 or values['peak_rss_bytes']>cap*1.5:
                        print(json.dumps({'stopped':'diagnostic memory bound','step':step}),flush=True)
                        return 2
    except torch.OutOfMemoryError as exc:
        print(json.dumps({'stopped':'allocator cap','error':str(exc)}),flush=True);return 2
    except RuntimeError as exc:
        if 'out of memory' not in str(exc).lower():raise
        print(json.dumps({'stopped':'allocator cap','error':str(exc)}),flush=True);return 2
    print(json.dumps({'status':'complete'}),flush=True)
    return 0


if __name__=='__main__':sys.exit(main())
