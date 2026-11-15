"""Spawn-safe CPU-only worker protocol fixture; never imports Torch."""
import json
from pathlib import Path
import time


def worker(connection, config):
    run=Path(config['run'])
    mode=json.loads((run/'worker-mode.json').read_text())
    starts=run/'starts.txt'
    generation=int(starts.read_text())+1 if starts.exists() else 1
    starts.write_text(str(generation))
    import os
    runtime={'test':'fixed','version':generation if mode=='changed-runtime' else 1}
    connection.send({'kind':'ready','runtime':runtime,'multiple':128,
        'memory':{'driver_allocated_bytes':2**30,'live_tensor_bytes':2**29},'pid':os.getpid()})
    forwards=0
    while True:
        request=connection.recv()
        if request is None:
            return
        texts,counts=request
        if mode=='timeout':
            time.sleep(.2)
        forwards+=1
        if mode=='error-after-first' and forwards>1:
            connection.send({'kind':'error','type':'RuntimeError','message':'failure after committed batch',
                             'oom':False,'traceback':'fake traceback'})
            return
        if mode in ['oom-once','oom-always','validation-error']:
            if mode!='oom-once' or generation==1:
                connection.send({'kind':'error','type':'RuntimeError','message':mode,
                                 'oom':mode.startswith('oom'),'traceback':'fake traceback'})
                return
        if mode=='crash':
            connection.close()
            return
        import hashlib
        import numpy as np
        result=np.stack([np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8],16)).normal(size=8).astype('<f4') for t in texts])
        connection.send({'kind':'result','vectors':result,'batch':{'inputs':len(texts)},
            'memory':{'live_tensor_bytes':2**29,
                      'driver_allocated_bytes':3*2**30 if mode=='memory-growth' else 2**30}})
