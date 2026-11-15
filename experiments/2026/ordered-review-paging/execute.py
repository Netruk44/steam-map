#!/usr/bin/env python3
"""Run/resume embedding, then analyze and verify; optionally adopt an existing embedding stage."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent


def execute(output,existing=False):
    def read():return json.loads((output/'embeddings/plan.json').read_bytes())
    state={'status':'running','started_at_utc':datetime.now(timezone.utc).isoformat(),'stages':{}}
    def save():
        tmp=output/'pipeline.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(output/'pipeline.json')
    def stage(name,command):
        state['phase']=name;save();start=time.time()
        with (output/(name+'.log')).open('a') as log:result=subprocess.run(list(map(str,command)),stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        state['stages'][name]={'returncode':result.returncode,'wall_seconds':time.time()-start};save()
        if result.returncode:raise RuntimeError(name+' failed; see '+str(output/(name+'.log')))
    with (output/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if existing:
                state['phase']='waiting_for_existing_embedding';save();start=time.time()
                while read()['status']!='complete':
                    status=read()['status']
                    if status not in ['prepared','running']:raise RuntimeError('Existing embedding stage '+status)
                    if time.time()-start>3*3600:raise TimeoutError('Existing embedding stage has not completed after three hours')
                    time.sleep(5)
                state['stages']['embedding']={'returncode':0,'scope':'Adopted existing stage; elapsed model/wall time belongs to its original log'};save()
            elif read()['status']!='complete':
                stage('embedding',[REPO/'02_embeddingdataset/.venv/bin/python','-u',ROOT/'run.py','embed','--output',output])
            numeric=REPO/'12_plotly-map/.venv-map/bin/python'
            stage('analysis',[numeric,'-u',ROOT/'run.py','analyze','--output',output])
            stage('verification',[numeric,'-u',ROOT/'verify.py','--output',output])
            state.update(status='complete',phase='complete',completed_at_utc=datetime.now(timezone.utc).isoformat());save()
        except BaseException as exc:
            state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));save();raise
    return state


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/ordered-pages-v1');p.add_argument('--existing-embedding',action='store_true')
    a=p.parse_args();execute(a.output.resolve(),a.existing_embedding)
