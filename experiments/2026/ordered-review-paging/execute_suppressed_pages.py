#!/usr/bin/env python3
"""Resume new page embeddings, compare profiles/maps, then audit the complete experiment."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
DEFAULT=REPO/'12_plotly-map/outputs/suppressed-pages-v1'


def execute(output):
    state={'status':'running','started_at_utc':datetime.now(timezone.utc).isoformat(),'stages':{}}
    def save():
        tmp=output/'pipeline.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(output/'pipeline.json')
    def stage(name,args):
        state['phase']=name;save();start=time.time()
        with (output/(name+'.log')).open('a') as log:result=subprocess.run(list(map(str,args)),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        state['stages'][name]={'returncode':result.returncode,'wall_seconds':time.time()-start};save()
        if result.returncode:raise RuntimeError(name+' failed; see '+str(output/(name+'.log')))
    with (output/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if json.loads((output/'embeddings/plan.json').read_bytes())['status']!='complete':
                stage('embedding',[REPO/'02_embeddingdataset/.venv/bin/python','-u',ROOT/'run.py','embed','--output',output])
            numeric=REPO/'12_plotly-map/.venv-map/bin/python'
            stage('analysis',[numeric,'-u',ROOT/'suppressed_maps.py','--output',output])
            stage('verification',[numeric,'-u',ROOT/'verify_suppressed_pages.py','--output',output])
            state.update(status='complete',phase='complete',completed_at_utc=datetime.now(timezone.utc).isoformat());save()
        except BaseException as exc:
            state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));save();raise
    return state


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DEFAULT);a=p.parse_args();execute(a.output.resolve())
