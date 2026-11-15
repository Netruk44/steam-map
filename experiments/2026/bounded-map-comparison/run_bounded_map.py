#!/usr/bin/env python3
"""One-shot resumable experiment pipeline; GPU stages run serially."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time
from prepare_bounded_map import ROOT,save


def pipeline(base,wait_pid=None):
 repo=ROOT.parent;llm=repo/'06_review-segmentation/.venv-llm/bin/python';embedding=repo/'02_embeddingdataset/.venv/bin/python';numeric=ROOT/'.venv-map/bin/python';node=Path('/Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node')
 state={'status':'running','started_at_utc':datetime.now(timezone.utc).isoformat(),'stages':{}}
 def status(phase):state['phase']=phase;save(base/'pipeline.json',state)
 def stage(name,command):
  status(name);start=time.time();print('Starting',name,flush=True)
  with (base/(name+'.log')).open('a') as log:r=subprocess.run([str(a) for a in command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  state['stages'][name]={'returncode':r.returncode,'wall_seconds':time.time()-start};save(base/'pipeline.json',state)
  if r.returncode:raise RuntimeError(name+' failed; see '+str(base/(name+'.log')))
  print('Finished',name,flush=True)
 try:
  if wait_pid:
   status('waiting_for_existing_segmentation');print('Waiting for existing segmentation process',wait_pid,flush=True)
   directory=base/'segmentation';begin=getattr(directory.stat(),'st_birthtime',None)
   while True:
    p=subprocess.run(['/bin/ps','-p',str(wait_pid),'-o','command='],capture_output=True,text=True)
    if p.returncode or 'run_bounded_segments.py' not in p.stdout:break
    time.sleep(10)
   r=json.loads((base/'segmentation/results.json').read_bytes())
   if r['status']!='complete':raise RuntimeError('Segmentation did not finish successfully')
   state['stages']['segmentation']={'returncode':0,'wall_seconds':time.time()-begin if begin else None,'clock_scope':'From output-directory creation to observed process exit; at most 10-second polling overhead'}
  else:stage('segmentation',[llm,'-u',base/'frozen-inputs/run_bounded_segments.py','--base',base])
  stage('embedding',[embedding,'-u',ROOT/'embed_bounded_map.py','--base',base])
  stage('analysis',[numeric,'-u',ROOT/'analyze_bounded_map.py','--base',base])
  stage('gallery',[repo/'05_review-aggregation/.venv-analysis/bin/python',ROOT/'plot_bounded_gallery.py','--base',base])
  stage('timing',[numeric,ROOT/'estimate_bounded_runtime.py','--base',base])
  stage('report',[numeric,ROOT/'render_bounded_map.py','--base',base])
  stage('verification',[numeric,'-u',ROOT/'verify_bounded_map.py','--base',base,'--node',node,'--llm-python',llm,'--embedding-python',embedding])
  state['status']='complete';state['completed_at_utc']=datetime.now(timezone.utc).isoformat();status('complete')
 except BaseException as exc:state['status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed';state['error']=str(exc);save(base/'pipeline.json',state);raise
 return state

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--wait-for-pid',type=int);a=p.parse_args();pipeline(a.base.resolve(),a.wait_for_pid)
