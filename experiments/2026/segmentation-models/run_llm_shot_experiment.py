#!/usr/bin/env python3
"""Run a fixed one-/four-shot panel on both already-downloaded Qwen models, sequentially."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def run(output):
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    plan=[]
    for model,checkpoint in (('qwen35-9b','llm-checkpoint.json'),('qwen38-27b','llm-checkpoint-qwen38-27b.json')):
        for shots in (1,4):
            target=output/model/f'{shots}-shot'
            command=[sys.executable,str(ROOT/'llm_segment_reviews.py'),'--panel',str(ROOT/'cohorts/real-reviews-30.json'),
                '--methods','copy','ids','--candidate-policy','punctuation-lines','--checkpoint-record',str(ROOT/checkpoint),
                '--shots',str(shots),'--output',str(target)]
            plan.append({'model':model,'shots':shots,'output':str(target),'command':command})
    record={'kind':'one_and_four_shot_llm_segmentation','status':'running','plan':plan,
        'examples_sha256':hashlib.sha256((ROOT/'examples/llm-sections-v1.json').read_bytes()).hexdigest(),
        'ordering':'Sequential model/shot runs; no overlapping GPU inference. Not a controlled throughput benchmark.'}
    try:
        with (output/'run.log').open('w') as log:
            for item in plan:
                print('RUN',item['model'],item['shots'],'shots',flush=True)
                with subprocess.Popen(item['command'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
                    for line in process.stdout:
                        log.write(line);log.flush();print(line,end='',flush=True)
                    if process.wait():raise RuntimeError('Experiment arm failed: '+item['model']+' '+str(item['shots']))
        record['status']='complete'
    except BaseException as exc:
        record['status']='failed';record['error']=f'{type(exc).__name__}: {exc}';raise
    finally:(output/'plan.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.output)
