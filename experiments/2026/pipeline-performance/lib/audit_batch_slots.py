#!/usr/bin/env python3
"""Reconstruct decoder batch fill from saved attempts; no model or GPU access."""
import argparse
import json
from pathlib import Path
from common import file_sha,save


def batch_fill(lengths,batch_size):
    lengths=[n for n in lengths if n>0]
    if len(lengths)>batch_size:raise ValueError('Too many model jobs')
    return {'batches':int(bool(lengths)),'model_jobs':len(lengths),'decode_token_steps':sum(lengths),
        'configured_slot_steps':max(lengths,default=0)*batch_size,
        'initial_slot_steps':max(lengths,default=0)*len(lengths)}


def audit(rows,batch_size,schedule='inline'):
    if batch_size<1 or schedule not in ['inline','deferred']:raise ValueError('Invalid batch configuration')
    counts={phase:{k:0 for k in batch_fill([],batch_size)} for phase in ['greedy','retry']}
    deferred=[]
    def add(phase,attempts):
        values=batch_fill([r.get('generated_tokens',0) for r in attempts],batch_size)
        for key,value in values.items():counts[phase][key]+=value
    def retries(group):
        jobs=[]
        for row in group:
            names=sorted((k for k in row['attempts'] if k.startswith('retry-')),key=lambda k:int(k.split('-')[1]))
            jobs.extend(row['attempts'][k] for k in names)
        return jobs
    for start in range(0,len(rows),batch_size):
        group=rows[start:start+batch_size]
        add('greedy',[r['attempts']['greedy'] for r in group])
        jobs=retries(group)
        if schedule=='deferred':deferred.extend(jobs)
        else:
            for offset in range(0,len(jobs),batch_size):add('retry',jobs[offset:offset+batch_size])
    for offset in range(0,len(deferred),batch_size):add('retry',deferred[offset:offset+batch_size])
    for values in counts.values():
        values['mean_initial_model_jobs']=values['model_jobs']/values['batches'] if values['batches'] else None
        values['decoder_slot_fill']=values['decode_token_steps']/values['configured_slot_steps'] if values['configured_slot_steps'] else None
        values['fill_after_start']=values['decode_token_steps']/values['initial_slot_steps'] if values['initial_slot_steps'] else None
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',type=Path,required=True);p.add_argument('--batch-size',type=int,required=True)
    p.add_argument('--schedule',choices=['inline','deferred'],default='inline');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();trial=json.loads(a.trial.read_text())
    report={'source_trial':str(a.trial.resolve()),'source_sha256':file_sha(a.trial),'reviews':len(trial['rows']),
        'batch_size':a.batch_size,'schedule':a.schedule,'phases':audit(trial['rows'],a.batch_size,a.schedule),
        'interpretation':'Token slots reconstructed from output lengths, not hardware occupancy or wall-time savings. Excludes prompt processing.',
        'model_weights_loaded':False,'implementation_sha256':file_sha(__file__)}
    save(a.output,report);print(json.dumps(report,indent=2))
