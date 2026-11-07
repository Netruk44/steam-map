#!/usr/bin/env python3
"""Read-only live view of the thinking runner's periodically saved token traces."""
import argparse
import json
from pathlib import Path
import sys
import time


class TextDelta:
    """Emit stable decoded prefixes once, holding incomplete Unicode until the next checkpoint."""
    def __init__(self,decode):self.decode=decode;self.previous=''

    def update(self,tokens,complete=False,skip=False):
        text=self.decode(tokens)
        if not complete:text=text.rstrip('\ufffd')
        reset=not text.startswith(self.previous)
        delta=text if reset else text[len(self.previous):]
        self.previous=text
        return ('' if skip else delta),reset and not skip


class TraceDisplay:
    def __init__(self,decode,show='both',write=None,from_now=False):
        self.decode=decode;self.show=show;self.write=write or self.stdout
        self.from_now=from_now;self.first_snapshot=True;self.key=None;self.deltas={};self.last_status=None;self.phase=None

    @staticmethod
    def stdout(value):sys.stdout.write(value);sys.stdout.flush()

    def update(self,progress,trace):
        key=progress['case_id'],progress['method']
        if key!=self.key:
            self.key=key;self.deltas={name:TextDelta(self.decode) for name in ('reasoning','output')}
            self.last_status=None;self.phase=None
            self.write('\n=== '+key[0]+' / '+key[1]+' ===\n')
        reasoning=list(trace['reasoning_token_ids'])
        closed=bool(reasoning) and reasoning[-1]==trace['reasoning_close_token_id']
        if closed:reasoning.pop()
        final=[step['token'] for step in trace['generated_steps']]
        skip=self.from_now and self.first_snapshot
        for phase,tokens,complete in (('reasoning',reasoning,closed),('output',final,trace['status']=='complete')):
            selected=self.show in ('both',phase)
            delta,reset=self.deltas[phase].update(tokens,complete,skip=skip or not selected)
            if not selected or not delta:continue
            if self.phase!=phase or reset:
                self.write('\n--- '+('REASONING' if phase=='reasoning' else 'FINAL OUTPUT')+(' (trace restarted)' if reset else '')+' ---\n')
                self.phase=phase
            self.write(delta)
        if skip:self.write('[Attached at current checkpoint; earlier text skipped.]\n')
        self.first_snapshot=False
        status=trace['status']
        if status!=self.last_status and status in ('complete','failed','interrupted'):
            self.write('\n['+status+': '+str(len(trace['reasoning_token_ids']))+' reasoning tokens, '+str(len(final))+' final tokens]\n')
        self.last_status=status


def load_snapshot(base):
    progress=json.loads((base/'progress.json').read_text())
    # Resolve through declared case IDs/methods, not an arbitrary path from progress metadata.
    record=json.loads((base/'results.json').read_text())
    if progress['case_id'] not in record['selected_case_ids'] or progress['method'] not in record['methods']:
        raise ValueError('Progress does not belong to the declared run')
    path=base/'cases'/progress['case_id']/progress['method']/'trace.json'
    return record,progress,json.loads(path.read_text())


def watch(args):
    base=args.run.resolve(strict=True);record=json.loads((base/'results.json').read_text())
    if record['kind']!='thinking_review_segmentation':raise ValueError('Requires a thinking experiment directory')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(record['checkpoint']['directory'],local_files_only=True)
    tokenizer.backend_tokenizer.normalizer=None
    decode=lambda ids:tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    display=TraceDisplay(decode,args.show,from_now=args.from_now)
    print('Watching',base,flush=True)
    print('Saved checkpoints update about every 30 seconds. Ctrl-C stops this viewer only.',flush=True)
    previous=None;waiting=False
    while True:
        try:
            record,progress,trace=load_snapshot(base)
        except FileNotFoundError:
            if not waiting:print('Waiting for the first/next saved trace checkpoint...',flush=True);waiting=True
            if args.once:return
            time.sleep(args.poll_seconds);continue
        waiting=False
        signature=(progress['case_id'],progress['method'],trace['status'],trace.get('phase'),trace.get('elapsed_seconds'),
            len(trace['reasoning_token_ids']),len(trace['generated_steps']))
        if signature!=previous:display.update(progress,trace);previous=signature
        if args.once:return
        if record['status'] in ('complete','complete_with_failures','interrupted'):
            print('\n[Run status:',record['status']+']',flush=True);return
        time.sleep(args.poll_seconds)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help='Directory containing results.json and progress.json')
    parser.add_argument('--show',choices=('both','reasoning','output'),default='both')
    parser.add_argument('--from-now',action='store_true',help='Skip text already present at attachment; later checkpoints and reviews are shown normally')
    parser.add_argument('--once',action='store_true',help='Display the latest checkpoint and exit')
    parser.add_argument('--poll-seconds',type=float,default=1)
    args=parser.parse_args()
    if args.poll_seconds<=0:parser.error('Use a positive polling interval')
    try:watch(args)
    except KeyboardInterrupt:print('\n[Viewer stopped; inference is unaffected.]')
