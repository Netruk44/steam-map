#!/usr/bin/env python3
"""Target-only steady-state summaries from xctrace XML exports."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET
from common import file_sha,save


def merged_intervals(intervals):
    merged=[]
    for start,end in sorted(intervals):
        if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:merged.append((start,end))
    return merged


def load(path):
    root=ET.parse(path).getroot();ids={n.get('id'):n for n in root.iter() if n.get('id')}
    def resolve(node):return ids[node.get('ref')] if node.get('ref') else node
    return root,resolve


def analyze(directory):
    toc=ET.parse(directory/'toc.xml').getroot()
    run=toc.find('run');target=run.find('info/target/process')
    pid=int(target.get('pid'));name=target.get('name')
    start=datetime.fromisoformat(run.findtext('info/summary/start-date')).timestamp()
    work=json.loads((directory/'workload/workload.json').read_text())
    lo=int((work['measurement_start_unix']-start)*1e9);hi=int((work['measurement_end_unix']-start)*1e9)
    root,resolve=load(directory/'gpu-intervals.xml')
    intervals=[];latencies=[];labels=Counter();target_rows=0
    for row in root.findall('.//row'):
        if resolve(row[10]).get('fmt')!=f'{name} ({pid})':continue
        begin=int(resolve(row[0]).text);duration=int(resolve(row[1]).text)
        if begin>=hi or begin+duration<=lo:continue
        target_rows+=1
        label=resolve(row[6]).get('fmt','').split(f' ({name} (')[0]
        if int(resolve(row[5]).text)>0:labels[label]+=1
        # Nesting levels are display lanes; overlapping active encoders can
        # extend past a depth-zero interval. Union all depths before summing.
        if resolve(row[7]).get('fmt')=='Active':
            intervals.append((max(lo,begin),min(hi,begin+duration)))
            latencies.append(int(resolve(row[4]).text)/1e6)
    combined=merged_intervals(intervals)
    occupied=sum(b-a for a,b in combined);gaps=[];cursor=lo
    for a,b in combined:
        if a>cursor:gaps.append(a-cursor)
        cursor=max(cursor,b)
    if cursor<hi:gaps.append(hi-cursor)
    result={'target_pid':pid,'measurement_seconds':(hi-lo)/1e9,'target_gpu_rows':target_rows,
        'active_encoder_intervals':len(intervals),'encoder_span_union_seconds':occupied/1e9,
        'encoder_span_fraction':occupied/(hi-lo),'gap_seconds':sum(gaps)/1e9,
        'gap_count':len(gaps),'median_gap_us':statistics.median(gaps)/1000 if gaps else 0,
        'p95_gap_us':sorted(gaps)[int(.95*(len(gaps)-1))]/1000 if gaps else 0,
        'median_cpu_to_gpu_latency_ms':statistics.median(latencies) if latencies else None,
        'nested_gpu_labels':labels.most_common(12),
        'gpu_interpretation':'Union of target active encoder spans, not shader/SM occupancy; includes stalls inside an encoder. Shader Timeline was disabled.'}
    del root,resolve
    root,resolve=load(directory/'cpu-samples.xml')
    kinds={};threads={}
    for row in root.findall('.//row'):
        ts=int(resolve(row[0]).text)
        if not lo<=ts<=hi:continue
        thread=resolve(row[1]);process=thread.find('process')
        if process is None or resolve(process).get('fmt')!=f'{name} ({pid})':continue
        state=resolve(row[3]).get('fmt');kind=resolve(row[6]).get('fmt')
        kinds.setdefault(kind,Counter())[state]+=1
        threads.setdefault(kind,Counter())[thread.get('fmt','')]+=1
    result['cpu_sample_states_by_kind']={k:dict(v) for k,v in kinds.items()}
    result['cpu_sample_threads_by_kind']={k:v.most_common(8) for k,v in threads.items()}
    result['cpu_interpretation']='Sample counts separated by collection kind; not aggregate machine CPU utilization. Raw stack addresses are not attributed to Python functions.'
    result['implementation_sha256']=file_sha(__file__)
    save(directory/'analysis.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    analyze(p.parse_args().directory)
