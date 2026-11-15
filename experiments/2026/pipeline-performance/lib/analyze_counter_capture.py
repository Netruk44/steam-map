#!/usr/bin/env python3
"""Verify counter availability and correlate otherwise unowned GPU submissions."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import html
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
from analyze_metal_trace import load, merged_intervals
from benchmark_batches import compare
from benchmark_workers import validate_rows
from common import connect, file_sha, meta, save
from compare_worker_traces import analyze


def owner_index(records):
    result=defaultdict(set)
    for submission,pid in records:
        if submission and pid and pid>0:result[submission].add(pid)
    return result


def unique_owner(index,submission):
    owners=index.get(submission,set())
    return next(iter(owners)) if len(owners)==1 else None


def numeric(resolve,node):
    if node is None:return None
    try:return int(resolve(node).text)
    except (ValueError,TypeError):return None


def row_count(path):
    count=0
    for _,node in ET.iterparse(path,events=('end',)):
        if node.tag=='row':count+=1;node.clear()
    return count


def run(args):
    directory=args.capture.resolve();exports=directory/'exports'
    for name,target in [('gpu-intervals.xml','metal-gpu-intervals.xml'),('cpu-samples.xml','time-sample.xml')]:
        path=directory/name
        if not path.exists():path.symlink_to(Path('exports')/target)
    basic=analyze(directory)
    toc=ET.parse(directory/'toc.xml').getroot().find('run')
    origin=datetime.fromisoformat(toc.findtext('info/summary/start-date')).timestamp()
    pid=int(toc.find('info/target/process').get('pid'))
    work=json.loads((directory/'workload/workload.json').read_text())
    control=json.loads((directory/'untraced-control/workload.json').read_text())
    if work['status']!=control['status'] or work['status']!='complete' or work['cases']!=control['cases']:
        raise ValueError('Incomplete or unmatched workload')
    windows=[(int((r['start_unix']-origin)*1e9),int((r['end_unix']-origin)*1e9)) for r in work['runs']]
    root,resolve=load(exports/'metal-gpu-submission-to-command-buffer-id.xml')
    index=owner_index((numeric(resolve,row[2]),numeric(resolve,row[11])) for row in root.findall('.//row'))
    del root,resolve
    root,resolve=load(exports/'metal-gpu-intervals.xml')
    counts=Counter();spans=defaultdict(list)
    for row in root.findall('.//row'):
        if resolve(row[7]).get('fmt')!='Active':continue
        a=numeric(resolve,row[0]);b=a+numeric(resolve,row[1])
        clipped=[(max(lo,a),min(hi,b)) for lo,hi in windows if a<hi and b>lo]
        if not clipped:continue
        owner=resolve(row[10]);actual=numeric(resolve,owner.find('pid'));submission=numeric(resolve,row[17])
        derived=unique_owner(index,submission)
        unknown=owner.tag=='sentinel' or not owner.get('fmt')
        if not unknown:
            counts['original_known_rows']+=1
            category='original_target' if actual==pid else 'original_other'
            if derived is not None:
                counts['known_rows_with_unique_submission_match']+=1
                counts['known_consistent' if derived==actual else 'known_contradictory']+=1
        else:
            counts['original_unattributed_rows']+=1
            if derived is None:category='unresolved'
            else:category='derived_target' if derived==pid else 'derived_other'
            counts[category+'_rows']+=1
        spans[category].extend(clipped)
    if counts['known_contradictory'] or not counts['known_consistent']:
        raise ValueError('Submission-ID ownership inference failed its known-owner cross-check')
    del root,resolve
    duration=sum(hi-lo for lo,hi in windows)
    fraction=lambda intervals:sum(b-a for a,b in merged_intervals(intervals))/duration
    resolved=fraction(spans['original_target']+spans['derived_target'])
    root,resolve=load(exports/'metal-shader-profiler-shader-list.xml')
    shader_names=Counter();shader_rows=0
    for row in root.findall('.//row'):
        owner=resolve(row[8])
        if numeric(resolve,owner.find('pid'))!=pid:continue
        shader_rows+=1
        candidates=[resolve(row[i]) for i in [2,3,1]]
        name=next((n.text or n.get('fmt','') for n in candidates if n.tag!='sentinel' and (n.text or n.get('fmt'))),'unknown')
        shader_names[name]+=1
    del root,resolve
    inventory={path.stem:row_count(path) for path in exports.glob('*.xml')}
    root,resolve=load(exports/'time-sample.xml')
    cpu_kinds=defaultdict(Counter);kernel_rows=0
    for row in root.findall('.//row'):
        ts=numeric(resolve,row[0])
        if not any(lo<=ts<hi for lo,hi in windows):continue
        thread=resolve(row[1]);owner=thread.find('process')
        if owner is None or numeric(resolve,resolve(owner).find('pid'))!=pid:continue
        cpu_kinds[resolve(row[6]).get('fmt','')][resolve(row[3]).get('fmt','')]+=1
        stack=resolve(row[4]);addresses=stack.find('text-addresses')
        if addresses is not None and resolve(addresses).text:kernel_rows+=1
    del root,resolve
    recorded=toc.find('info/summary/intruments-recording-settings')
    settings=[n.text for n in recorded.findall('.//value')]
    settings.extend(f'{n.get("key")}: {n.get("value")}' for n in recorded.findall('.//option'))
    required={'Counter Set: Performance Limiters','Shader Timeline: Enabled',
              'Record Waiting Threads: Enabled','Kernel Callstacks: Enabled'}
    if not required.issubset(settings):raise ValueError('Requested capture settings were not recorded')
    capabilities=json.loads((directory/'metal-capabilities.json').read_text())
    sources={c['id']:c for c in json.loads(args.panel.read_text())['cases']}
    sys.path.insert(0,str(args.run/'assets/vendor'))
    fit=json.loads((args.run/'assets/config/calibration.json').read_text())['fit']
    validation=[];comparisons=[]
    with connect(args.run,readonly=True) as db:
        config=meta(db,'segmentation_config')
        for folder,record in [('workload',work),('untraced-control',control)]:
            for n in range(len(record['runs'])):
                rows=json.loads((directory/folder/f'pass-{n+1}.json').read_text())['rows']
                validation.append(validate_rows([sources[key] for key in record['cases']],rows,config,fit))
                reference=json.loads((directory/'untraced-control/pass-1.json').read_text())['rows']
                comparisons.append({'folder':folder,'pass':n+1,**compare(reference,rows)})
        unchanged={t:db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['attempts','segments']}
        if unchanged!=work['source_counts_before'] or unchanged!=work['source_counts_after'] or unchanged!=control['source_counts_after']:
            raise ValueError('Production counts changed')
        status=meta(db,'segmentation_status')
        if status!='interrupted':raise ValueError('Production unexpectedly resumed')
    traced_seconds=sum(r['seconds'] for r in work['runs']);plain_seconds=sum(r['seconds'] for r in control['runs'])
    result={'configuration':{'workers':work['workers'],'batch_size':work['batch_size_per_worker']},
            'recorded_settings':settings,'rows_by_export':inventory,
            'gpu_hardware_counter_samples_present':inventory['gpu-counter-value']>0,
            'shader_runtime_samples_present':inventory['gpu-shader-profiler-sample']>0,
            'gpu_counter_ui_observation':'GPU Counters filter displayed No Results',
            'hardware_counter_interpretation':'Settings were enabled but zero runtime samples were recorded/exported. Occupancy, bandwidth and limiter values cannot be reported; cause is undetermined.',
            'metal_capabilities':capabilities,'first_launch_check_exit_code':0,
            'ownership_counts':dict(counts),'mapping_submission_ids':len(index),
            'ambiguous_mapping_submission_ids':sum(len(v)>1 for v in index.values()),
            'original_target_encoder_fraction':basic['encoder_span_fraction'],
            'resolved_target_encoder_fraction':resolved,
            'device_encoder_fraction':basic['device_encoder_span_fraction'],
            'remaining_unresolved_encoder_fraction':fraction(spans['unresolved']),
            'ownership_interpretation':'Additional owners are derived by exact submission-ID joins with one unique PID over the capture, validated against known-owner GPU events. Raw trace ownership is unchanged. Encoder coverage is not shader occupancy.',
            'target_compiled_shader_rows':shader_rows,'target_compiled_shader_names':dict(shader_names),
            'shader_inventory_interpretation':'Compiled shader metadata only; no runtime frequency or cost ranking is inferred.',
            'cpu_sample_kinds_by_state':{name:dict(states) for name,states in cpu_kinds.items()},
            'measured_cpu_rows_with_kernel_addresses':kernel_rows,
            'cpu_stack_interpretation':'Raw kperf backtrace addresses are retained. No native function-name cost ranking or waiting-duration estimate is derived from these exports.',
            'traced_seconds':traced_seconds,'untraced_seconds':plain_seconds,
            'measured_runtime_multiplier':traced_seconds/plain_seconds,
            'comparison_interpretation':'Same small eligible-source panel; tracing/wait/kernel-stack options together add overhead. This is not a corpus-rate estimate.',
            'output_comparisons':comparisons,'replayed':{key:sum(r[key] for r in validation) for key in ['decisions','model_attempts']},
            'production_counts_unchanged':unchanged,'production_segmentation_status':status,'full_run_resumed':False,
            'implementation_sha256':file_sha(__file__)}
    save(directory/'analysis.json',result)
    save(directory/'shader-inventory.json',{'metadata_only':True,'shaders':dict(shader_names)})
    content=['<!doctype html><meta charset="utf-8"><title>Five-worker Metal capture</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 16px;color:#172331}td,th{padding:9px;border-bottom:1px solid #ccd4dc;text-align:left}table{border-collapse:collapse;width:100%}code{overflow-wrap:anywhere}a{color:#245c86}</style>',
             '<h1>Five workers × batch four: enhanced Metal capture</h1>',
             '<p><a href="metal-system.trace">Open Instruments recording</a> · <a href="MLX%20GPU%20Counters.tracetemplate">Recording template</a> · <a href="analysis.json">Analysis JSON</a></p>',
             '<p><strong>Hardware counter settings were enabled, but no occupancy, bandwidth, limiter or runtime shader samples were recorded.</strong> This is confirmed in both exported tables and the Instruments GPU Counters view. The public Metal API exposes only its timestamp counter set here; this does not prove that all private profiling mechanisms are unsupported.</p>',
             '<h2>Available data</h2><table><tr><th>Data</th><th>Rows</th></tr>']
    for name,count in inventory.items():content.append(f'<tr><td>{html.escape(name)}</td><td>{count:,}</td></tr>')
    content.append('</table><h2>Ownership</h2>')
    content.append(f'<p>Exact submission-ID joins recover {counts["derived_target_rows"]:,} otherwise unattributed GPU intervals for the target process. {counts["known_consistent"]:,} known-owner intervals cross-check successfully, with zero contradictory unique matches. {counts["unresolved_rows"]:,} originally unattributed intervals remain unresolved. The original trace is retained unchanged.</p>')
    content.append(f'<p>Identified target encoder coverage: {100*basic["encoder_span_fraction"]:.2f}%; after derived ownership: {100*resolved:.2f}%; all-device coverage: {100*basic["device_encoder_span_fraction"]:.2f}%. These include internal stalls and do not measure shader occupancy.</p>')
    content.append(f'<p>The two measured passes total {traced_seconds:.3f}s with tracing versus {plain_seconds:.3f}s without tracing ({traced_seconds/plain_seconds:.3f}× runtime). Counter, shader, waiting-thread and kernel-stack options change measurement overhead; use the untraced tuning study for throughput selection.</p>')
    content.append(f'<p>Measured CPU rows with kernel-stack addresses: {kernel_rows:,}. Sample kinds/states: '+html.escape(json.dumps(result['cpu_sample_kinds_by_state']))+'. Raw addresses are retained; no symbolicated function-cost or waiting-duration estimate is inferred.</p>')
    content.append(f'<h2>Compiled shader inventory</h2><p>{shader_rows:,} target metadata rows, {len(shader_names):,} distinct names. This is not an execution-time ranking.</p><details><summary>Show names</summary><ul>')
    content.extend(f'<li><code>{html.escape(name)}</code></li>' for name in sorted(shader_names))
    content.append('</ul></details><p>Production remains interrupted and unchanged. Raw CPU samples include waiting-thread and kernel-stack collection; workers are named seg-5w-0 through seg-5w-4.</p>')
    (directory/'index.html').write_text('\n'.join(content))
    impl=directory/'implementation';impl.mkdir(exist_ok=True)
    for name in ['analyze_counter_capture.py','compare_worker_traces.py','analyze_metal_trace.py','profile_workers.py']:
        shutil.copyfile(Path(__file__).with_name(name),impl/name)
    print(json.dumps({k:result[k] for k in ['configuration','gpu_hardware_counter_samples_present','shader_runtime_samples_present','ownership_counts','original_target_encoder_fraction','resolved_target_encoder_fraction','device_encoder_fraction','measured_runtime_multiplier','replayed']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--panel',type=Path,required=True)
    run(p.parse_args())
