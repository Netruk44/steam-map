#!/usr/bin/env python3
"""Target-filtered CPU/GPU coverage comparison of named-worker Metal traces."""
import argparse
from bisect import bisect_right
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET
from analyze_metal_trace import load, merged_intervals
from common import file_sha, save


def gap_intervals(intervals, lo, hi):
    gaps = []
    cursor = lo
    for a, b in merged_intervals((max(lo, a), min(hi, b)) for a, b in intervals if a < hi and b > lo):
        if a > cursor:gaps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < hi:gaps.append((cursor, hi))
    return gaps


def contains(intervals, starts, value):
    index = bisect_right(starts, value)-1
    return index >= 0 and intervals[index][0] <= value < intervals[index][1]


def summarize_window(intervals, lo, hi):
    active = merged_intervals((max(lo, a), min(hi, b)) for a, b in intervals if a < hi and b > lo)
    gaps = gap_intervals(active, lo, hi)
    duration = hi-lo
    lengths = sorted(b-a for a, b in gaps)
    occupied = sum(b-a for a, b in active)
    summary = {'seconds': duration/1e9, 'encoder_span_fraction': occupied/duration,
               'encoder_span_seconds': occupied/1e9, 'gap_seconds': sum(lengths)/1e9,
               'gap_count': len(gaps), 'median_gap_us': statistics.median(lengths)/1000 if lengths else 0,
               'p95_gap_us': lengths[int(.95*(len(lengths)-1))]/1000 if lengths else 0,
               'maximum_gap_ms': max(lengths, default=0)/1e6,
               'gap_thresholds': {str(us): {'count': sum(n >= us*1000 for n in lengths),
                                           'seconds': sum(n for n in lengths if n >= us*1000)/1e9}
                                  for us in [100, 500, 1000, 5000]}}
    bins = []
    width = 20_000_000
    index = 0
    for start in range(lo, hi, width):
        end = min(hi, start+width)
        while index < len(active) and active[index][1] <= start:index += 1
        total = 0;cursor = index
        while cursor < len(active) and active[cursor][0] < end:
            a, b = active[cursor];total += max(0, min(end, b)-max(start, a));cursor += 1
        bins.append({'seconds_from_pass_start': (start-lo)/1e9,
                     'encoder_span_fraction': total/(end-start)})
    summary['timeline_20ms'] = bins
    return summary


def analyze(directory):
    toc = ET.parse(directory/'toc.xml').getroot()
    run = toc.find('run');target = run.find('info/target/process')
    if target.get('return-exit-status') != '0':raise ValueError('Profile workload did not exit cleanly')
    pid, process = int(target.get('pid')), target.get('name')
    origin = datetime.fromisoformat(run.findtext('info/summary/start-date')).timestamp()
    work = json.loads((directory/'workload/workload.json').read_text())
    if work['status'] != 'complete':raise ValueError('Incomplete profiling workload')
    windows = [(int((p['start_unix']-origin)*1e9), int((p['end_unix']-origin)*1e9)) for p in work['runs']]
    root, resolve = load(directory/'gpu-intervals.xml')
    schema = root.find('.//schema')
    columns = {c.findtext('mnemonic'): i for i, c in enumerate(schema.findall('col'))}
    intervals, latencies, channels = [], [], Counter()
    categories = {'target': [], 'unattributed': [], 'known_other': []}
    for row in root.findall('.//row'):
        if resolve(row[columns['state']]).get('fmt') != 'Active':continue
        a = int(resolve(row[columns['start']]).text)
        b = a+int(resolve(row[columns['duration']]).text)
        if not any(a < hi and b > lo for lo, hi in windows):continue
        owner = resolve(row[columns['process']])
        category = ('target' if owner.get('fmt') == f'{process} ({pid})' else
                    'unattributed' if owner.tag == 'sentinel' or not owner.get('fmt') else 'known_other')
        categories[category].append((a, b))
        if category != 'target':continue
        intervals.append((a, b))
        latencies.append(int(resolve(row[columns['start-latency']]).text)/1e6)
        channels[resolve(row[columns['channel-name']]).get('fmt', '')] += 1
    passes = [summarize_window(intervals, lo, hi) for lo, hi in windows]
    active = merged_intervals(intervals);starts = [a for a, _ in active]
    seconds = sum(p['seconds'] for p in passes)
    occupied = sum(p['encoder_span_seconds'] for p in passes)
    result = {'workers': work['workers'], 'target_pid': pid, 'source_ids': work['cases'],
              'seconds': seconds, 'encoder_span_fraction': occupied/seconds,
              'encoder_span_seconds': occupied, 'gap_seconds': seconds-occupied,
              'passes': passes, 'channels': dict(channels), 'active_encoder_rows': len(intervals),
              'median_cpu_to_gpu_latency_ms': statistics.median(latencies) if latencies else None,
              'process_cpu_seconds': sum(p['process_cpu_seconds'] for p in work['runs']),
              'process_cpu_cores': sum(p['process_cpu_seconds'] for p in work['runs'])/seconds,
              'logical_cpus': work['logical_cpus'], 'reviews_per_second_profiled': len(work['cases'])*len(passes)/seconds,
              'gpu_interpretation': 'Union of target active encoder intervals, including internal stalls; not shader/SM occupancy or bandwidth utilization.',
              'latency_interpretation': 'Reported CPU-to-GPU interval latency includes queueing; it is not CPU command-encoding time.'}
    device_intervals = [span for spans in categories.values() for span in spans]
    device_passes = [summarize_window(device_intervals, lo, hi) for lo, hi in windows]
    possible_target = categories['target']+categories['unattributed']
    possible_passes = [summarize_window(possible_target, lo, hi) for lo, hi in windows]
    result['device_passes'] = device_passes
    result['device_encoder_span_seconds'] = sum(p['encoder_span_seconds'] for p in device_passes)
    result['device_encoder_span_fraction'] = result['device_encoder_span_seconds']/seconds
    result['device_gap_seconds'] = seconds-result['device_encoder_span_seconds']
    result['target_plus_unattributed_span_fraction'] = sum(p['encoder_span_seconds'] for p in possible_passes)/seconds
    result['attribution'] = {name: {'rows': len(spans),
                                  'span_seconds': sum(summarize_window(spans, lo, hi)['encoder_span_seconds'] for lo, hi in windows)}
                             for name, spans in categories.items()}
    result['attribution_interpretation'] = ('Unattributed rows have no process owner in the export. Target-only coverage is incomplete when these contain target work; '
                                             'target-plus-unattributed is an envelope, not proof of ownership. Device coverage also includes known other processes.')
    del root, resolve
    root, resolve = load(directory/'cpu-samples.xml')
    threads = Counter();states = Counter();gap_threads = Counter();active_threads = Counter()
    for row in root.findall('.//row'):
        ts = int(resolve(row[0]).text)
        if not any(lo <= ts < hi for lo, hi in windows):continue
        thread = resolve(row[1]);owner = thread.find('process')
        if owner is None or resolve(owner).get('fmt') != f'{process} ({pid})':continue
        kind = resolve(row[6]).get('fmt');state = resolve(row[3]).get('fmt')
        if kind != 'Timer Fired':continue
        states[state] += 1
        if state != 'Running':continue
        name = thread.get('fmt', '')
        threads[name] += 1
        (active_threads if contains(active, starts, ts) else gap_threads)[name] += 1
    result['running_cpu_samples_by_thread'] = dict(threads)
    result['timer_sample_states'] = dict(states)
    result['running_cpu_samples_during_active_encoder_spans'] = dict(active_threads)
    result['running_cpu_samples_during_encoder_gaps'] = dict(gap_threads)
    result['cpu_interpretation'] = 'Resource-usage CPU seconds include all target threads. Timer-running samples locate thread activity; sample counts alone are not CPU utilization.'
    save(directory/'worker-analysis.json', result)
    return result


def compare(directory):
    results = {name: analyze(directory/name) for name in ['single', 'dual']}
    if results['single']['source_ids'] != results['dual']['source_ids']:
        raise ValueError('Different profiling source membership/order')
    from benchmark_batches import compare as compare_rows
    a = json.loads((directory/'single/workload/pass-1.json').read_text())['rows']
    comparisons = []
    for name in ['single', 'dual']:
        for n in range(1, len(results[name]['passes'])+1):
            b = json.loads((directory/name/f'workload/pass-{n}.json').read_text())['rows']
            comparisons.append({'mode': name, 'pass': n, **compare_rows(a, b)})
    report = {'modes': results, 'output_comparisons': comparisons,
              'implementation_sha256': file_sha(__file__)}
    save(directory/'comparison.json', report)
    print(json.dumps({k: {n: r[n] for n in ['workers', 'seconds', 'encoder_span_fraction', 'gap_seconds',
                                          'device_encoder_span_fraction', 'target_plus_unattributed_span_fraction',
                                          'process_cpu_cores', 'reviews_per_second_profiled', 'median_cpu_to_gpu_latency_ms']}
                      for k, r in results.items()}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('directory', type=Path)
    compare(p.parse_args().directory)
