#!/usr/bin/env python3
"""Standalone figure and HTML for the matched worker trace comparison."""
import argparse
import html
import json
from pathlib import Path


def render(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    report = json.loads((directory/'comparison.json').read_text())
    values = [report['modes'][name] for name in ['single', 'dual']]
    labels = ['One worker', 'Two workers'];colors = ['#3976a8', '#d17b32']
    fig = plt.figure(figsize=(11, 6.4), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    coverage = fig.add_subplot(grid[0, 0]);cpu = fig.add_subplot(grid[0, 1]);timeline = fig.add_subplot(grid[1, :])
    fractions = [v['device_encoder_span_fraction']*100 for v in values]
    coverage.bar(labels, fractions, color=colors)
    coverage.set_ylim(0, 108);coverage.set_ylabel('All-device encoder span coverage (%)')
    coverage.set_title('All device activity, including unattributed spans')
    for n, value in enumerate(fractions):coverage.text(n, value+2, f'{value:.1f}%', ha='center')
    cores = [v['process_cpu_cores'] for v in values]
    cpu.bar(labels, cores, color=colors);cpu.set_ylim(0, max(cores)*1.32)
    cpu.set_ylabel('Process CPU seconds / wall second')
    cpu.set_title('More host activity, still a small machine-wide share')
    for n, value in enumerate(cores):
        cpu.text(n, value+.025, f'{value:.2f} cores\n{100*value/values[n]["logical_cpus"]:.1f}% over {values[n]["logical_cpus"]} logical CPUs', ha='center', fontsize=9)
    first = [v['device_passes'][0] for v in values]
    width = max(len(v['timeline_20ms']) for v in first)
    matrix = np.full((2, width), np.nan)
    for n, value in enumerate(first):
        matrix[n, :len(value['timeline_20ms'])] = [b['encoder_span_fraction'] for b in value['timeline_20ms']]
    cmap = plt.get_cmap('viridis').copy();cmap.set_bad('#eeeeee')
    image = timeline.imshow(matrix, extent=[0, width*.02, 1.5, -.5], aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    timeline.set_yticks([0, 1], labels);timeline.set_xlabel('Seconds since first measured traversal began')
    timeline.set_title('First traversal: encoder span coverage in 20 ms bins; grey after completion')
    fig.colorbar(image, ax=timeline, label='Encoder coverage', fraction=.025, pad=.015)
    fig.suptitle('Shared-weight segmentation: matched Metal traces\nDevice coverage includes other/unattributed work and internal stalls; it is not shader occupancy.', fontsize=12)
    fig.savefig(directory/'comparison.png', dpi=160)
    fig.savefig(directory/'comparison.svg')
    plt.close(fig)
    content = ['<!doctype html><meta charset="utf-8"><title>Worker Metal trace comparison</title>',
               '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 16px;color:#172331;background:#f4f6f8}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #bbc5cf;padding:10px;text-align:left}img{width:100%;margin:18px 0}a{color:#235c86}</style>',
               '<h1>One versus two shared-weight workers</h1>',
               '<p>Same 64 eligible reviews; four measured warmed traversals each. Batch size eight per worker. Loading, warmup and result-file writes excluded. These profiles are separate from the untraced throughput benchmark.</p>',
               '<table><tr><th>Workers</th><th>All-device encoder coverage</th><th>Identified target coverage</th><th>Device gap ms/review</th><th>Process CPU cores</th><th>Profiled reviews/s</th></tr>']
    for v in values:
        reviews = len(v['source_ids'])*len(v['passes'])
        content.append(f'<tr><td>{v["workers"]}</td><td>{100*v["device_encoder_span_fraction"]:.2f}%</td>'+
                       f'<td>{100*v["encoder_span_fraction"]:.2f}%</td><td>{1000*v["device_gap_seconds"]/reviews:.2f}</td><td>{v["process_cpu_cores"]:.3f}</td>'+
                       f'<td>{v["reviews_per_second_profiled"]:.2f}</td></tr>')
    content.append('</table><img src="comparison.svg" alt="Matched GPU coverage, process CPU use and first-pass timeline">')
    content.append('<p>Coverage is the union of all-device active encoder spans, including internal stalls and other processes. It does not measure shader-core occupancy or memory-bandwidth utilization. Many dual-worker intervals have no owning process in the export: target-only coverage omits them, while all-device coverage includes them without assuming ownership. CPU-to-GPU interval latency includes queueing and only covers correlated intervals. CPU core equivalents come from process resource usage, not sampling counts. The timing heatmap aligns traversal starts; independent scheduling means columns need not represent the same review/kernel.</p>')
    content.append('<p><a href="single/metal-system.trace">Single-worker Instruments recording</a> · <a href="dual/metal-system.trace">Two-worker Instruments recording</a> · <a href="comparison.json">Raw comparison</a></p>')
    content.append('<h2>CPU running samples by thread</h2><p>Timer samples locate activity; they are not CPU-utilization percentages.</p><table><tr><th>Mode</th><th>Thread</th><th>Running samples</th></tr>')
    for v in values:
        for thread, count in sorted(v['running_cpu_samples_by_thread'].items(), key=lambda item: -item[1]):
            content.append(f'<tr><td>{v["workers"]} workers</td><td>{html.escape(thread)}</td><td>{count}</td></tr>')
    content.append('</table>')
    (directory/'index.html').write_text('\n'.join(content))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('directory', type=Path)
    render(p.parse_args().directory)
