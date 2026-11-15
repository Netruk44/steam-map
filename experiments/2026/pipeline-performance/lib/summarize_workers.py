#!/usr/bin/env python3
"""Worker throughput, allocation and same-batch-width agreement summaries."""
import argparse
import html
import json
from pathlib import Path
from benchmark_batches import compare
from common import save
from summarize_batches import summarize


def report(directory, panel):
    summarize(directory, panel, 'main8')
    manifest = json.loads((directory/'manifest.json').read_text())
    summary = json.loads((directory/'summary.json').read_text())
    comparisons = {}
    for mode, control in [('thread8', 'main8'), ('dual4', 'main4'), ('dual8', 'main8')]:
        if mode not in summary or control not in summary:continue
        comparisons[mode] = {'control': control, 'trials': []}
        for trial in [t for t in manifest['trials'] if t['mode'] == mode]:
            index = trial['repeat'] + 1
            comparisons[mode]['trials'].append({
                group: compare(json.loads((directory/f'{control}-{index}-{group}.json').read_text())['rows'],
                               json.loads((directory/f'{mode}-{index}-{group}.json').read_text())['rows'])
                for group in trial['groups']})
    for mode, result in summary.items():
        trials = [t for t in manifest['trials'] if t['mode'] == mode]
        memory = [g['memory'] for t in trials for g in t['groups'].values()]
        result['memory'] = {key: max((m[key] for m in memory if m[key] is not None), default=None)
                            for key in ['peak_active_mlx_bytes', 'sampled_peak_rss_bytes', 'sampled_peak_system_wired_bytes']}
        result['uniform_pass_rates'] = [t['groups']['uniform']['reviews_per_second'] for t in trials]
        result['same_width_control'] = comparisons.get(mode)
        result['self_raw_and_decision_differences'] = sum(len(c['differences']) for t in trials for c in t['self_comparisons'].values())
        result['allocation_after_worker_cleanup_bytes'] = [t['active_mlx_bytes'] for t in trials]
    save(directory/'summary.json', summary)
    content = ['<h2>Worker memory and controls</h2>',
               '<p>One shared evaluated model; private tokenizers, caches, grammar and PRNGs. '
               'MLX peak measures active allocations, not the entire process. Wired RAM is system-wide and sampled every 0.5s. '
               'RSS does not necessarily include all Metal allocations. Shared weights: '
               f'{manifest["model_parameter_bytes"]/2**30:.2f} GiB. Warmup/loading and extra independent replay checks excluded.</p>',
               '<table><tr><th>Mode</th><th>Uniform pass rates/s</th><th>Peak MLX GiB</th><th>Sampled wired GiB/system</th><th>Self-repeat differences</th></tr>']
    for mode, result in summary.items():
        memory = result['memory']
        content.append(f'<tr><td>{html.escape(mode)}</td><td>'+', '.join(f'{n:.2f}' for n in result['uniform_pass_rates'])+
                       f'</td><td>{memory["peak_active_mlx_bytes"]/2**30:.2f}</td>'+
                       f'<td>{memory["sampled_peak_system_wired_bytes"]/2**30:.2f}</td>'+
                       f'<td>{result["self_raw_and_decision_differences"]}</td></tr>')
    content.append('</table><p>Whole source batches are assigned round-robin to workers, preserving serial batch membership at the same per-worker batch width. '
                   'This can leave an uneven tail, especially for the twelve-review diagnostic groups. Rates are measured over both workers together, not summed per-worker rates.</p>')
    content.append('<h3>Same batch-width controls</h3><table><tr><th>Comparison</th><th>Uniform selected decisions equal</th><th>Uniform all attempts equal</th></tr>')
    for mode, result in comparisons.items():
        groups = [t['uniform'] for t in result['trials']]
        content.append(f'<tr><td>{mode} vs {result["control"]}</td><td>'+str(sum(g['selected_decisions_exact_reviews'] for g in groups))+
                       '/'+str(sum(g['reviews'] for g in groups))+'</td><td>'+str(sum(g['all_attempts_exact_reviews'] for g in groups))+
                       '/'+str(sum(g['reviews'] for g in groups))+'</td></tr>')
    content.append('</table>')
    path = directory/'index.html'
    text = path.read_text()
    text = text.replace('<h2>Source evidence</h2>', '\n'.join(content)+'<h2>Source evidence</h2>')
    path.write_text(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', type=Path, required=True);p.add_argument('--panel', type=Path, required=True)
    a = p.parse_args();report(a.benchmark, a.panel)
