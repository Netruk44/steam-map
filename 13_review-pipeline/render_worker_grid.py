#!/usr/bin/env python3
"""Screening heatmap, held-out timing ranges and inspectable source differences."""
import argparse
import copy
import html
import json
import math
from pathlib import Path
from common import file_sha, save


def control_normalized(manifests, control='2x8'):
    if len({m['panel_sha256'] for m in manifests}) != 1:
        raise ValueError('Control normalization requires the same source panel')
    ratios = {}
    for m in manifests:
        controls = {t['repeat']: t['groups']['uniform']['reviews_per_second'] for t in m['trials'] if t['mode'] == control}
        for t in m['trials']:
            if t['repeat'] not in controls:raise ValueError('Missing same-pass control')
            ratios.setdefault(t['mode'], []).append(t['groups']['uniform']['reviews_per_second']/controls[t['repeat']])
    return {mode: {'speedup_over_2x8': math.exp(sum(math.log(v) for v in values)/len(values)),
                   'pass_ratios': values} for mode, values in ratios.items()}


def merge_summaries(summaries):
    result = {}
    for summary in summaries:
        for mode, value in summary.items():
            if mode not in result:
                result[mode] = copy.deepcopy(value);continue
            combined = result[mode]
            combined['after_worker_cleanup_bytes'] += value['after_worker_cleanup_bytes']
            for group, other in value['groups'].items():
                current = combined['groups'][group]
                for key in ['reviews', 'seconds', 'model_jobs', 'generated_tokens', 'unresolved', 'same_final_decisions', 'self_differences']:
                    current[key] += other[key]
                current['pass_rates'] += other['pass_rates']
                current['peak_active_mlx_bytes'] = max(current['peak_active_mlx_bytes'], other['peak_active_mlx_bytes'])
                current['reviews_per_second'] = current['reviews']/current['seconds']
    return result


def render(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    screen = json.loads((args.screen/'summary.json').read_text())
    validation = json.loads((args.validation/'summary.json').read_text())
    manifest = json.loads((args.validation/'manifest.json').read_text())
    screen_manifest = json.loads((args.screen/'manifest.json').read_text())
    sources = {c['id']: c for c in json.loads(args.panel.read_text())['cases']}
    if manifest['status'] != 'complete':raise ValueError('Finish validation first')
    args.output.mkdir(exist_ok=True, parents=True)
    workers = sorted({v['workers'] for v in screen.values()})
    sizes = sorted({v['batch_size'] for v in screen.values()})
    matrix = np.full((len(workers), len(sizes)), np.nan)
    for value in screen.values():
        matrix[workers.index(value['workers']), sizes.index(value['batch_size'])] = value['groups']['uniform']['reviews_per_second']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    image = axes[0].imshow(matrix, origin='lower', aspect='auto', cmap='YlGnBu')
    axes[0].set_xticks(range(len(sizes)), sizes);axes[0].set_yticks(range(len(workers)), workers)
    axes[0].set_xlabel('Batch size per worker');axes[0].set_ylabel('Workers')
    axes[0].set_title(f'Screen: matched {len(screen_manifest["groups"]["uniform"])} ordinary reviews')
    for row in range(len(workers)):
        for col in range(len(sizes)):
            if np.isfinite(matrix[row, col]):
                axes[0].text(col, row, f'{matrix[row,col]:.2f}', ha='center', va='center',
                             color='white' if matrix[row,col] > np.nanmedian(matrix) else '#16212a')
    fig.colorbar(image, ax=axes[0], label='Reviews/s', shrink=.75)
    ranking = sorted(validation, key=lambda n: validation[n]['groups']['uniform']['reviews_per_second'])
    rates = [validation[n]['groups']['uniform']['reviews_per_second'] for n in ranking]
    low = [min(validation[n]['groups']['uniform']['pass_rates']) for n in ranking]
    high = [max(validation[n]['groups']['uniform']['pass_rates']) for n in ranking]
    axes[1].barh(ranking, rates, color=['#9aabb7' if n == '1x8' else '#e0a04a' if n == '2x8' else '#3976a8' for n in ranking])
    axes[1].errorbar(rates, range(len(ranking)), xerr=np.array([np.array(rates)-low, np.array(high)-rates]),
                     fmt='none', ecolor='#16212a', capsize=5)
    for index, rate in enumerate(rates):axes[1].text(rate+.25, index, f'{rate:.2f}', va='center')
    axes[1].set_xlim(0, max(high)*1.17);axes[1].set_xlabel('Reviews/s; whiskers show min/max repeated passes')
    axes[1].set_title('Held-out ordinary sample; workers × batch size')
    fig.suptitle('Shared-weight segmentation worker/batch search\nUntraced measurements; long and retry diagnostics timed separately', fontsize=12)
    fig.savefig(args.output/'comparison.png', dpi=160);fig.savefig(args.output/'comparison.svg');plt.close(fig)
    content = ['<!doctype html><meta charset="utf-8"><title>Worker and batch search</title>',
               '<style>body{font:16px system-ui;max-width:1250px;margin:32px auto;padding:0 16px;background:#f5f7f9;color:#172331}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{text-align:left;padding:9px;border-bottom:1px solid #bec8d2}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:16px;max-height:420px;overflow:auto}details{margin:12px 0}a{color:#245c86}</style>',
               '<h1>Worker and batch search</h1><p>Frozen source membership across configurations. One shared evaluated model; private worker states. Screening chooses candidates; a disjoint held-out panel checks transfer. No production attempts or selections are written.</p>',
               '<img src="comparison.svg" alt="Worker/batch screening matrix and held-out timing ranges">']
    catalogue = None;normalized = None
    if args.catalogue:
        directories = [args.catalogue, *args.catalogue_extra]
        catalogue = merge_summaries([json.loads((directory/'summary.json').read_text()) for directory in directories])
        for directory in directories:
            m=json.loads((directory/'manifest.json').read_text())
            if m['status'] != 'complete':raise ValueError('Finish catalogue confirmation first')
            if m['panel_sha256'] != file_sha(args.catalogue_panel) or m['modes'][0] != '2x8':
                raise ValueError('Catalogue confirmation must use the same panel and 2x8 control')
        normalized = control_normalized([json.loads((directory/'manifest.json').read_text()) for directory in directories])
        panel = json.loads(args.catalogue_panel.read_text())
        ranked = sorted(catalogue, key=lambda n: normalized[n]['speedup_over_2x8'])
        rates = [normalized[n]['speedup_over_2x8'] for n in ranked]
        low = [min(normalized[n]['pass_ratios']) for n in ranked]
        high = [max(normalized[n]['pass_ratios']) for n in ranked]
        fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
        ax.barh(ranked, rates, color=['#e0a04a' if n == '2x8' else '#3976a8' for n in ranked])
        ax.errorbar(rates, range(len(ranked)), xerr=np.array([np.array(rates)-low, np.array(high)-rates]), fmt='none', ecolor='#172331', capsize=5)
        for index, value in enumerate(rates):ax.text(max(value,high[index])+.012, index, f'{value:.3f}×', va='center')
        ax.set_xlim(0, max(high)*1.17);ax.set_xlabel('Speedup versus same-pass 2×8 control; observed min/max ratios')
        ax.set_title(f'Catalogue-wide confirmation: workers × batch size\n{len(panel["cases"])} uniformly sampled primary reviews, including {panel["prior_segmentation_outcomes"].get("pending",0)} pending sources')
        fig.savefig(args.output/'catalogue.png', dpi=160);fig.savefig(args.output/'catalogue.svg');plt.close(fig)
        content.append('<h2>Catalogue-wide confirmation</h2><p>The sample spans '+str(panel['primary_population'])+' primary reviews, with '+str(panel['prior_segmentation_outcomes'].get('pending',0))+' previously pending sources. It has no membership overlap with the screening/held-out panels. Repeated controls are combined by total reviews/elapsed seconds; not every configuration has the same number of passes.</p><img src="catalogue.svg" alt="Catalogue-wide finalist timing ranges">')
        content.append('<table><tr><th>Workers × batch</th><th>Reviews/s</th><th>Same-pass control speedup</th><th>Repeated passes</th><th>Peak MLX GiB</th><th>Decisions equal to 2×8</th><th>Unresolved executions</th></tr>')
        for mode in reversed(ranked):
            v=catalogue[mode]['groups']['uniform']
            content.append(f'<tr><td>{mode}</td><td>{v["reviews_per_second"]:.3f}</td><td>{normalized[mode]["speedup_over_2x8"]:.4f}×</td><td>{len(v["pass_rates"])}</td><td>{v["peak_active_mlx_bytes"]/2**30:.2f}</td><td>{v["same_final_decisions"]}/{v["reviews"]}</td><td>{v["unresolved"]}/{v["reviews"]}</td></tr>')
        content.append('</table>')
        content.append('<p>Normalized speedup is the geometric mean of each candidate rate divided by the 2×8 control from the same stage and repeat. It reduces session-wide timing drift; it does not eliminate within-pass drift or source-sampling variation.</p>')
        best=max(v['speedup_over_2x8'] for v in normalized.values())
        near=[n for n,v in normalized.items() if v['speedup_over_2x8'] >= .99*best]
        recommended=min(near,key=lambda n:(catalogue[n]['workers'],catalogue[n]['groups']['uniform']['peak_active_mlx_bytes']))
        content.insert(4,f'<p><strong>Recommendation: {catalogue[recommended]["workers"]} workers, batch size {catalogue[recommended]["batch_size"]} per worker.</strong> Choose the fewest workers within 1% of the fastest same-pass-control-normalized result. This is the best practical setting within the configurations tested.</p>')
    content += [
               '<h2>Held-out validation</h2><table><tr><th>Workers × batch</th><th>Ordinary reviews/s</th><th>Long/s</th><th>Retry/s</th><th>Peak active MLX GiB</th><th>Ordinary decisions equal to control</th><th>Self-repeat differences</th></tr>']
    for mode in reversed(ranking):
        v = validation[mode];g = v['groups'];u = g['uniform']
        content.append(f'<tr><td>{html.escape(mode)}</td><td>{u["reviews_per_second"]:.3f}</td>'+
                       ''.join(f'<td>{g[n]["reviews_per_second"]:.3f}</td>' if n in g else '<td>—</td>' for n in ['long', 'retry'])+
                       f'<td>{max(x["peak_active_mlx_bytes"] for x in g.values())/2**30:.2f}</td>'+
                       f'<td>{u["same_final_decisions"]}/{u["reviews"]}</td><td>{sum(x["self_differences"] for x in g.values())}</td></tr>')
    content.append('</table><p>Rates combine repeats by total reviews/elapsed seconds. Timing ranges are observed min/max, not confidence intervals. Agreement is with the first listed validation control; it is not a human quality score. Static whole-batch sharding can leave uneven tails. Peak MLX allocation is distinct from total system memory.</p>')
    content.append('<h2>Screening grid</h2><table><tr><th>Workers</th>'+''.join(f'<th>Batch {b}</th>' for b in sizes)+'</tr>')
    for row, count in enumerate(workers):
        content.append(f'<tr><td>{count}</td>'+''.join(f'<td>{value:.3f}</td>' if np.isfinite(value) else '<td>—</td>' for value in matrix[row])+'</tr>')
    content.append('</table>')
    content.append('<h2>Execution and work counts</h2><table><tr><th>Mode</th><th>Ordinary model calls</th><th>Generated tokens</th><th>Unresolved review executions</th><th>Post-teardown MLX GiB</th></tr>')
    for mode in reversed(ranking):
        v=validation[mode];u=v['groups']['uniform']
        content.append(f'<tr><td>{mode}</td><td>{u["model_jobs"]}</td><td>{u["generated_tokens"]}</td><td>{u["unresolved"]}</td><td>'+', '.join(f'{n/2**30:.5f}' for n in v['after_worker_cleanup_bytes'])+'</td></tr>')
    content.append('</table>')
    evidence = {}
    for mode in validation:
        for group in manifest['groups']:
            result = json.loads((args.validation/f'{mode}-1-{group}.json').read_text())
            for row in result['rows']:
                evidence.setdefault(row['id'], {'source': sources[row['id']], 'variants': {}})['variants'][mode] = row['decision']
    control = manifest['modes'][0]
    differences = [v for v in evidence.values() if any(d['offsets'] != v['variants'][control]['offsets'] for d in v['variants'].values())]
    save(args.output/'boundary-differences.json', differences)
    content.append('<h2>Completed-panel source evidence</h2><p>Changed final partitions from the completed-review validation panel, available for inspection without annotation forms. Worker count at a fixed batch width may preserve outputs; changing batch width can change near-tied token decisions. Catalogue-wide differences are also retained in <a href="catalogue-boundary-differences.json">a separate source-evidence JSON</a> after the audit.</p>')
    for value in differences:
        source = value['source'];text = source['text']
        content.append(f'<details><summary>{html.escape(source["id"])} · '+html.escape(', '.join(source['groups']))+'</summary>')
        for mode, decision in value['variants'].items():
            bounds = [0, *decision['offsets'], len(text)]
            sections = '\n\n[SECTION]\n\n'.join(text[a:b] for a, b in zip(bounds, bounds[1:]))
            content.append(f'<details><summary>{mode}: {len(bounds)-1} sections, {html.escape(decision["selected_condition"])}</summary><pre>{html.escape(sections)}</pre></details>')
        content.append('</details>')
    content.append('<p><a href="../throughput-worker-grid-v1/manifest.json">Screening manifest</a> · <a href="../throughput-worker-grid-validation-v1/manifest.json">Validation manifest</a></p>')
    (args.output/'index.html').write_text('\n'.join(content))
    save(args.output/'summary.json', {'screen': screen, 'validation': validation, 'catalogue': catalogue, 'control_normalized': normalized})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screen', type=Path, required=True);p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--panel', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    p.add_argument('--catalogue', type=Path);p.add_argument('--catalogue-panel', type=Path)
    p.add_argument('--catalogue-extra', type=Path, action='append', default=[])
    a=p.parse_args()
    if bool(a.catalogue) != bool(a.catalogue_panel) or a.catalogue_extra and not a.catalogue:
        p.error('Use --catalogue with --catalogue-panel; extras require both')
    render(a)
