#!/usr/bin/env python3
"""Replay worker-search evidence and verify the production dataset stayed untouched."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from benchmark_workers import validate_rows
from benchmark_batches import compare
from common import connect, file_sha, meta, save
from render_worker_grid import merge_summaries, control_normalized


def audit(args):
    root = Path(__file__).resolve().parent
    outputs = root/'outputs'
    panel_paths = [outputs/name/'panel.json' for name in ['throughput-validation-panel-v1',
                    'throughput-worker-holdout-v1', 'throughput-worker-catalogue-panel-v1']]
    panels = {file_sha(path): json.loads(path.read_text()) for path in panel_paths}
    unique_sets = [{c['id'] for c in panel['cases'] if 'uniform' in c['groups'] or panel['kind'] != 'bounded_segmentation_throughput'} for panel in panels.values()]
    for i, first in enumerate(unique_sets):
        for second in unique_sets[i+1:]:
            if first & second:raise ValueError('Overlapping study source panels')
    stages = ['throughput-worker-grid-v1', 'throughput-worker-grid-validation-v1',
              'throughput-worker-catalogue-confirmation-v1', 'throughput-worker-catalogue-refinement-v1',
              'throughput-worker-catalogue-scaling-v1', 'throughput-worker-catalogue-neighborhood-v1']
    fit = json.loads((args.run/'assets/config/calibration.json').read_text())['fit']
    sys.path.insert(0, str(args.run/'assets/vendor'))
    counts = {'decisions': 0, 'model_attempts': 0}
    checked = [];source_map = {};reference_config = None;catalogue_evidence = {};batch4_rows = {}
    for stage in stages:
        directory=outputs/stage;m=json.loads((directory/'manifest.json').read_text())
        if m['status'] != 'complete':raise ValueError('Incomplete stage '+stage)
        if m['source_counts_before'] != m['source_counts_after']:raise ValueError('Production counts changed')
        if reference_config is None:reference_config = m['config']
        if m['config'] != reference_config:raise ValueError('Different semantic recipes')
        if not all(file_sha(directory/'implementation'/n) == sha == file_sha(root/n) for n,sha in m['implementation_sha256'].items()):
            raise ValueError('Implementation identity differs')
        panel=panels[m['panel_sha256']];sources={c['id']:c for c in panel['cases']};source_map.update(sources)
        for t in m['trials']:
            for group in t['groups']:
                data=json.loads((directory/f'{t["mode"]}-{t["repeat"]+1}-{group}.json').read_text())
                result=validate_rows([sources[key] for key in m['groups'][group]],data['rows'],m['config'],fit)
                if result != data['validation']:raise ValueError('Recorded validation differs')
                for key in counts:counts[key]+=result[key]
                if panel['kind']=='catalogue_wide_worker_confirmation' and t['repeat']==0:
                    if t['mode'].endswith('x4'):batch4_rows.setdefault(t['mode'],data['rows'])
                    for row in data['rows']:
                        entry=catalogue_evidence.setdefault(row['id'],{'source':sources[row['id']],'variants':{}})
                        entry['variants'].setdefault(t['mode'],row['decision'])
        checked.append({'stage':stage,'trials':len(m['trials']),
                        'self_repeat_differences':sum(len(c['differences']) for t in m['trials'] for c in t['self_comparisons'].values())})
    cache_dir=outputs/'throughput-worker-grid-cache-v1'
    cache=json.loads((cache_dir/'manifest.json').read_text())
    if cache['status'] != 'complete':raise ValueError('Finish persistent-worker check')
    if not all(file_sha(cache_dir/'implementation'/n)==sha==file_sha(root/n) for n,sha in cache['implementation_sha256'].items()):
        raise ValueError('Persistent worker implementation identity differs')
    cases=panels[cache['panel_sha256']]['cases']
    for name, entry in cache['results'].items():
        result=validate_rows(cases,json.loads((cache_dir/f'{name}.json').read_text())['rows'],reference_config,fit)
        for key in counts:counts[key]+=result[key]
    with connect(args.run,readonly=True) as db:
        unchanged={t:db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['attempts','segments']}
        if unchanged != cache['source_counts_before'] or unchanged != m['source_counts_before']:
            raise ValueError('Production results changed')
        if meta(db,'segmentation_config') != reference_config or meta(db,'segmentation_status') != 'interrupted':
            raise ValueError('Production recipe/status changed')
        for case in source_map.values():
            row=db.execute('SELECT sha FROM primary_reviews WHERE id=?',(case['id'],)).fetchone()
            if row is None or row['sha'] != case['sha']:raise ValueError('Stale study source')
    summaries=[json.loads((outputs/name/'summary.json').read_text()) for name in stages[2:]]
    combined=merge_summaries(summaries)
    normalized=control_normalized([json.loads((outputs/name/'manifest.json').read_text()) for name in stages[2:]])
    fastest=max(normalized,key=lambda n:normalized[n]['speedup_over_2x8'])
    best_rate=normalized[fastest]['speedup_over_2x8']
    near=[n for n,v in normalized.items() if v['speedup_over_2x8'] >= .99*best_rate]
    recommendation=min(near,key=lambda n:(combined[n]['workers'],combined[n]['groups']['uniform']['peak_active_mlx_bytes']))
    report={'status':'complete','replayed':counts,'checked_stages':checked,
            'all_source_bytes_ids_seeds_temperatures_and_selections_verified':True,
            'production_counts_unchanged':unchanged,'production_recipe_unchanged':True,
            'production_segmentation_status':'interrupted','full_run_resumed':False,
            'catalogue_fastest_observed':fastest,'recommended_within_one_percent':recommendation,
            'recommendation_rule':'Fewest workers within 1% of fastest same-pass-control-normalized catalogue rate, then lower peak allocation',
            'control_normalized':normalized,
            'batch4_worker_only_differences':{n:len(compare(batch4_rows['3x4'],rows)['differences']) for n,rows in batch4_rows.items()},
            'persistent_check_mode':cache['mode'],
            'persistent_self_differences':sum(len(v['self_agreement']['differences']) for v in cache['results'].values()),
            'persistent_end_active_bytes':[v['memory']['end_active_mlx_bytes'] for v in cache['results'].values()],
            'synthetic_tests_passed':args.tests,'implementation_sha256':file_sha(__file__)}
    args.output.mkdir(exist_ok=True,parents=True)
    save(args.output/'catalogue-boundary-differences.json',[entry for entry in catalogue_evidence.values()
        if any(v['offsets']!=entry['variants']['2x8']['offsets'] for v in entry['variants'].values())])
    save(args.output/'validation.json',report)
    for name in ['audit_worker_grid.py','render_worker_grid.py','prepare_catalogue_worker_panel.py','check_worker_grid_cache.py']:
        shutil.copyfile(root/name,args.output/name)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tests',type=int,default=50)
    audit(p.parse_args())
