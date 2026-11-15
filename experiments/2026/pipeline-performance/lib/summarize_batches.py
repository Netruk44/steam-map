#!/usr/bin/env python3
"""Summarize matched batch trials and representative boundary differences."""
import argparse
import html
import json
from pathlib import Path
from common import save
from benchmark_batches import compare


def summarize(directory,panel_path,control='cached'):
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Finish benchmark first')
    panel=json.loads(panel_path.read_text());sources={c['id']:c for c in panel['cases']}
    modes=list(dict.fromkeys(t['mode'] for t in manifest['trials']));summary={};evidence={}
    for mode in modes:
        trials=[t for t in manifest['trials'] if t['mode']==mode]
        groups={}
        for group in ['uniform','long','retry']:
            count=sum(t['groups'][group]['reviews'] for t in trials)
            seconds=sum(t['groups'][group]['seconds'] for t in trials)
            groups[group]={'reviews':count,'seconds':seconds,'reviews_per_second':count/seconds,
                'greedy_exact_reviews':sum(t['comparisons'][group]['greedy_exact_reviews'] for t in trials),
                'selected_decisions_exact_reviews':sum(t['comparisons'][group]['selected_decisions_exact_reviews'] for t in trials),
                'all_attempts_exact_reviews':sum(t['comparisons'][group]['all_attempts_exact_reviews'] for t in trials)}
            first=json.loads((directory/f'{mode}-1-{group}.json').read_text())['rows']
            groups[group]['repeat_differing_review_ids']=[]
            for trial in trials[1:]:
                other=json.loads((directory/f"{mode}-{trial['repeat']+1}-{group}.json").read_text())['rows']
                groups[group]['repeat_differing_review_ids']+= [r['id'] for r in compare(first,other)['differences']]
            flagged=sum(r['decision']['still_flagged'] for r in first)
            groups[group]['unresolved_reviews_first_pass']=flagged
            for row in first:
                if row['id'] not in evidence:evidence[row['id']]={'source':sources[row['id']],'variants':{}}
                evidence[row['id']]['variants'][mode]={'offsets':row['decision']['offsets'],'selected':row['decision']['selected_condition'],
                    'unresolved':row['decision']['still_flagged'],'greedy_offsets':row['attempts']['greedy']['offsets']}
        summary[mode]={'groups':groups,'active_mlx_bytes':[t['active_mlx_bytes'] for t in trials]}
    save(directory/'summary.json',summary)
    differences=[v for v in evidence.values() if any(r['offsets']!=v['variants'][control]['offsets'] for r in v['variants'].values())]
    save(directory/'boundary-differences.json',differences)
    counts={g:sum(g in c['groups'] for c in panel['cases']) for g in ['uniform','long','retry']}
    content=['<!doctype html><meta charset="utf-8"><title>Segmentation batch comparison</title>',
        '<style>body{font:16px system-ui;max-width:1200px;margin:36px auto;padding:0 16px;color:#16212a;background:#f4f6f8}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{text-align:left;padding:9px;border-bottom:1px solid #bdc6cf}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:16px;max-height:450px;overflow:auto}details{margin:12px 0}small{color:#52616e}</style>',
        f'<h1>Segmentation batch comparison</h1><p>Identical source membership across execution modes. Uniform sample: {counts["uniform"]} completed reviews; long diagnostics: {counts["long"]}; retry diagnostics: {counts["retry"]}. Rates combine matched repeats. Agreement control: {html.escape(control)}.</p>',
        '<table><tr><th>Execution</th><th>Uniform reviews/s</th><th>Long reviews/s</th><th>Retry reviews/s</th><th>Uniform selected decisions equal</th></tr>']
    for mode,value in summary.items():
        g=value['groups'];u=g['uniform']
        content.append(f'<tr><td>{html.escape(mode)}</td><td>{u["reviews_per_second"]:.2f}</td><td>{g["long"]["reviews_per_second"]:.2f}</td><td>{g["retry"]["reviews_per_second"]:.2f}</td><td>{u["selected_decisions_exact_reviews"]}/{u["reviews"]}</td></tr>')
    content.append('</table><h2>Source evidence</h2><p>Expandable source sections, with no annotation forms. Changed boundaries are execution differences; this report does not assume either partition is semantically better.</p>')
    for evidence in differences:
        source=evidence['source'];text=source['text']
        content.append(f'<details id="review-{html.escape(source["id"])}"><summary>{html.escape(source["id"])}</summary>')
        for mode,row in evidence['variants'].items():
            bounds=[0,*row['offsets'],len(text)]
            parts=[text[a:b] for a,b in zip(bounds,bounds[1:])]
            content.append(f'<details><summary>{html.escape(mode)}: {len(parts)} sections; {html.escape(row["selected"])}</summary><pre>'+html.escape('\n\n[SECTION]\n\n'.join(parts))+'</pre></details>')
        content.append('</details>')
    (directory/'index.html').write_text('\n'.join(content))
    print(json.dumps({mode:{g:round(v['reviews_per_second'],3) for g,v in info['groups'].items()} for mode,info in summary.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--control',default='cached')
    a=p.parse_args();summarize(a.benchmark,a.panel,a.control)
