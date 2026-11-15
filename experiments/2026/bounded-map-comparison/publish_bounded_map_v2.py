#!/usr/bin/env python3
"""Publish the verified full-review results as a named v2, reusing frozen model artifacts."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

from prepare_bounded_map import ROOT, save, sha
from render_bounded_map import build


def publish(source, output):
    if output.exists(): raise ValueError('Use a new version directory')
    load=lambda p:json.loads(p.read_bytes())
    verification=load(source/'report/verification.json')
    if verification['status']!='verified' or verification['manifest_sha256']!=sha(source/'report/manifest.json'):
        raise ValueError('Source full-bank report is not verified')
    source_manifest=load(source/'report/manifest.json')
    for path,digest in source_manifest['inputs'].items():
        if sha(path)!=digest:raise ValueError('Source report input changed: '+path)
    for name,digest in source_manifest['files'].items():
        if sha(source/'report'/name)!=digest:raise ValueError('Source report file changed: '+name)
    if load(source/'plan.json')['reviews_per_game']!=0:raise ValueError('Expected all stored reviews')
    data=load(source/'analysis/metrics.json')
    if len(data['games'])!=63 or sum(r['reviews'] for r in data['review_coverage'])!=20500:
        raise ValueError('Unexpected frozen cohort; publish as a different experiment')
    if not (source/'analysis/relationship-evidence.json').exists():raise ValueError('Build the relationship evidence first')
    output.mkdir(parents=True)
    links={}
    for name in ['plan.json','cohort.json','panel.json','population.json','sampling-paths.json','token-preflight.json','generation.json','frozen-inputs','segmentation','embeddings']:
        (output/name).symlink_to(os.path.relpath(source/name,output),target_is_directory=(source/name).is_dir())
        links[name]=os.readlink(output/name)
    # Analysis/report copies are independently editable; large frozen generation artifacts stay shared.
    shutil.copytree(source/'analysis',output/'analysis')
    shutil.copytree(source/'maps',output/'maps')
    (output/'report').mkdir()
    for name in ['comparison.html','seed-gallery.png','evidence.html']:
        shutil.copy2(source/'report'/name,output/'report'/name)
    save(output/'publication.json',{
        'kind':'bounded_map_publication','version':2,'title':'Bounded map v2 · all stored reviews',
        'published_at_utc':datetime.now(timezone.utc).isoformat(),'source_base':str(source),
        'source_manifest_sha256':sha(source/'report/manifest.json'),
        'source_verification_sha256':sha(source/'report/verification.json'),
        'source_generation_sha256':sha(source/'generation.json'),
        'source_verification_file':str(source/'report/verification.json'),
        'games':63,'reviews':20500,'sections':sum(r['sections'] for r in data['review_coverage']),
        'projection_frames':len(data['frames']),'linked_frozen_artifacts':links,
        'copied_analysis':{p.name:sha(p) for p in (output/'analysis').iterdir() if p.is_file()},
        'copied_maps':{p.name:sha(p) for p in (output/'maps').iterdir() if p.is_file()},
        'implementation_sha256':sha(Path(__file__)),
        'scope':'Versioned publication of the completed full stored-review experiment, with new review evidence. No new generation, source selection, pooling or UMAP fits. Large frozen inputs, segmentation and embeddings use relative symlinks to the source run; keep that sibling directory. The local HTML report embeds its map data and Plotly runtime and opens offline.'})
    build(output)
    return output/'report/index.html'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(publish(a.source.resolve(),a.output.absolute()))
