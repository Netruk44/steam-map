#!/usr/bin/env python3
"""Reviewable relocation manifest. Applying it is separate from DB migration."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
STAGES={
 '03_review-inputs': 'review_inputs preflight quarantine activate_inputs approve_compression input_quality compression_inputs compression_rule token_density_inputs token_density_rule quality_audit quality_report compression_audit compression_report audit_context_risks'.split(),
 '04_review-segmentation':'segment resolve apply_overrides inference fast_inference batch_inference worker_segmentation'.split(),
 '05_review-paging':'pack packing_workers prune_vectors'.split(),
 '06_embeddingdataset':'embed page_embedding embedding_process'.split(),
 '07_review-aggregation':'pool neighbors'.split(),
 '08_map-export':'export_map map_projection'.split(),
}
ARCHIVES={
 '01a_gametags':'02_gametags',
 '02_embeddingdataset':'experiments/2026/embedding-controls',
 '03_hnsw-index':'legacy/search/hnsw-index',
 '04_querydataset':'legacy/search/querydataset',
 '05_review-aggregation':'experiments/2026/review-clustering',
 '06_review-segmentation':'experiments/2026/segmentation-models',
 '07_review-paging':'experiments/2026/ordered-review-paging',
 '08_length-correction':'experiments/2026/length-correction',
 '09_throughput-benchmark':'experiments/2026/throughput-benchmark',
 '10_flask-embedding-api':'legacy/search/flask-api',
 '11_react-interface':'legacy/search/react-interface',
}
MAP_KEEP={'index.html','index.css','index.js','modules','icons','README.md','.gitignore','data','data.tar.zstd'}
BUILDERS={'make_filter_indexes.py','make_data_dir.py','make_shared_json.py','compress_data_dir.sh'}


def destination(relative):
    p=Path(relative);parts=p.parts;root=parts[0]
    if root=='01a_gametags':
        if len(parts)>1 and parts[1].startswith('.venv'):return str(Path('experiments/2026/metadata-fetching').joinpath(*parts[1:]))
        if p.name=='requirements.txt':return '02_gametags/requirements.in'
        if p.name=='run.py':return '02_gametags/lib/fetch_tags.py'
        if p.name=='sqlite_helpers.py':return '02_gametags/lib/sqlite_helpers.py'
        if p.name=='get_product_info-response.py':return '02_gametags/resources/response-example.py'
    if root=='06_review-segmentation' and len(parts)>3 and parts[1:3]==('checkpoints','llm') and parts[3] in ['Qwen3.6-35B-A3B-4bit','Qwen3.8-27B-4bit']:
        return str(Path('04_review-segmentation/.model-cache/llm').joinpath(*parts[3:]))
    if root=='13_review-pipeline':
        if len(parts)==2 and p.suffix=='.py':
            stem=p.stem
            if stem in ['common','text_sanitization']:return 'shared/pipeline/'+p.name
            if stem=='status':return 'tools/pipeline/'+p.name
            if stem in ['snapshot','sync','source_sync','fork_dataset']:return 'tools/legacy_catalogue/'+p.name
            for stage,modules in STAGES.items():
                if stem in modules:return stage+'/lib/'+p.name
            return 'experiments/2026/pipeline-performance/lib/'+p.name
        if parts[1] in ['config','vendor']:return str(Path('shared/resources/pipeline-v1').joinpath(*parts[1:]))
        if parts[1]=='tests':return str(Path('tests/pipeline').joinpath(*parts[2:]))
        if parts[1]=='outputs':
            name=parts[2]
            study='pipeline-performance'
            if name.startswith('map-performance'):study='map-performance'
            elif name.startswith(('satisfactory','stanley','suspicious')):study='map-diagnostics'
            elif name.startswith(('input-quality','unicode','production-input','compression','approved','token-density')):study='input-quality'
            elif name.startswith(('available-data','catalogue-refresh','incremental-real','smoke-real')):study='pipeline-incremental'
            return str(Path('experiments/2026')/study/'outputs'/Path(*parts[2:]))
        if p.name=='README.md':return 'docs/2026/cleanup/legacy-catalogue-commands.md'
        return 'experiments/2026/pipeline-performance/'+str(Path(*parts[1:]))
    if root=='12_plotly-map':
        if parts[1] in BUILDERS:return '08_map-export/lib/'+parts[1]
        if parts[1]=='tests' and p.name=='test_filter_indexes.py':return '08_map-export/tests/'+p.name
        if parts[1]=='tests' and p.suffix=='.mjs':return str(p)
        if parts[1] in MAP_KEEP:return str(p)
        return str(Path('experiments/2026/bounded-map-comparison').joinpath(*parts[1:]))
    if p.suffix=='.ipynb' and root in ['01_gamedataset','03_hnsw-index','04_querydataset']:
        return str(Path('experiments/2025/notebooks')/root/p.name)
    if root in ARCHIVES:return str(Path(ARCHIVES[root]).joinpath(*parts[1:]))
    if str(p) in ['merge_db.py','merge_db_tables.sh','extract_table.py']:return 'tools/'+p.name
    return str(p)


def manifest():
    tracked=subprocess.run(['git','ls-files','-z'],cwd=ROOT,check=True,capture_output=True).stdout.decode().split('\0')
    return [{'old':name,'new':destination(name),'deferred':name.startswith('01_gamedataset/')} for name in sorted(filter(None,tracked)) if destination(name)!=name]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'docs/2026/cleanup/move-manifest.json')
    args=p.parse_args();rows=manifest()
    destinations=[r['new'] for r in rows]
    if len(destinations)!=len(set(destinations)):raise ValueError('Relocation contains duplicate destinations')
    args.output.write_text(json.dumps(rows,indent=2)+'\n');print(args.output,len(rows),'tracked paths')


if __name__=='__main__':main()
