"""Locations and bootstrap for independent production commands."""
from pathlib import Path
import sys
from .storage.paths import REPOSITORY

COMMANDS={
 'prepare-inputs':('03_review-inputs','review_inputs.py'),
 'preflight':('03_review-inputs','preflight.py'),
 'quarantine':('03_review-inputs','quarantine.py'),
 'activate-inputs':('03_review-inputs','activate_inputs.py'),
 'approve-compression':('03_review-inputs','approve_compression.py'),
 'activate-density':('03_review-inputs','token_density_inputs.py'),
 'compression-audit':('03_review-inputs','compression_audit.py'),
 'audit-context':('03_review-inputs','audit_context_risks.py'),
 'segment':('04_review-segmentation','segment.py'),
 'resolve':('04_review-segmentation','resolve.py'),
 'apply-overrides':('04_review-segmentation','apply_overrides.py'),
 'pack':('05_review-paging','pack.py'),
 'prune-vectors':('05_review-paging','prune_vectors.py'),
 'embed':('06_embeddingdataset','embed.py'),
 'embed-store':('06_embeddingdataset','embed_store.py'),
 'pool':('07_review-aggregation','pool.py'),
 'neighbors':('07_review-aggregation','neighbors.py'),
 'export-map':('08_map-export','export_map.py'),
 'status':('tools/pipeline','status.py'),
}


def script_for(command):
    stage,name=COMMANDS[command]
    script=REPOSITORY/stage/name if stage.startswith('tools/') else REPOSITORY/stage/'lib'/name
    if not script.exists():raise FileNotFoundError('Missing production entry point: '+command)
    return script


def bootstrap(script):
    # Only the selected stage and shared contracts enter production sys.path.
    # Research and legacy helpers are added explicitly by their own test/replay
    # tools, never as a fallback for ordinary stage commands.
    for path in [REPOSITORY,REPOSITORY/'shared/pipeline',Path(script).parent]:
        if str(path) not in sys.path:sys.path.insert(0,str(path))
