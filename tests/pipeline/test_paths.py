"""Explicit cross-stage and historical paths for regression tests only."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
for directory in [ROOT, ROOT/'shared/pipeline', ROOT/'shared/resources/pipeline-v1/vendor',
    ROOT/'tools/legacy_catalogue', ROOT/'experiments/2026/pipeline-performance/lib',
    *[ROOT/stage/'lib' for stage in ['03_review-inputs','04_review-segmentation','05_review-paging','06_embeddingdataset','07_review-aggregation','08_map-export']]]:
    sys.path.insert(0,str(directory))
