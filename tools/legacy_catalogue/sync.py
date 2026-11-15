#!/usr/bin/env python3
"""Refresh a working dataset from its growing source; retain compatible work."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shared.entrypoints import bootstrap
bootstrap(__file__)
import argparse
from pathlib import Path
from source_sync import synchronize

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--db', type=Path, help='Source file or directory containing source.db; defaults to the last source')
    a = p.parse_args()
    synchronize(a.db, a.run)
