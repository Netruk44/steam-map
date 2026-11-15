#!/usr/bin/env python3
"""Create or incrementally refresh a working review dataset from a source DB."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shared.entrypoints import bootstrap
bootstrap(__file__)
import argparse
from pathlib import Path
from source_sync import synchronize as snapshot

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, required=True, help='Source file or directory containing source.db')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--appids', type=int, nargs='+')
    p.add_argument('--reviews-per-game', type=int, default=None,
                   help='Initial default 0=all; omitted on refresh preserves the original explicit scope')
    a = p.parse_args()
    if a.reviews_per_game is not None and a.reviews_per_game < 0:
        p.error('reviews-per-game must be nonnegative')
    snapshot(a.db, a.output, a.appids, a.reviews_per_game)
