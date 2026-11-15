#!/usr/bin/env python3
"""Publish a consistent standalone processing DB copy for a serial handoff."""
import argparse
from contextlib import closing
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.database import connect
from shared.storage.migration import backup_catalogue
from shared.storage.paths import validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    validate_destination(a.db)
    target=validate_destination(a.output,upstream=a.db)
    with closing(connect(a.db,readonly=True)) as source:
        identity=source.execute('SELECT identity FROM rp_dataset').fetchone()[0]
    backup_catalogue(a.db,target)
    with closing(connect(target,readonly=True)) as copy:
        if copy.execute('SELECT identity FROM rp_dataset').fetchone()[0]!=identity:raise ValueError('Copied identity changed')
    print(target)


if __name__=='__main__':main()
