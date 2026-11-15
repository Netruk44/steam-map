#!/usr/bin/env python3
"""Back up an inactive catalogue, then migrate it into an explicit fresh DB."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.migration import backup_catalogue,migrate,validate
from shared.storage.paths import validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalogue',type=Path,required=True,help='Explicit catalogue pipeline.sqlite3, never its upstream')
    p.add_argument('--db',type=Path,required=True)
    p.add_argument('--backup',type=Path,help='Create this recovery snapshot if absent; resume from it if present')
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--batch-size',type=int,default=1000)
    args=p.parse_args()
    for path in [args.catalogue,args.db,args.report]+([args.backup] if args.backup else []):validate_destination(path)
    for source in [args.catalogue,args.db]+([args.backup] if args.backup else []):
        validate_destination(args.report,upstream=source)
    validate_destination(args.db,upstream=args.catalogue)
    if args.backup:validate_destination(args.db,upstream=args.backup)
    catalogue=args.catalogue.resolve()
    if args.backup:
        if not args.backup.exists():
            print('Creating consistent catalogue recovery snapshot',flush=True)
            backup_catalogue(catalogue,args.backup)
        catalogue=args.backup.resolve()
    last=[0.]
    def progress(table,state):
        if time.monotonic()-last[0]>=10:
            print(table,state['rows'],'rows committed',flush=True);last[0]=time.monotonic()
    if args.verify_only:result=validate(catalogue,args.db)
    else:
        result=migrate(catalogue,args.db,asset_directory=args.catalogue.parent/'assets',batch_size=args.batch_size,progress=progress)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(args.report)


if __name__=='__main__':main()
