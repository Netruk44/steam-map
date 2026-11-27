#!/usr/bin/env python3
"""Operate directly on one explicit DB; upstream refresh is a separate command."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import runpy
import sys

REPOSITORY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPOSITORY))
from shared.storage import database
from shared.storage.paths import validate_destination
from shared.storage.resources import register,capture_evidence
from shared.storage.runtime import bind
from shared.entrypoints import COMMANDS,script_for,bootstrap

SCRIPTS={name:entry[1] for name,entry in COMMANDS.items()}


def stage_help(command):
    """Expose private parser options with the public direct-file locator."""
    script=script_for(command);bootstrap(script)
    original=argparse.ArgumentParser.add_argument
    def add_argument(parser,*flags,**options):
        if '--db' in flags and command in ['segment','resolve']:return None
        if '--run' in flags:
            flags=tuple('--db' if flag=='--run' else flag for flag in flags)
            options['help']='Explicit processing DB file'
            original(parser,'--work-dir',type=Path,help='Optional regenerable work directory; never locates the DB')
        return original(parser,*flags,**options)
    old=sys.argv
    sys.argv=[old[0],'--help']
    argparse.ArgumentParser.add_argument=add_argument
    try:runpy.run_path(str(script),run_name='__main__')
    finally:argparse.ArgumentParser.add_argument=original;sys.argv=old


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SCRIPTS and any(flag in argv[1:] for flag in ['--help','-h']):
        stage_help(argv[0]);return
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('stage',choices=['init','refresh-source']+list(SCRIPTS))
    parser.add_argument('--db',type=Path,required=True,help='Explicit writable processing DB, never the upstream')
    parser.add_argument('--work-dir',type=Path)
    parser.add_argument('--source-db',type=Path,help='Read-only upstream; only valid for refresh-source')
    args,remaining=parser.parse_known_args(argv)
    path=validate_destination(args.db,upstream=args.source_db)
    if '--run' in remaining or any(x.startswith('--run=') for x in remaining):parser.error('Use --db for the processing file; --run is a legacy catalogue locator')
    if args.source_db and args.stage!='refresh-source':parser.error('--source-db is only valid for explicit refresh-source')
    if args.stage=='init':
        if remaining:parser.error('Unrecognized initialization arguments: '+' '.join(remaining))
        database.initialize(path);register(path)
        print(json.dumps({'db':str(path),'initialized':True,'source_registration':'pending; discovered on first processing command'}))
        return
    if args.stage=='refresh-source':
        if remaining:parser.error('Unrecognized refresh arguments: '+' '.join(remaining))
        from shared.storage.refresh import refresh
        from tools.refresh_progress import refresh_progress
        print(f'Opening source refresh for {path}…',file=sys.stderr,flush=True)
        print(json.dumps(refresh(path,args.source_db,progress=refresh_progress),indent=2));return
    with closing(database.connect(path,readonly=True)) as db:
        upstream=database.value(db,'upstream_source')
        migration=db.execute('SELECT value FROM rp_migration WHERE key="status"').fetchone()
        if migration and json.loads(migration[0])!='complete':
            parser.error('Catalogue migration is incomplete; resume/validate migration before processing')
    if args.work_dir:validate_destination(args.work_dir,upstream=upstream)
    for flag in ['--output','--deployment-bundle','--unresolved-jsonl','--quality-output']:
        for i,arg in enumerate(remaining):
            target=remaining[i+1] if arg==flag and i+1<len(remaining) else arg.split('=',1)[1] if arg.startswith(flag+'=') else None
            if target is not None:
                validate_destination(target,upstream=upstream)
                validate_destination(target,upstream=path)
    readonly=args.stage in ['status','neighbors']
    if not readonly:
        database.reconcile(path)
    with bind(path,args.work_dir,prepare=not readonly) as work:
        script=script_for(args.stage);bootstrap(script)
        if args.stage in ['segment','resolve'] and not any(x=='--checkpoint-dir' or x.startswith('--checkpoint-dir=') for x in remaining):
            model='27b' if args.stage=='resolve' else 'moe'
            record=json.loads((work/f'assets/config/{model}-checkpoint.json').read_text())
            cached=REPOSITORY/'04_review-segmentation/.model-cache/llm'/Path(record['directory']).name
            if cached.is_dir():remaining.extend(['--checkpoint-dir',str(cached)])
        if args.stage=='activate-density' and '--activate' not in remaining:remaining.append('--activate')
        old=sys.argv
        sys.argv=[str(script),'--run',str(work)]+remaining
        try:runpy.run_path(str(script),run_name='__main__')
        finally:
            sys.argv=old
            if not readonly:capture_evidence(path,work)


if __name__=='__main__':main()
