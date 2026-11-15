"""An explicit per-invocation DB binding; work directories never locate data."""
from contextlib import closing,contextmanager
import contextvars
import fcntl
import json
from pathlib import Path

from .database import connect,value
from .paths import validate_destination

ACTIVE=contextvars.ContextVar('direct_processing_database',default=None)


@contextmanager
def bind(path,work=None,*,prepare=True,allow_incomplete=False):
    path=Path(path).resolve()
    with closing(connect(path,readonly=True)) as db:
        identity=db.execute('SELECT identity FROM rp_dataset').fetchone()[0]
        upstream=value(db,'upstream_source')
        migration=db.execute('SELECT value FROM rp_migration WHERE key="status"').fetchone()
        if migration and json.loads(migration[0])!='complete' and not allow_incomplete:
            raise ValueError('Catalogue migration is incomplete; resume and validate it before processing or refresh')
    validate_destination(path,upstream=upstream)
    work=validate_destination(work or path.parent/('.'+path.name+'.work'),upstream=upstream)
    if work==path or path in work.parents:raise ValueError('Work directory must differ from the DB')
    if prepare:
        from .resources import materialize
        marker=validate_destination(work/'.processing-work.json',upstream=upstream)
        owner={'dataset_identity':identity}
        if work.exists():
            if marker.exists():
                if json.loads(marker.read_text())!=owner:raise ValueError('Work directory belongs to another dataset')
            elif any(work.iterdir()):
                raise ValueError('Use an empty work directory or this dataset\'s existing work cache')
        work.mkdir(parents=True,exist_ok=True)
        temporary=validate_destination(marker.with_suffix('.json.tmp'),upstream=upstream)
        temporary.write_text(json.dumps(owner)+'\n');temporary.replace(marker)
        materialize(path,work)
    token=ACTIVE.set({'db':path,'work':work,'identity':identity,'upstream':upstream})
    try:yield work
    finally:ACTIVE.reset(token)


@contextmanager
def stage_lock(phase):
    active=ACTIVE.get()
    path=validate_destination(active['db'],upstream=active['upstream'])
    stat=path.stat()
    # File identity, rather than work-dir or filename, coordinates aliases.
    # The single host's temp root keeps hard-link aliases in sync as well.
    import tempfile
    directory=Path(tempfile.gettempdir())/'steam-review-pipeline-locks'
    directory.mkdir(mode=0o700,exist_ok=True)
    lockpath=directory/f'{stat.st_dev}-{stat.st_ino}-{phase or "dataset"}.lock'
    with lockpath.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another '+str(phase)+' invocation is already running') from None
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
