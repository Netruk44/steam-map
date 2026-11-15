"""Resumable catalogue migration. Never reads the catalogue's upstream path."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from .database import initialize,connect,value,put,TABLES
from .paths import connect_readonly,validate_destination,same_file
from .resources import register,capture_evidence
from .runtime import bind,stage_lock

ORDER=['games','reviews','input_policies','quarantine_batches','source_imports','attempts','segments','resolved',
       'review_history','review_input_checks','review_input_transforms','review_input_allow','review_compression_checks',
       'review_token_density_checks','review_quarantine','packed_games','pages','vectors','profiles','profile_inputs','meta']


def checksum(row):
    h=hashlib.sha256()
    for item in row:
        encoded=item if isinstance(item,bytes) else json.dumps(item,ensure_ascii=False,separators=(',',':')).encode()
        h.update(len(encoded).to_bytes(8,'big'));h.update(encoded)
    return h.hexdigest()


def file_checksum(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def ledger(db,key,default=None):
    row=db.execute('SELECT value FROM rp_migration WHERE key=?',(key,)).fetchone()
    return json.loads(row[0]) if row else default


def record(db,key,data):
    db.execute('INSERT OR REPLACE INTO rp_migration VALUES(?,?)',(key,json.dumps(data,ensure_ascii=False,sort_keys=True)))


def backup_catalogue(source,backup):
    source=validate_destination(source)
    backup=validate_destination(backup,upstream=source)
    if backup.exists():raise ValueError('Backup destination already exists; never overwrite a recovery baseline')
    temporary=validate_destination(backup.with_name(backup.name+'.partial'),upstream=source)
    if temporary.exists():temporary.unlink()
    with closing(connect_readonly(source)) as src,closing(sqlite3.connect(temporary)) as out:
        src.backup(out,pages=8192,sleep=.05)
        # The backup may inherit WAL mode. Publish a closed, standalone recovery
        # file, including for SQLite builds that cannot create readonly sidecars.
        out.execute('PRAGMA journal_mode=DELETE')
        if out.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise ValueError('Backup integrity check failed')
    temporary.replace(backup)
    return backup


def migrate(catalogue,path,*,asset_directory=None,batch_size=1000,progress=None,stop_after_chunks=None):
    catalogue=validate_destination(catalogue)
    path=validate_destination(path,upstream=catalogue)
    if batch_size<1:raise ValueError('Migration batch size must be positive')
    initialize(path,for_migration=True)
    with closing(connect(path,readonly=True)) as check:
        if ledger(check,'status')=='complete':
            prior=ledger(check,'input')
            if prior['sha256']!=file_checksum(catalogue):raise ValueError('Completed migration input differs from the recorded snapshot')
            return validate(catalogue,path,progress=progress)
    assets=Path(asset_directory) if asset_directory else catalogue.parent/'assets'
    register(path,assets)
    chunks=0
    with bind(path,prepare=False,allow_incomplete=True),stage_lock('migration'),closing(connect_readonly(catalogue)) as source,closing(connect(path,adapt=False)) as db:
        source.execute('BEGIN')
        tables={r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {'games','reviews','meta','vectors'}<=tables:raise ValueError('Expected a legacy review catalogue, not a raw Steam DB')
        # The immutable backup path, schema and recorded snapshot bind resume.
        meta={r[0]:json.loads(r[1]) for r in source.execute('SELECT key,value FROM meta')}
        fingerprint={'path':str(catalogue),'bytes':catalogue.stat().st_size,'sha256':file_checksum(catalogue),'schema':[tuple(r) for r in source.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name")],
            'snapshot':meta.get('snapshot'),'source_revision':meta.get('source_revision')}
        fingerprint=json.loads(json.dumps(fingerprint))
        prior=ledger(db,'input')
        if prior is not None and {k:v for k,v in prior.items() if k!='path'}!={k:v for k,v in fingerprint.items() if k!='path'}:
            raise ValueError('Migration input differs from the recorded baseline')
        if prior is None:record(db,'input',fingerprint)
        record(db,'status','running');db.commit()
        tag_cache={r['name']:r['tagid'] for r in db.execute('SELECT tagid,name FROM tags WHERE tagid<0')}
        for table in ORDER:
            if table not in tables:continue
            state=ledger(db,'table:'+table,{'rows':0,'cursor':None,'complete':False})
            if state['complete']:continue
            info=source.execute('PRAGMA table_info('+table+')').fetchall()
            names=[r['name'] for r in info]
            ddl=source.execute('SELECT sql FROM sqlite_master WHERE name=?',(table,)).fetchone()[0]
            without='WITHOUT ROWID' in ddl.upper()
            keys=[r['name'] for r in sorted(info,key=lambda r:r['pk']) if r['pk']] if without else ['rowid']
            selected=','.join(names) if without else 'rowid AS _migration_rowid,'+','.join(names)
            while True:
                where='';params=[]
                if state['cursor'] is not None:
                    where=' WHERE ('+','.join(keys)+')>('+','.join('?' for _ in keys)+')'
                    params=list(state['cursor'])
                rows=source.execute('SELECT '+selected+' FROM '+table+where+' ORDER BY '+','.join(keys)+' LIMIT ?',(*params,batch_size)).fetchall()
                if not rows:
                    state['complete']=True;record(db,'table:'+table,state);db.commit();break
                chunk_hash=hashlib.sha256()
                try:
                    db.execute('BEGIN IMMEDIATE')
                    for row in rows:
                        data={n:row[n] for n in names}
                        chunk_hash.update(checksum(list(data.values())).encode())
                        if table=='games':
                            app=data['appid'];details=json.loads(data['details'])
                            db.execute('INSERT INTO gamelist(appid,name) VALUES(?,?)',(app,data['label']))
                            db.execute('INSERT INTO appdetails(appid,datajson,type,content_descriptors) VALUES(?,?,?,?)',
                                (app,data['details'],details.get('type'),json.dumps(details.get('content_descriptors'))))
                            db.execute('INSERT INTO appdetails_reviewsummary(appid,total_reviews,review_score,review_score_desc) VALUES(?,?,?,?)',
                                (app,data['total_reviews'],data['review_score'],details.get('_review_description','unknown')))
                            for tag in details.get('_tags',[]):
                                if tag not in tag_cache:
                                    tag_cache[tag]=-(len(tag_cache)+1)
                                    db.execute('INSERT INTO tags(tagid,name) VALUES(?,?)',(tag_cache[tag],tag))
                                db.execute('INSERT OR IGNORE INTO app_tags VALUES(?,?)',(app,tag_cache[tag]))
                        elif table=='reviews':
                            if hashlib.sha256(data['text'].encode()).hexdigest()!=data['sha']:raise ValueError('Source review checksum mismatch: '+data['id'])
                            if data['id']!=f'{data["appid"]}-{data["recommendationid"]}':raise ValueError('Unexpected source case identity: '+data['id'])
                            db.execute('INSERT INTO appreviews(recommendationid,appid,review) VALUES(?,?,?)',(data['recommendationid'],data['appid'],data['text']))
                            db.execute('INSERT INTO rp_review_keys(id,appid,recommendationid,sha,source_import) VALUES(?,?,?,?,?)',
                                (data['id'],data['appid'],data['recommendationid'],data['sha'],data.get('source_import')))
                            db.execute('INSERT INTO rp_review_versions VALUES(?,?,?)',(data['id'],data['sha'],data['text']))
                            db.execute('DELETE FROM rp_dirty_reviews WHERE appid=? AND recommendationid=?',(data['appid'],data['recommendationid']))
                        else:
                            if table in ['vectors','profiles']:
                                if hashlib.sha256(data['vector']).hexdigest()!=data['sha']:raise ValueError('Vector checksum mismatch in '+table)
                                if len(data['vector'])!=4*data['dimension']:raise ValueError('Vector dimension mismatch')
                            action='INSERT OR REPLACE' if table=='meta' else 'INSERT'
                            db.execute(action+' INTO rp_'+table+'('+','.join(names)+') VALUES('+','.join('?' for _ in names)+')',tuple(data.values()))
                    state={'rows':state['rows']+len(rows),'cursor':[rows[-1][k if without else '_migration_rowid'] for k in keys],'complete':False}
                    record(db,'table:'+table,state)
                    record(db,'chunk:'+table+':'+str(state['rows']),{'rows':len(rows),'sha256':chunk_hash.hexdigest()})
                    db.commit()
                except BaseException:db.rollback();raise
                chunks+=1
                if progress:progress(table,state)
                if stop_after_chunks is not None and chunks>=stop_after_chunks:raise InterruptedError('Injected migration interruption')
        put(db,'legacy_catalogue_path',str(assets.parent.resolve()))
        put(db,'upstream_source',meta.get('latest_source_path') or meta.get('snapshot',{}).get('source_path'))
        put(db,'source_registration_complete',True)
        put(db,'raw_source_completeness',{'reviews':'Exact catalogue text/IDs; original full review response JSON not retained',
            'appdetails':'Imported catalogue details; _tags use synthetic negative IDs until upstream refresh'})
        db.commit()
        record(db,'status','data-copied');db.commit()
    capture_evidence(path,assets.parent)
    report=validate(catalogue,path,progress=progress)
    with closing(connect(path)) as db:record(db,'status','complete');record(db,'validation',report);db.commit()
    return report


def validate(catalogue,path,*,progress=None):
    report={'catalogue':str(catalogue),'db':str(path),'tables':{},'vectors_verified_during_copy':True,
            'full_destination_vector_checksums':True,'full_record_parity':True}
    with closing(connect_readonly(catalogue)) as src,closing(connect(path,readonly=True)) as dst:
        source_tables={r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ORDER:
            if table not in source_tables:continue
            expected=src.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
            actual=dst.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
            if table=='meta':
                # New storage/lineage keys are additive; every old value must
                # still survive, including all semantic recipe and policy pins.
                for key,data in src.execute('SELECT key,value FROM meta'):
                    if value(dst,key)!=json.loads(data):raise ValueError('Metadata mismatch: '+key)
                actual=expected
            if expected!=actual:raise ValueError('Migration row-count mismatch: '+table)
            report['tables'][table]={'source_rows':expected,'destination_rows':actual}
            if table not in ['games','meta']:
                info=src.execute('PRAGMA table_info('+table+')').fetchall()
                fields=[r['name'] for r in info]
                keys=[r['name'] for r in sorted(info,key=lambda r:r['pk']) if r['pk']]
                columns=','.join(fields);order=','.join(keys)
                left=src.execute('SELECT '+columns+' FROM '+table+' ORDER BY '+order)
                right=dst.execute('SELECT '+columns+' FROM '+table+' ORDER BY '+order)
                checked=0
                while True:
                    a=left.fetchmany(1000);b=right.fetchmany(1000)
                    if [tuple(r) for r in a]!=[tuple(r) for r in b]:raise ValueError('Exact record parity failed: '+table)
                    if not a:break
                    if table in ['vectors','profiles']:
                        for row in b:
                            if hashlib.sha256(row['vector']).hexdigest()!=row['sha']:raise ValueError('Destination vector checksum failed')
                    checked+=len(a)
                    if progress:progress('verify '+table,{'rows':checked})
            elif table=='games':
                # The raw adapter recreates metadata enrichment; compare its
                # semantics rather than JSON object-key/whitespace formatting.
                left=src.execute('SELECT * FROM games ORDER BY appid')
                right=dst.execute('SELECT * FROM games ORDER BY appid')
                for a,b in zip(left,right):
                    if tuple(a)[:4]!=tuple(b)[:4] or json.loads(a['details'])!=json.loads(b['details']):
                        raise ValueError('Game metadata parity failed: '+str(a['appid']))
        if dst.execute('PRAGMA foreign_key_check').fetchone():raise ValueError('Destination foreign-key check failed')
    report['status']='complete'
    return report
