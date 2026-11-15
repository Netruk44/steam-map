"""Portable configuration plus verified, versioned external code/tokenizers."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess

from .database import connect,put
from .paths import REPOSITORY,validate_destination


def sha(data):return hashlib.sha256(data).hexdigest()


def register(path, asset_directory=None):
    default=REPOSITORY/'shared/resources/pipeline-v1'
    asset_directory=Path(asset_directory) if asset_directory else default
    revision=subprocess.run(['git','rev-parse','HEAD'],cwd=REPOSITORY,check=True,capture_output=True,text=True).stdout.strip()
    with closing(connect(path)) as db:
        manifest={}
        for folder in ['config','vendor']:
            for source in sorted((asset_directory/folder).rglob('*')):
                if not source.is_file() or '__pycache__' in source.parts:continue
                name=source.relative_to(asset_directory).as_posix()
                data=source.read_bytes();checksum=sha(data)
                # Unique small configuration belongs in the DB. Model wrappers
                # and downloadable tokenizer payloads resolve from pinned code.
                content=data if folder=='config' and 'embedding-tokenizer/' not in name else None
                repository_path='13_review-pipeline/'+name
                if content is None:
                    # A working-tree move is not a published Git resource. Use
                    # a verified object path, retaining the old path until the
                    # relocation is committed and retrievable on another host.
                    found=False
                    for candidate in ['shared/resources/pipeline-v1/'+name,'13_review-pipeline/'+name]:
                        result=subprocess.run(['git','show',revision+':'+candidate],cwd=REPOSITORY,capture_output=True)
                        if result.returncode==0 and sha(result.stdout)==checksum:
                            repository_path=candidate;found=True;break
                    if not found:raise ValueError('Publish this exact external resource before migration: '+name)
                origin=json.dumps({'commit':revision,'repository_path':repository_path})
                prior=db.execute('SELECT sha FROM rp_resources WHERE name=?',(name,)).fetchone()
                if prior and prior[0]!=checksum:raise ValueError('Resource is already pinned: '+name)
                db.execute('INSERT OR IGNORE INTO rp_resources VALUES(?,?,?,?)',(name,checksum,content,origin))
                manifest[name]=checksum
        put(db,'assets',manifest)
        db.commit()


def materialize(path, directory):
    directory=validate_destination(directory)
    with closing(connect(path,readonly=True)) as db:
        rows=db.execute('SELECT * FROM rp_resources ORDER BY name').fetchall()
    if not rows:raise ValueError('Dataset resources have not been initialized')
    for row in rows:
        target=validate_destination(directory/'assets'/row['name'])
        if directory not in target.parents:raise ValueError('Unsafe resource path')
        if target.exists() and sha(target.read_bytes())==row['sha']:continue
        data=row['content']
        if data is None:
            origin=json.loads(row['origin']);source=REPOSITORY/origin['repository_path']
            if source.exists() and sha(source.read_bytes())==row['sha']:
                data=source.read_bytes()
            else:
                result=subprocess.run(['git','show',origin['commit']+':'+origin['repository_path']],
                    cwd=REPOSITORY,capture_output=True,check=True)
                data=result.stdout
        if sha(data)!=row['sha']:raise ValueError('Resource checksum mismatch: '+row['name'])
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_suffix(target.suffix+'.tmp');temporary.write_bytes(data);temporary.replace(target)
    return directory


def capture_evidence(path, directory):
    directory=Path(directory)
    with closing(connect(path)) as db:
        for folder in ['quarantine','input-policy','compression-policy','token-density-policy']:
            for source in (directory/folder).rglob('*'):
                if not source.is_file():continue
                name=source.relative_to(directory).as_posix()
                if db.execute('SELECT 1 FROM rp_evidence WHERE name=?',(name,)).fetchone():continue
                data=source.read_bytes()
                db.execute('INSERT INTO rp_evidence VALUES(?,?,?)',(name,sha(data),data))
                db.commit()
