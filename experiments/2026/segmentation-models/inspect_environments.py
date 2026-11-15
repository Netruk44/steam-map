#!/usr/bin/env python3
"""Record interpreter, package versions, and uv's dependency compatibility checks."""
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent


if __name__=='__main__':
    records={};environment={**os.environ,'UV_CACHE_DIR':str(ROOT/'.uv-cache')}
    script="""import sys,platform,json,importlib.metadata as m
versions={}
for name in ('torch','torchvision','transformers','numpy','allennlp','scipy'):
 try: versions[name]=m.version(name)
 except m.PackageNotFoundError: pass
print(json.dumps({'python':sys.version.split()[0],'architecture':platform.machine(),'versions':versions}))
"""
    for name in ('segbot','bert-edu','bart-edu','span-aste','span-aste-modern'):
        python=ROOT/f'.venv-{name}/bin/python'
        check=subprocess.run(['uv','pip','check','--python',str(python)],env=environment,capture_output=True,text=True)
        info=json.loads(subprocess.check_output([str(python),'-c',script],text=True))
        records[name]={**info,'venv':str(python.parent.parent.relative_to(ROOT)),
            'dependency_check_exit_code':check.returncode,'dependency_check':check.stdout+check.stderr}
    (ROOT/'environments.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records,indent=2))
