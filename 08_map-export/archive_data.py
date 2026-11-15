#!/usr/bin/env python3
"""Atomically archive an explicitly selected static data directory with zstd."""
import argparse
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.paths import validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();data=a.data_dir.resolve(strict=True)
    output=validate_destination(a.output,upstream=data)
    if data in output.parents:raise ValueError('Archive must be outside its input directory')
    temporary=validate_destination(output.with_name(output.name+'.tmp'))
    if not data.is_dir() or not output.parent.is_dir():raise ValueError('Existing data/output directories required')
    try:
        subprocess.run(['tar','--zstd','-cf',str(temporary),'-C',str(data.parent),data.name],check=True)
        temporary.replace(output)
    finally:temporary.unlink(missing_ok=True)
    print(output)


if __name__=='__main__':main()
