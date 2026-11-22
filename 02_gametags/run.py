#!/usr/bin/env python3
"""Fetch Steam tags into an explicit archive or working dataset."""
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'02_gametags/lib'))
if __name__=='__main__':runpy.run_path(str(ROOT/'02_gametags/lib/fetch_tags.py'),run_name='__main__')
