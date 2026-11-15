#!/usr/bin/env python3
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'08_map-export/lib'))
if __name__=='__main__':runpy.run_path(str(ROOT/'08_map-export/lib/make_filter_indexes.py'),run_name='__main__')
