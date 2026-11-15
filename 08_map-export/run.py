#!/usr/bin/env python3
"""export-map on an explicit processing DB."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.process_dataset import main

if __name__=="__main__":
    main(['export-map',*sys.argv[1:]])
