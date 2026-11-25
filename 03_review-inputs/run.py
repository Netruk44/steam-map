#!/usr/bin/env python3
"""Prepare review inputs, optionally with diagnostic reports."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.process_dataset import main

if __name__=="__main__":
    main(['prepare-inputs',*sys.argv[1:]])
