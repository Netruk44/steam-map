#!/usr/bin/env python3
"""Incrementally embed store descriptions in an explicit processing database."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.process_dataset import main

if __name__ == '__main__':
    main(['embed-store', *sys.argv[1:]])
