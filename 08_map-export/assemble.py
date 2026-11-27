#!/usr/bin/env python3
"""Build a static Plotly site from saved coordinate bundles; no DB or UMAP."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parent / 'lib'), str(Path(__file__).resolve().parents[1])]
from assemble_map import main

if __name__ == '__main__':
    main()
