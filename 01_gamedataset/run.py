#!/usr/bin/env python3
"""Fetch Steam apps and reviews into an explicit source database."""
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parent
sys.path[:0] = [str(STAGE / 'lib'), str(STAGE.parent)]
from fetch_games import main


if __name__ == '__main__':
    main()
