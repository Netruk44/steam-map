#!/usr/bin/env python3
"""Fetch Steam apps and reviews into an explicit database."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))
from fetch_games import main


if __name__ == '__main__':
    main()
