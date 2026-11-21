"""Render refresh progress on stderr without requiring third-party packages."""
from contextlib import contextmanager
import sys
import time


@contextmanager
def refresh_progress(label, *, unit, total=None):
    print(f'{label}…', file=sys.stderr, flush=True)
    total = total() if total is not None else None
    if sys.stderr.isatty():
        try:
            from tqdm import tqdm
        except ImportError:
            pass
        else:
            with tqdm(desc=label, unit=unit, total=total, smoothing=0,
                      dynamic_ncols=True, file=sys.stderr) as bar:
                yield bar.update
            return

    count = 0
    start = last = time.monotonic()

    def report(now):
        scanned = f'{count:,}/{total:,}' if total is not None else f'{count:,}'
        elapsed = now - start
        rate = count / elapsed if elapsed else 0
        print(f'{label}: {scanned} {unit} ({rate:,.0f} {unit}/s)', file=sys.stderr, flush=True)

    def advance(amount):
        nonlocal count, last
        count += amount
        now = time.monotonic()
        if now - last >= 10:
            report(now)
            last = now

    try:
        yield advance
    finally:
        report(time.monotonic())
