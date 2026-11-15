#!/usr/bin/env python3
"""Optional 27B pass over unresolved/failed reviews; invalidate changed game pages."""
from segment import parser, run

if __name__ == '__main__':
    p = parser()
    p.description = __doc__
    a = p.parse_args()
    if a.relative_tolerance < 0 or a.absolute_tolerance < 0 or a.memory_gib <= 0:
        p.error('Tolerances must be nonnegative and memory limit positive')
    run(a, second_pass=True)
