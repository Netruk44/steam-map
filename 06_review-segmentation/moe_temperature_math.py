"""Reference-independent retry triggers and selection of an observed partition."""
import hashlib
import statistics


def case_seed(seed, case_id):
    return int.from_bytes(hashlib.sha256(f'moe-temperature-v1:{seed}:{case_id}'.encode()).digest()[:4], 'big')


def trigger_reasons(text, offsets, candidate_count, lengths):
    """Runtime rule uses only source and its own output, never the 27B result."""
    reasons = []
    if not offsets and candidate_count >= 8 and len(text) >= 240:
        reasons.append('whole_with_many_candidates')
    if candidate_count >= 10 and len(offsets) / candidate_count >= .9:
        reasons.append('near_all_candidates')
    short = sum(n < 40 for n in lengths)
    if short >= 3 and short / len(lengths) >= .5:
        reasons.append('many_short_sections')
    return reasons


def distance(a, b):
    a, b = set(a), set(b)
    return 1 - len(a & b) / len(a | b) if a | b else 0.


def select_partition(partitions, method):
    """Return an input index; duplicate samples retain their voting weight."""
    if not partitions:
        raise ValueError('No successful partitions')
    for offsets in partitions:
        if offsets != sorted(set(offsets)) or any(type(n) is not int or n <= 0 for n in offsets):
            raise ValueError('Invalid source offsets')
    agreement = [sum(distance(row, other) for other in partitions) for row in partitions]
    if method == 'medoid':
        return min(range(len(partitions)), key=lambda i: (agreement[i], i))
    if method == 'median_count':
        median = statistics.median(len(row) for row in partitions)
        return min(range(len(partitions)), key=lambda i: (abs(len(partitions[i]) - median), agreement[i], i))
    if method == 'exact_majority':
        counts = [sum(row == other for other in partitions) for row in partitions]
        best = max(counts)
        return counts.index(best) if best >= 2 else 0
    raise ValueError('Unknown policy')
