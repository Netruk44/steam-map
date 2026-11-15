"""Exploratory over-split retry replay; separate from frozen inference logic."""
from moe_temperature_math import select_partition


def over_split_reasons(result, density=.9, absolute_sections=20):
    reasons = []
    if result['candidate_count'] >= 10 and len(result['offsets']) / result['candidate_count'] >= density:
        reasons.append('high_boundary_density')
    if absolute_sections is not None and result['sections'] >= absolute_sections:
        reasons.append('high_section_count')
    return reasons


def lower_count_retry(case, results, attempts, budget=2, selector='minimum_count', density=.9, absolute_sections=20):
    """Always spend the stated retry budget when triggered, even after agreement."""
    if budget not in [1, 2] or len(attempts) < budget:
        raise ValueError('One or two retry conditions are required')
    baseline = results['greedy']
    triggered = bool(over_split_reasons(baseline, density, absolute_sections))
    used = ['greedy'] + list(attempts[:budget]) if triggered else ['greedy']
    partitions = [results[key]['offsets'] for key in used]
    if selector == 'minimum_count':
        selected = min(range(len(used)), key=lambda i: len(partitions[i]))
    else:
        selected = select_partition(partitions, selector)
    chosen = results[used[selected]]
    return {'selected_condition': used[selected], 'extra_calls': len(used) - 1,
            'extra_seconds': sum(results[key]['seconds'] for key in used[1:]),
            'triggered': triggered, 'changed': chosen['offsets'] != baseline['offsets'],
            'still_flagged': bool(over_split_reasons(chosen, density, absolute_sections)),
            'offsets': chosen['offsets'], 'disagreement': any(p != partitions[0] for p in partitions[1:]),
            'attempts_used': used[1:], 'trigger_reasons': over_split_reasons(baseline, density, absolute_sections)}
