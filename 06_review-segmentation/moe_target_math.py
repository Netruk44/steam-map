"""Reference-calibrated split-rate fallback, separate from generation defaults."""
import statistics

TOKEN_BINS = [(0, 32), (32, 128), (128, 512), (512, None)]


def fit_targets(rows):
    """Equal-review mean cut fractions; zero-candidate reviews have no fraction."""
    eligible = [r for r in rows if r['candidates'] > 0]
    if not eligible:
        raise ValueError('No calibration reviews have candidate boundaries')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate calibration IDs')
    for r in rows:
        if not 0 <= r['cuts'] <= r['candidates']:
            raise ValueError('Invalid reference boundary count')
    def summarize(selected):
        usable = [r for r in selected if r['candidates'] > 0]
        return {'reviews': len(selected), 'eligible_reviews': len(usable),
                'rate': statistics.mean(r['cuts'] / r['candidates'] for r in usable) if usable else None,
                'pooled_rate_diagnostic': sum(r['cuts'] for r in usable) / sum(r['candidates'] for r in usable) if usable else None}
    return {'global': summarize(rows), 'length_bins': [
        {'lower_tokens': lo, 'upper_tokens': hi,
         **summarize([r for r in rows if r['tokens'] >= lo and (hi is None or r['tokens'] < hi)])}
        for lo, hi in TOKEN_BINS], 'training_ids': [r['id'] for r in rows],
        'training_token_range': [min(r['tokens'] for r in rows), max(r['tokens'] for r in rows)]}


def prediction(fit, tokens, candidates, mode):
    if mode not in ['global', 'length']:
        raise ValueError('Unknown target mode')
    band = fit['global'] if mode == 'global' else next(
        b for b in fit['length_bins'] if tokens >= b['lower_tokens'] and (b['upper_tokens'] is None or tokens < b['upper_tokens']))
    rate = band['rate'] if band['rate'] is not None else fit['global']['rate']
    return {'mode': mode, 'rate': rate, 'expected_cuts': rate * candidates,
            'calibration_eligible_reviews': band['eligible_reviews'],
            'length_bin': None if mode == 'global' else [band['lower_tokens'], band['upper_tokens']],
            'outside_training_length_range': not fit['training_token_range'][0] <= tokens <= fit['training_token_range'][1]}


def target_retry(results, target, attempts, budget=2, relative_tolerance=.75, absolute_tolerance=2, require_within_band=False):
    if budget not in [1, 2] or len(attempts) < budget:
        raise ValueError('One or two retry conditions required')
    if relative_tolerance < 0 or absolute_tolerance < 0:
        raise ValueError('Tolerances cannot be negative')
    expected = target['expected_cuts']
    tolerance = max(absolute_tolerance, relative_tolerance * expected)
    error = lambda key: abs(len(results[key]['offsets']) - expected)
    triggered = error('greedy') > tolerance
    used = ['greedy', *attempts[:budget]] if triggered else ['greedy']
    # Same candidate denominator within a review: closest count == closest percentage.
    closest = min(used, key=error)
    rejected = require_within_band and error(closest) > tolerance
    selected = 'greedy' if rejected else closest
    chosen = results[selected]
    return {'selected_condition': selected, 'triggered': triggered,
            'changed': chosen['offsets'] != results['greedy']['offsets'], 'offsets': chosen['offsets'],
            'extra_calls': len(used) - 1, 'extra_seconds': sum(results[k]['seconds'] for k in used[1:]),
            'attempts_used': used[1:], 'target': target, 'tolerance_cuts': tolerance,
            'closest_condition': closest, 'closest_error_cuts': error(closest), 'rejected_outside_band': rejected,
            'baseline_error_cuts': error('greedy'), 'selected_error_cuts': error(selected),
            'still_flagged': error(selected) > tolerance,
            'disagreement': any(results[k]['offsets'] != results['greedy']['offsets'] for k in used[1:])}
