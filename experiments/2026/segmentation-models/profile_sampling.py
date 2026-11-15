"""Predeclared review-level sampling for the expanded profile experiment."""
import hashlib
import random

from freeze_real_reviews import features
from run_id_validation import STRESS, stress_matches


def rng(seed, *keys):
    return random.Random(int.from_bytes(hashlib.sha256((':'.join(map(str, (seed,) + keys))).encode()).digest(), 'big'))


def case_record(app, review, game, role):
    text = review['text'] or ''
    return {'id': '{}-{}'.format(app, review['review_id']), 'appid': app, 'review_id': review['review_id'],
            'title': game['variables']['app_name'], 'text': text, 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'source_text_tokens': review['text_token_count'], 'was_null': review.get('was_null', review['text'] is None),
            'selection_role': role, 'flags': features(text)}


def select(snapshot, previous_panels, seed=44, target=50):
    previous = {c['review_id']: c for panel in previous_panels for c in panel['cases']}
    diagnostics = {rid: dict(c, selection_role='diagnostic_previous_' + c['selection_role']) for rid, c in previous.items()
                   if not c['selection_role'].startswith('seeded_random')}
    weak_ids = (211006656, 209778886)
    population = {r['review_id']: (int(app), r, game) for app, game in snapshot['games'].items() for r in game['reviews']}
    for rid in weak_ids:
        app, review, game = population[rid]
        diagnostics[rid] = case_record(app, review, game, 'diagnostic_named_weak_match')
    primary, games = [], []
    for app in sorted(map(int, snapshot['games'])):
        game = snapshot['games'][str(app)]
        nonempty = sorted([r for r in game['reviews'] if (r['text'] or '').strip()], key=lambda r: r['review_id'])
        eligible = [r for r in nonempty if r['review_id'] not in diagnostics]
        ordered = list(eligible); rng(seed, 'primary', app).shuffle(ordered)
        selected = ordered[:target]
        primary.extend(case_record(app, review, game, 'primary_uniform') for review in selected)
        games.append({'appid': app, 'title': game['variables']['app_name'], 'available_reviews': len(game['reviews']),
                      'nonempty_reviews': len(nonempty), 'eligible_reviews': len(eligible), 'selected_reviews': len(selected),
                      'insufficient_for_target': len(eligible) < target,
                      'nested_case_ids': ['{}-{}'.format(app, r['review_id']) for r in selected],
                      'eligible_review_ids_sha256': hashlib.sha256(','.join(str(r['review_id']) for r in eligible).encode()).hexdigest()})
    # Thinking ordinary examples are drawn from the already-fixed primary bank.
    thinking = []
    for game in games:
        pool = [c for c in primary if c['appid'] == game['appid'] and c['review_id'] not in previous
                and c['source_text_tokens'] <= 300 and not c['flags']['bbcode'] and not stress_matches('non_prose', {'text': c['text'], 'text_token_count': c['source_text_tokens']})]
        if not pool:
            raise ValueError('No fresh ordinary thinking example for game {}'.format(game['appid']))
        c = rng(seed, 'thinking_ordinary', game['appid']).choice(sorted(pool, key=lambda c: c['id']))
        thinking.append({'case_id': c['id'], 'stratum': 'ordinary_primary'})
    used = {c['review_id'] for c in primary} | set(previous)
    unavailable = []
    difficult_games = set()
    for role in STRESS:
        pool = [(app, r, game) for rid, (app, r, game) in sorted(population.items()) if rid not in used and (r['text'] or '').strip() and stress_matches(role, r)]
        distinct = [item for item in pool if item[0] not in difficult_games]
        pool = distinct or pool
        if not pool:
            unavailable.append(role); continue
        app, review, game = rng(seed, 'thinking_difficult', role).choice(pool)
        c = case_record(app, review, game, 'diagnostic_new_' + role)
        diagnostics[review['review_id']] = c; used.add(review['review_id']); difficult_games.add(app)
        thinking.append({'case_id': c['id'], 'stratum': 'difficult_' + role})
    primary.sort(key=lambda c: (c['appid'], c['review_id']))
    diagnostic_cases = sorted(diagnostics.values(), key=lambda c: (c['appid'], c['review_id']))
    if {c['review_id'] for c in primary} & {c['review_id'] for c in diagnostic_cases}:
        raise ValueError('Diagnostic review leaked into primary profiles')
    return {'primary': primary, 'diagnostics': diagnostic_cases, 'games': games, 'thinking_subset': thinking,
            'unavailable_difficult_strata': unavailable,
            'named_weak_match': {'left_case_id': '427520-211006656', 'right_case_id': '1472660-209778886',
                                 'label': 'User-identified factory-addiction / motion-sickness weak match',
                                 'dsp_no_place_like_home': 'Unresolved; inspect expanded profile source evidence separately'}}


def sampling_paths(games, seed=44, repeats=12, sizes=(10, 25, 50)):
    paths = []
    for game in games:
        bank = game['nested_case_ids']
        for n in sizes:
            paths.append({'family': 'nested', 'repeat': 0, 'size': n, 'appid': game['appid'],
                          'case_ids': bank[:min(n, len(bank))], 'replacement': False})
        for repeat in range(repeats):
            shuffled = list(bank); rng(seed, 'subsample', game['appid'], repeat).shuffle(shuffled)
            for n in sizes:
                if n < len(bank):
                    paths.append({'family': 'subsample', 'repeat': repeat, 'size': n, 'appid': game['appid'],
                                  'case_ids': shuffled[:n], 'replacement': False})
            boot = rng(seed, 'bootstrap', game['appid'], repeat).choices(bank, k=max(sizes))
            for n in sizes:
                paths.append({'family': 'bootstrap', 'repeat': repeat, 'size': n, 'appid': game['appid'],
                              'case_ids': boot[:n], 'replacement': True})
    return paths


SUBJECT_QUERIES = {
    'inventory': ['Inventory capacity, storage limits, and managing collected items.',
                  'A small backpack or storage limit forces repeated trips to unload collected items.',
                  'Inventory organization and storage are convenient and satisfying.'],
    'travel': ['Moving between locations, walking time, and fast travel.',
               'Long journeys or restricted fast travel make repeated trips tedious.',
               'Movement and fast travel make exploring and transporting resources convenient.'],
    'controls': ['Keyboard, mouse, controller input, camera movement, and controlling the game.',
                 'Awkward controls or camera movement make it difficult or uncomfortable to play.',
                 'Responsive controls make movement and interaction comfortable.'],
    'performance': ['Frame rate, stutter, loading times, crashes, and technical performance.',
                    'Poor frame rate, crashes, or loading problems interrupt gameplay.',
                    'The game runs smoothly with stable frame rate and short loading times.'],
    'automation': ['Factory automation, production chains, logistics, and resource transport.',
                   'Designing and optimizing automated production and logistics is satisfying.',
                   'Automation or factory logistics become tedious, restricted, or hard to manage.']}

QUERY_INSTRUCTION = 'Retrieve player-review passages about the same gameplay subject, preserving the described problem, opinion, and qualifications.'
