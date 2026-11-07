"""Tokenizer-aware, nonoverlapping source spans and approximately sized pages."""

import hashlib
import json
import random
import re


PAGE_TARGETS = (512, 1024, 2048, 4096, 8192)
SEPARATOR = '\n\n-----\n\n'
SENTENCE_END = re.compile(r'[.!?][\"\')\]]*\s+|\n\s*\n')
ALGORITHM = 'whole-review-greedy; sentence-first-oversize; character-fallback; v1'


def content_tokens(model, text):
    tokenizer = getattr(model, 'tokenize_content', None) or model.tokenize
    return len(tokenizer(text))


def input_tokens(model, text):
    counter = getattr(model, 'count_document_tokens', None)
    return counter(text) if counter else len(model.tokenize(text))


def split_source(text, fits):
    """Cover every source character once; keep sentences when they fit.

    Binary search finds a verified fitting character prefix for an oversized
    sentence. Token counts need not be perfectly monotone: maximal utilization
    is not promised, and every selected boundary is explicitly checked.
    """
    if not isinstance(text, str):
        raise ValueError('Source text must be a string')
    if not text:
        if not fits(''):
            raise ValueError('Template/prefix leaves no room in the model context')
        return [(0, 0)]
    boundaries = [match.end() for match in SENTENCE_END.finditer(text)]
    spans, start = [], 0
    while start < len(text):
        if fits(text[start:]):
            spans.append((start, len(text)))
            break
        low, high, best = start + 1, len(text), None
        while low <= high:
            middle = (low + high) // 2
            if fits(text[start:middle]):
                best, low = middle, middle + 1
            else:
                high = middle - 1
        if best is None:
            # A smaller tokenization can be irregular at a boundary. Verify
            # the minimum character explicitly before declaring no capacity.
            if not fits(text[start:start+1]):
                raise ValueError('Template/prefix leaves no room for a source character')
            best = start + 1
        candidates = [end for end in boundaries if start < end <= best]
        end = next((end for end in reversed(candidates) if fits(text[start:end])), best)
        if not fits(text[start:end]):
            raise ValueError('Selected source span exceeds its token budget')
        spans.append((start, end))
        start = end
    return spans


def prepare_document(content, prefix, model):
    limit = model.get_max_document_chunk_length()
    spans = split_source(content, lambda part: input_tokens(model, prefix + part) <= limit)
    return [{'text': prefix + content[start:end], 'input_token_count': input_tokens(model, prefix + content[start:end]),
             'content_start': start, 'content_end': end,
             'content_token_count': content_tokens(model, content[start:end])} for start, end in spans]


def render_page(spans):
    # Numeric review IDs belong in provenance, not in the model's text budget.
    return SEPARATOR.join(span['text'] for span in spans)


def prepare_review_pages(reviews, prefix, model, target=None, seed=0, appid=0):
    """Pack review-text tokens, excluding metadata, IDs and separator overhead.

    target=None is the fresh individual-review control: one review per page,
    with exactly the same prefix, framing and context policy as paged inputs.
    Source text, including whitespace and blank reviews, is never discarded.
    """
    if target is not None and target not in PAGE_TARGETS:
        raise ValueError('Unsupported review-page token target')
    limit = model.get_max_document_chunk_length()
    if target is not None and target >= limit:
        raise ValueError('Review-page target must be below --max-length to leave room for game metadata and separators')
    ordered = sorted(reviews.items())
    if any(type(rid) is not int or rid <= 0 or not isinstance(text, str) for rid, text in ordered):
        raise ValueError('Expected positive review IDs and string review texts')
    if target is not None:
        derived = hashlib.sha256(json.dumps([seed, appid]).encode()).digest()
        random.Random(int.from_bytes(derived, 'big')).shuffle(ordered)
    pages, pending = [], []

    def flush():
        nonlocal pending
        if not pending:
            return
        body = render_page(pending)
        text = prefix + body
        if input_tokens(model, text) > limit:
            raise ValueError('Prepared page exceeds model context')
        pages.append({'page_index': len(pages), 'text': text, 'body': body,
            'input_token_count': input_tokens(model, text), 'body_token_count': content_tokens(model, body),
            'prefix_token_count': content_tokens(model, prefix),
            'review_text_token_count': sum(span['text_token_count'] for span in pending),
            'review_count': len({span['review_id'] for span in pending}),
            'spans': [{key: value for key, value in span.items() if key != 'text'} for span in pending]})
        pending = []

    for rid, text in ordered:
        def fits(part):
            return ((target is None or content_tokens(model, part) <= target)
                    and input_tokens(model, prefix + render_page([{'review_id': rid, 'text': part}])) <= limit)
        spans = split_source(text, fits)
        for start, end in spans:
            part = text[start:end]
            span = {'review_id': rid, 'source_start': start, 'source_end': end, 'text': part,
                    'source_text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                    'text_token_count': content_tokens(model, part)}
            candidate = pending + [span]
            if pending and (target is None
                    or sum(item['text_token_count'] for item in candidate) > target
                    or input_tokens(model, prefix + render_page(candidate)) > limit):
                flush()
            pending.append(span)
            if target is None:
                flush()
    flush()
    validate_coverage(reviews, pages)
    return pages


def validate_coverage(reviews, pages):
    """Prove there are no omitted, repeated or overlapping source characters."""
    coverage = {rid: [] for rid in reviews}
    for page in pages:
        for span in page['spans']:
            rid = span['review_id']
            if rid not in coverage:
                raise ValueError('Page contains an unknown source review')
            coverage[rid].append((span['source_start'], span['source_end']))
    for rid, spans in coverage.items():
        position = 0
        for start, end in spans:
            if start != position or end < start or (end == start and reviews[rid]):
                raise ValueError(f'Review {rid}: overlapping or missing source characters')
            position = end
        if not spans or position != len(reviews[rid]) or (not reviews[rid] and spans != [(0, 0)]):
            raise ValueError(f'Review {rid}: incomplete source coverage')
