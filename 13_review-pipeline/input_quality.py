"""Versioned, report-only Unicode input diagnostics; never normalize stored text."""
import hashlib
from pathlib import Path
import re
import unicodedata
import regex

POLICY = {
    'version': 2,
    'normalization': 'NFC for measurements only; raw source text and hashes retained',
    'stacked_combining_marks': {'min_marks': 100, 'min_mark_fraction': .5, 'min_mark_run': 8},
    'drawing_dominated_review': {'min_drawing_characters': 100, 'min_drawing_fraction': .75, 'min_nonempty_lines': 4},
    'nonword_dominated_review': {'min_nonspace_graphemes': 40, 'nonword_fraction_greater_than': .75},
    'word_definition': 'Non-whitespace grapheme containing Unicode letters/numbers, excluding pictographic/flag/keycap emoji',
    'drawing_ranges': ['U+2500–U+259F (box drawing and blocks)', 'U+2800–U+28FF (Braille patterns)'],
    'action': 'report only; no automatic exclusion',
}
GRAPHEMES = regex.compile(r'\X')
PICTOGRAPH = regex.compile(r'\p{Extended_Pictographic}|\p{Regional_Indicator}|\u20e3')
WORD = regex.compile(r'[\p{L}\p{N}]')
MARK_RUNS = regex.compile(r'\p{M}+')
DRAWING = regex.compile(r'[\u2500-\u259f\u2800-\u28ff]')
SPACE = re.compile(r'\s')
ASCII_WORD = re.compile(r'[a-zA-Z0-9]')


def policy_record():
    return {**POLICY, 'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'regex_version': regex.__version__, 'normalization_unicode_version': unicodedata.unidata_version}


def metrics(text):
    """Bounded per-review memory. ASCII fast path equals grapheme semantics here."""
    t = unicodedata.normalize('NFC', text)
    nonempty_lines = sum(bool(line.strip()) for line in t.splitlines())
    if t.isascii():
        # Every visible ASCII character is one grapheme; CRLF is whitespace.
        visible = len(SPACE.sub('', t))
        word = len(ASCII_WORD.findall(t))
        return {'characters_nfc': len(t), 'marks_nfc': 0, 'mark_fraction': 0., 'max_mark_run': 0,
                'nonspace_characters': visible, 'drawing_characters': 0, 'drawing_fraction': 0.,
                'nonempty_lines': nonempty_lines, 'nonspace_graphemes': visible,
                'letter_or_number_graphemes': word, 'nonword_grapheme_fraction': 1-word/visible if visible else 0.}
    runs = MARK_RUNS.findall(t)
    marks = sum(map(len, runs))
    visible = len(SPACE.sub('', t))
    art = len(DRAWING.findall(t))
    clusters = words = 0
    for g in GRAPHEMES.findall(t):
        if g.isspace():
            continue
        clusters += 1
        if len(g) == 1:
            words += g.isalnum() if g.isascii() else bool(WORD.fullmatch(g)) and not bool(PICTOGRAPH.search(g))
        elif WORD.search(g) and not PICTOGRAPH.search(g):
            words += 1
    return {'characters_nfc': len(t), 'marks_nfc': marks, 'mark_fraction': marks/len(t) if t else 0.,
            'max_mark_run': max(map(len, runs), default=0), 'nonspace_characters': visible,
            'drawing_characters': art, 'drawing_fraction': art/visible if visible else 0.,
            'nonempty_lines': nonempty_lines, 'nonspace_graphemes': clusters,
            'letter_or_number_graphemes': words, 'nonword_grapheme_fraction': 1-words/clusters if clusters else 0.}


def reasons(m):
    found = []
    p = POLICY['stacked_combining_marks']
    if m['marks_nfc'] >= p['min_marks'] and m['mark_fraction'] >= p['min_mark_fraction'] and m['max_mark_run'] >= p['min_mark_run']:
        found.append('stacked_combining_marks')
    p = POLICY['drawing_dominated_review']
    if m['drawing_characters'] >= p['min_drawing_characters'] and m['drawing_fraction'] >= p['min_drawing_fraction'] and m['nonempty_lines'] >= p['min_nonempty_lines']:
        found.append('drawing_dominated_review')
    p = POLICY['nonword_dominated_review']
    if m['nonspace_graphemes'] >= p['min_nonspace_graphemes'] and m['nonword_grapheme_fraction'] > p['nonword_fraction_greater_than']:
        found.append('nonword_dominated_review')
    return found
