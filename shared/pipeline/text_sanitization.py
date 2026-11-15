"""Embedding-input drafts with exact raw-source mappings; no stored text rewriting."""
import hashlib
from pathlib import Path
import unicodedata
import regex

SANITIZER = {
    'version': 2,
    'mode': 'draft only; not applied to production packing or embedding',
    'minimum_mark_run': 8,
    'removable_ranges': ['U+0300–U+036F','U+1AB0–U+1AFF','U+1DC0–U+1DFF','U+FE20–U+FE2F'],
    'rule': 'Require a removable raw mark run of at least eight, then clean that run and shorter runs carrying the same overlay-stroke signature',
    'followup_overlay_signature': 'U+0334–U+0338; remove only eligible marks in the same consecutive run',
    'normalization': 'none; retain every original codepoint outside removed spans',
}
RUNS = regex.compile(r'\p{M}+')
OVERLAYS = regex.compile(r'[\u0334-\u0338]')
REMOVABLE = regex.compile(r'[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\ufe20-\ufe2f]')


def record():
    return {**SANITIZER,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'regex_version':regex.__version__,'unicode_version':unicodedata.unidata_version}


def sanitize_excessive_marks(text):
    """Return None unless eligible codepoints were removed; offsets are Python codepoints."""
    runs = list(RUNS.finditer(text))
    # Keep the original detection gate: the set of eligible source texts is
    # unchanged. The second pass removes residual runs in the same Zalgo style.
    if not any(r.end()-r.start() >= SANITIZER['minimum_mark_run'] and REMOVABLE.search(r.group()) for r in runs):
        return None
    removed = []
    for run in runs:
        if run.end()-run.start() < SANITIZER['minimum_mark_run'] and not OVERLAYS.search(run.group()):
            continue
        for offset in range(run.start(),run.end()):
            if REMOVABLE.fullmatch(text[offset]):
                if removed and removed[-1][1] == offset:
                    removed[-1][1] = offset+1
                else:
                    removed.append([offset,offset+1])
    if not removed:
        return None
    chunks,kept = [],[]
    source_start=derived_start=0
    for a,b in [*removed,[len(text),len(text)]]:
        if a>source_start:
            chunk=text[source_start:a]
            chunks.append(chunk)
            kept.append({'source_start':source_start,'source_end':a,
                         'sanitized_start':derived_start,'sanitized_end':derived_start+len(chunk)})
            derived_start+=len(chunk)
        source_start=b
    sanitized=''.join(chunks)
    return {'sanitized_text':sanitized,'sanitized_text_sha256':hashlib.sha256(sanitized.encode()).hexdigest(),
            'source_text_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'removed_source_spans':removed,'retained_source_spans':kept,
            'removed_codepoints':sum(b-a for a,b in removed),
            'source_characters':len(text),'sanitized_characters':len(sanitized),
            'status':'changed' if sanitized.strip() else 'empty_after_sanitization',
            'offset_units':'Unicode codepoints (Python string offsets)',
            'embedding_generated':False}


def project_offset(offset, draft):
    """Project a raw boundary into the draft; boundaries inside removed spans collapse."""
    if not isinstance(offset,int) or not 0<=offset<=draft['source_characters']:
        raise ValueError('Source offset is out of range')
    return offset-sum(max(0,min(offset,b)-a) for a,b in draft['removed_source_spans'] if a<offset)


def project_partition(text, offsets, draft):
    """Preserve raw evidence while deriving monotonic nonempty sanitized sections."""
    if hashlib.sha256(text.encode()).hexdigest()!=draft['source_text_sha256']:
        raise ValueError('Sanitization draft belongs to a different source text')
    if offsets!=sorted(set(offsets)) or any(not 0<x<len(text) for x in offsets):
        raise ValueError('Invalid source partition')
    points=[0,*offsets,len(text)]
    rows=[]
    for start,end in zip(points,points[1:]):
        a,b=project_offset(start,draft),project_offset(end,draft)
        if a<b:
            rows.append({'source_start':start,'source_end':end,'sanitized_start':a,'sanitized_end':b,
                         'text':draft['sanitized_text'][a:b]})
    assert ''.join(r['text'] for r in rows)==draft['sanitized_text']
    return rows
