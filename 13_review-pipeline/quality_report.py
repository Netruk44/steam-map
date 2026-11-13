"""Small standalone HTML pages for report-only input candidates; no annotation forms."""
import collections
import html
import json
from pathlib import Path
import unicodedata

STYLE = '''body{font:16px/1.5 system-ui;max-width:1150px;margin:30px auto;padding:0 20px;background:#f3f6f8;color:#223747}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:8px;text-align:left;border-bottom:1px solid #b8cbd5}details{margin:12px 0;border:1px solid #bdcdd6;padding:12px;background:white}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:360px;overflow:auto;padding:12px;background:#edf2f6;font:14px/1.6 system-ui}a{color:#09659b}.notice{padding:15px;background:#fff0cb}.pages a{display:inline-block;padding:4px 9px}.metrics{font-size:14px}'''


def shell(title, body):
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style>'+body+'</html>'


def card(row):
    esc = lambda x: html.escape(str(x))
    m = row['metrics']
    title = f"{row['label']} · {row['id']} · {', '.join(row['reasons'])}"
    stats = (f"{m['nonspace_graphemes']} visible graphemes; {100*m['nonword_grapheme_fraction']:.1f}% non-word; "
             f"{m['marks_nfc']} marks after NFC, maximum run {m['max_mark_run']}; "
             f"{100*m['drawing_fraction']:.1f}% drawing characters")
    stripped = ''.join(ch for ch in unicodedata.normalize('NFD', row['text']) if not unicodedata.category(ch).startswith('M'))
    diagnostic = ''
    if row.get('sanitization'):
        draft=row['sanitization']
        diagnostic = '<p>Sanitized embedding-input draft (not used in production): '+esc(draft['removed_codepoints'])+' codepoints removed; '+esc(draft['status'])+'.</p><pre>'+esc(draft['sanitized_text'])+'</pre>'
        diagnostic += '<details><summary>Exact removed source spans and derived hash</summary><pre>'+esc(json.dumps({'removed_source_spans':draft['removed_source_spans'],'sanitized_text_sha256':draft['sanitized_text_sha256']},indent=2))+'</pre></details>'
    elif 'stacked_combining_marks' in row['reasons']:
        diagnostic = '<p>Mark-stripped reading aid only; original source is unchanged:</p><pre>'+esc(stripped)+'</pre>'
    return ('<details id="case-'+esc(row['id'])+'"><summary>'+esc(title)+'</summary><p class="metrics">'+esc(stats)+
            '</p>'+diagnostic+'<details><summary>Full original review</summary><pre>'+esc(row['text'])+
            '</pre></details><p>Raw text SHA-256: <code>'+esc(row['text_sha256'])+'</code></p></details>')


def render(output, summary, candidate_path, page_size=100):
    output = Path(output)
    pages = output/'pages'
    pages.mkdir(exist_ok=True)
    # Representative extremes, boundary cases, and deterministic samples per reason.
    buckets = collections.defaultdict(list)
    count = 0
    page_rows = []
    files = []
    def flush():
        if not page_rows:
            return
        number = len(files)+1
        name = f'{number:04d}.html'
        nav = '<p><a href="../index.html">Overview</a>'
        if number > 1:
            nav += f' · <a href="{number-1:04d}.html">Previous</a>'
        if count < summary['flagged_reviews']:
            nav += f' · <a href="{number+1:04d}.html">Next</a>'
        nav += '</p>'
        (pages/name).write_text(shell(f'Input quality candidates · page {number}',
            '<h1>Input quality candidates</h1>'+nav+''.join(card(x) for x in page_rows)+nav))
        files.append(name)
        page_rows.clear()
    with Path(candidate_path).open() as f:
        for line in f:
            row = json.loads(line)
            count += 1
            page_rows.append(row)
            for reason in row['reasons']:
                # Keep a bounded panel selected by severity and distance to threshold.
                score = row['metrics']['mark_fraction'] if reason == 'stacked_combining_marks' else row['metrics']['drawing_fraction'] if reason == 'drawing_dominated_review' else row['metrics']['nonword_grapheme_fraction']
                buckets[reason].append((score, row))
                if len(buckets[reason]) > 24:
                    ordered = sorted(buckets[reason], key=lambda x:(x[0],x[1]['id']))
                    buckets[reason] = ordered[:8]+ordered[-8:]
            if len(page_rows) == page_size:
                flush()
    flush()
    assert count == summary['flagged_reviews']
    panel = {}
    for bucket in buckets.values():
        ordered = sorted(bucket,key=lambda x:(x[0],x[1]['id']))
        for _,row in ordered[:4]+ordered[-4:]:
            panel[row['id']] = row
    examples = sorted(panel.values(),key=lambda x:x['id'])
    (output/'examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2)+'\n')
    esc = lambda x:html.escape(str(x))
    body = '<h1>Unicode input-quality audit</h1><p class="notice">Report only. No reviews are quarantined or rewritten, and no pages, vectors, or maps are modified.</p>'
    body += '<p>Status: <b>'+esc(summary['status'])+'</b>. '+f"{summary['scanned_reviews']:,} review occurrences checked; {summary['flagged_reviews']:,} candidates; {summary['affected_games']:,} games."+'</p>'
    body += '<p>Candidate thresholds are provisional. Genuine Braille, code, equations, punctuation-heavy prose and mixed art/prose may need different treatment. These are diagnostics, not semantic quality judgments.</p>'
    body += '<p><a href="'+esc(Path(candidate_path).name)+'">All candidates (JSONL)</a> · <a href="summary.json">Summary and exact policy</a> · <a href="examples.json">Representative sources (JSON)</a></p>'
    if 'sanitization_candidates' in summary:
        body += '<p><a href="sanitization/index.html">Sanitized mark-stack drafts</a>: '+str(summary['sanitization_candidates'])+' sources; '+str(summary['empty_sanitization_drafts'])+' empty drafts. No derived text has been embedded.</p>'
    body += '<table><tr><th>Reason</th><th>Reviews (overlap allowed)</th></tr>'
    for reason,n in summary['reason_counts'].items():
        body += '<tr><td>'+esc(reason)+'</td><td>'+f'{n:,}'+'</td></tr>'
    body += '</table><h2>Games with most candidates</h2><table><tr><th>Game</th><th>Flagged reviews</th></tr>'
    for row in summary['top_games']:
        body += '<tr><td>'+esc(row['label'])+'</td><td>'+str(row['flagged_reviews'])+'</td></tr>'
    body += '</table><h2>Representative extremes and threshold-adjacent cases</h2>'+''.join(card(x) for x in examples)
    body += '<h2>All candidate pages</h2><div class="pages">'+''.join(f'<a href="pages/{name}">{i}</a>' for i,name in enumerate(files,1))+'</div>'
    (output/'index.html').write_text(shell('Unicode input-quality audit',body))


def render_sanitization(output, summary, draft_path, page_size=100):
    output=Path(output)
    root=output/'sanitization'
    pages=root/'pages'
    pages.mkdir(parents=True,exist_ok=True)
    files=[];rows=[];count=0;examples=[]
    def flush():
        if not rows:return
        number=len(files)+1;name=f'{number:04d}.html'
        nav='<p><a href="../index.html">Sanitization overview</a></p>'
        if number>1:nav+=f'<a href="{number-1:04d}.html">Previous</a> · '
        if count<summary['sanitization_candidates']:nav+=f'<a href="{number+1:04d}.html">Next</a>'
        (pages/name).write_text(shell('Sanitized mark-stack drafts', '<h1>Sanitized mark-stack drafts</h1>'+nav+''.join(card(r) for r in rows)+nav))
        files.append(name);rows.clear()
    with Path(draft_path).open() as f:
        for line in f:
            row=json.loads(line);count+=1;rows.append(row)
            score=row['sanitization']['removed_codepoints']/max(1,len(row['text']))
            examples.append((score,row))
            if len(examples)>24:
                ordered=sorted(examples,key=lambda x:(x[0],x[1]['id']))
                examples=ordered[:6]+ordered[-6:]
            if len(rows)==page_size:flush()
    flush()
    assert count==summary['sanitization_candidates']
    chosen=sorted(examples,key=lambda x:(x[0],x[1]['id']))
    panel={r['id']:r for _,r in chosen[:4]+chosen[-4:]}
    body='<h1>Sanitized mark-stack drafts</h1><p class="notice">Derived copies only. Raw reviews, current pages and embeddings are unchanged. No new embedding has been generated.</p>'
    body+=f"<p>{count:,} sources with removable stacks; {summary['empty_sanitization_drafts']:,} drafts empty after cleaning. Empty drafts must not be embedded.</p>"
    body+='<p>A removable raw mark run of at least eight first identifies an affected review. Heavy runs and shorter runs carrying the same U+0334–U+0338 overlay-stroke pattern are then cleaned. Ordinary accents in other runs, protected script marks, variation selectors, emoji sequences and all other characters remain verbatim. There is no global accent stripping or normalization. An eight-mark threshold is a candidate rule for inspection, not a guarantee of semantic correctness.</p>'
    body+='<p><a href="../index.html">Quality audit overview</a> · <a href="../'+html.escape(Path(draft_path).name)+'">All drafts, hashes and offset mappings (JSONL)</a></p>'
    body+='<h2>Examples with small and large removed fractions</h2>'+''.join(card(r) for r in panel.values())
    body+='<h2>All draft pages</h2><div class="pages">'+''.join(f'<a href="pages/{name}">{i}</a>' for i,name in enumerate(files,1))+'</div>'
    (root/'index.html').write_text(shell('Sanitized mark-stack drafts',body))
