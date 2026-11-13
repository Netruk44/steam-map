"""Static candidate pages and threshold-adjacent examples for compression audits."""
import collections
import hashlib
import html
import json
from pathlib import Path

STYLE = '''body{font:16px/1.55 system-ui;max-width:1200px;margin:30px auto;padding:0 20px;background:#f3f6f8;color:#223747}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:9px;text-align:left;border-bottom:1px solid #b8cbd5}details{margin:12px 0;padding:12px;background:white}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:350px;overflow:auto;padding:12px;background:#edf2f6;font:14px/1.6 monospace}a{color:#09659b}.notice{padding:18px;background:#fff0cb}.links a{display:inline-block;padding:5px}.scroll{overflow:auto}'''


def shell(title,body):
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style>'+body+'</html>'


def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'


def card(row):
    m=row['metrics'];esc=html.escape
    text=''.join('\\x'+format(ord(c),'02x') if ord(c)<32 and c not in '\n\r\t' else c for c in row['text'])
    return '<details id="case-'+esc(row['id'])+'"><summary>'+esc(row['label'])+' · '+esc(row['id'])+f' · {100*m["ratio"]:.2f}% ratio · {m["utf8_bytes"]:,} bytes</summary><p>'+esc(', '.join(row['reasons']) or 'comparison: not flagged')+f'; {m["compressed_bytes"]:,} compressed bytes.</p><pre>'+esc(text)+'</pre><p>Raw SHA-256: <code>'+esc(row['text_sha256'])+'</code></p></details>'


def render(output,summary,page_size=50):
    output=Path(output);pages=output/'pages';pages.mkdir(exist_ok=True)
    lists=collections.defaultdict(list);counts=collections.Counter();files=collections.defaultdict(list)
    low_examples=[]
    def flush(reason):
        rows=lists[reason]
        if not rows:return
        number=len(files[reason])+1;name=f'{reason}-{number:04d}.html'
        body='<h1>'+reason.replace('_',' ').capitalize()+'</h1><p><a href="../index.html">Overview</a></p>'
        if number>1:body+=f'<a href="{reason}-{number-1:04d}.html">Previous</a> · '
        if counts[reason]<summary['reason_counts'].get(reason,0):body+=f'<a href="{reason}-{number+1:04d}.html">Next</a>'
        (pages/name).write_text(shell(reason,body+''.join(card(x) for x in rows)))
        files[reason].append(name);rows.clear()
    with (output/summary['candidate_file']).open() as stream:
        for line in stream:
            row=json.loads(line);reason=row['reasons'][0];counts[reason]+=1;lists[reason].append(row)
            if reason=='very_compressible':
                low_examples.append(row)
                if len(low_examples)>60:
                    low_examples=sorted(low_examples,key=lambda r:(r['metrics']['ratio'],r['id']))[:10]+sorted(low_examples,key=lambda r:(abs(r['metrics']['ratio']-.1),r['id']))[:10]
            if len(lists[reason])>=page_size:flush(reason)
    for reason in lists:flush(reason)
    if dict(counts)!=summary['reason_counts']:raise ValueError('Candidate manifest counts differ from measured summary')
    # Choose a reproducible text-hash sample from each band, plus its closest
    # lower/upper edge. Bounded memory and distinct source text in every band.
    bands={k:{} for k in ['60–65%','65–70%','70–75%','75–80%','80–85%','85–90%','90%+']}
    edges={k:[] for k in bands};bandcounts=collections.Counter()
    def bandof(ratio):
        for limit,name in [(.65,'60–65%'),(.70,'65–70%'),(.75,'70–75%'),(.80,'75–80%'),(.85,'80–85%'),(.90,'85–90%')]:
            if ratio<=limit:return name
        return '90%+'
    with (output/summary['comparison_file']).open() as stream:
        for line in stream:
            row=json.loads(line);name=bandof(row['metrics']['ratio']);bandcounts[name]+=1
            bucket=bands[name];bucket[row['text_sha256']]=row
            if len(bucket)>40:
                keep=sorted(bucket)[:20];bands[name]={k:bucket[k] for k in keep}
            edge=edges[name];edge.append(row)
            if len(edge)>20:
                edge.sort(key=lambda r:(r['metrics']['ratio'],r['id']));edges[name]=edge[:4]+edge[-4:]
    examples={}
    for name,bucket in bands.items():
        chosen={r['text_sha256']:r for r in sorted(bucket.values(),key=lambda r:r['text_sha256'])[:10]+edges[name]}
        examples[name]=sorted(chosen.values(),key=lambda r:(r['metrics']['ratio'],r['id']))
    (output/'upper-examples.json').write_text(json.dumps({'band_occurrences':dict(bandcounts),'examples':examples},ensure_ascii=False,indent=2)+'\n')
    body='<h1>Upper compression-ratio examples</h1><p><a href="index.html">Overview</a></p><p class="notice">These are raw review sources sampled by text hash and band edges, including unflagged text below the 70% cutoff. They are not relevance labels or automatic exclusions. Control characters are escaped for display; exact raw strings remain in the JSONL evidence.</p>'
    for name,rows in examples.items():
        body+='<h2>'+html.escape(name)+f' · {bandcounts[name]:,} occurrences</h2>'+''.join(card(r) for r in rows)
    (output/'upper-examples.html').write_text(shell('Upper compression threshold examples',body))
    esc=lambda x:html.escape(str(x))
    body='<h1>Whole-catalogue compression audit</h1><p class="notice">Report only. No production review, quarantine, policy, sanitization, page, vector or map is modified.</p>'
    body+=f'<p>Status: {esc(summary["status"])}. {summary["scanned_reviews"]:,} primary reviews scanned; {summary["eligible_reviews"]:,} at least {summary["rule"]["minimum_utf8_bytes"]:,} UTF-8 bytes; {summary["flagged_reviews"]:,} candidate occurrences.</p>'
    upper=summary['rule']['ratio_above']
    threshold=f'{100*summary["rule"]["ratio_below"]:g}%'
    threshold+=(f' and &gt;{100*upper:g}% (report only)' if upper is not None else '; upper-ratio flags are disabled')
    body+='<p>Ratio = zlib level-1 compressed size / original UTF-8 size. Raw text is not normalized. Flags use strict &lt;'+threshold+'. Review occurrences preserve source frequency; repeated exact text also has a separate unique-body count.</p><p><a href="upper-examples.html">Inspect upper-ratio diagnostic examples</a> · <a href="upper-examples.json">Upper examples JSON</a> · <a href="candidates.jsonl">All candidates JSONL</a> · <a href="summary.json">Summary / algorithm / threshold counts</a></p>'
    body+=table(['Reason','Review occurrences','Unique bodies'],[[esc(k),f'{v:,}',f'{summary["unique_flagged_texts"].get(k,0):,}'] for k,v in summary['reason_counts'].items()])
    body+='<h2>Upper thresholds</h2><p>Each row counts ratio strictly above that cutoff among all eligible sources. These counts do not measure false positives; inspect source text.</p>'
    body+=table(['Ratio above','Reviews','Eligible population'],[[f'{100*float(k):g}%',f'{v:,}',f'{100*v/max(summary["eligible_reviews"],1):.4f}%'] for k,v in summary['above_upper_threshold'].items()])
    body+='<h2>Distribution by source length</h2>'
    body+=table(['UTF-8 bytes','Reviews','Mean','Median','90th','99th','99.9th','Maximum'],[[f'{d["minimum_utf8_bytes"]:,}–'+(f'{d["maximum_utf8_bytes_exclusive"]-1:,}' if d['maximum_utf8_bytes_exclusive'] else '∞'),f'{d["reviews"]:,}',f'{100*d["mean"]:.2f}%']+[f'{100*d["quantiles"][str(q)]:.2f}%' for q in [.5,.9,.99,.999,1]] for d in summary['length_distributions']])
    body+='<h2>Lower-tail examples</h2><p>Very low ratios and sources near 10%, selected after measuring. A low ratio can also indicate useful prose containing large copied/repetitive blocks.</p>'
    chosen={r['text_sha256']:r for r in low_examples}
    body+=''.join(card(r) for r in sorted(chosen.values(),key=lambda r:r['metrics']['ratio'])[:20])
    body+='<h2>Games with most candidate sources</h2>'+table(['Game','Flagged','Reasons'],[[esc(r['label']),str(r['flagged']),esc(r['counts'])] for r in summary['top_games']])
    body+='<h2>All source pages</h2>'
    for reason,names in files.items():body+='<h3>'+esc(reason)+'</h3><div class="links">'+''.join(f'<a href="pages/{name}">{i+1}</a>' for i,name in enumerate(names))+'</div>'
    body+='<p>Reads are bounded batches rather than a long-lived production snapshot. Source/quarantine revisions at the start/end are recorded. Cache reuse binds exact raw-text hashes and compressor/runtime identity. A rerun rescans current sources and reuses measurements; no whole-dataset completed flag suppresses new sources.</p>'
    (output/'index.html').write_text(shell('Whole-catalogue compression audit',body))
