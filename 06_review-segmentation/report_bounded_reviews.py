#!/usr/bin/env python3
"""Compare complete bounded inference runs, preserving every original source and output."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
MODELS=('bert-edu','bart-edu','span-aste')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_result(record,panel,panel_hash):
    if record.get('status')!='complete':raise ValueError('Incomplete bounded inference cannot be compared')
    if record['panel_sha256']!=panel_hash:raise ValueError('Frozen panel checksum differs')
    if [c['id'] for c in record['cases']]!=[c['id'] for c in panel['cases']]:raise ValueError('Frozen source membership differs')
    for row,case in zip(record['cases'],panel['cases']):
        if row['text_sha256']!=case['text_sha256'] or row['review_id']!=case['review_id'] or row['appid']!=case['appid']:raise ValueError('Original source identity differs')
        text=case['text']
        if row['status']!='complete':raise ValueError('Failed source cannot be hidden')
        if record['model']!='span-aste':
            start=0
            for segment in row['segments']:
                if segment['start']!=start or not start<segment['end']<=len(text) or segment['text']!=text[start:segment['end']]:raise ValueError('Segmentation source coverage failure')
                start=segment['end']
            if start!=len(text):raise ValueError('Source text omitted from segmentation')
            for b in row['boundaries']:
                if b['origin']!='model' or b['offset'] not in {s['end'] for s in row['segments'][:-1]}:raise ValueError('Synthetic edge presented as learned boundary')
            if {b['offset'] for b in row['boundaries']}!={s['end'] for s in row['segments'][:-1]}:raise ValueError('Segment boundary has no model evidence')
            owners=[0]*row['token_count']
            for w in row['windows']:
                if not 0<=w['start']<=w['owner_start']<=w['owner_end']<=w['end']<=row['token_count']:raise ValueError('Invalid window ownership')
                for i in range(w['owner_start'],w['owner_end']):owners[i]+=1
            if owners!=[1]*row['token_count']:raise ValueError('Model-token coverage failure')
        else:
            covered=set()
            for triplet in row['triplets']:
                for label in ('aspect','opinion'):
                    a,b=triplet[label+'_offsets']
                    if not 0<=a<b<=len(text) or text[a:b]!=triplet[label]:raise ValueError('Extraction source offset failure')
                    covered.update(range(a,b))
            remainder=set()
            for span in row['uncovered_text']:
                a,b=span['start'],span['end']
                if not 0<=a<b<=len(text) or text[a:b]!=span['text']:raise ValueError('Uncovered source span failure')
                if remainder.intersection(range(a,b)):raise ValueError('Overlapping uncovered source spans')
                remainder.update(range(a,b))
            if covered&remainder or covered|remainder!=set(range(len(text))):raise ValueError('Extraction discarded original source text')


def summarize(record):
    cases=record['cases'];seconds=sum(c['seconds'] for c in cases)
    common={'reviews':len(cases),'inference_windows':record['total_windows'],'recorded_case_seconds':seconds,
        'runtime_scope':'Recorded CPU case time includes tokenization/adapter work; excludes model loading; not a throughput benchmark'}
    if record['model']=='span-aste':
        return {**common,'triplets':sum(len(c['triplets']) for c in cases),'reviews_with_triplets':sum(bool(c['triplets']) for c in cases),
            'unsupported_sentences':sum(len(c['unsupported_inputs']) for c in cases),
            'zero_piece_word_observations':sum(len(w.get('zero_piece_words',[])) for c in cases for s in c['sentences'] for w in s['windows']),
            'median_extracted_character_fraction':statistics.median(c['diagnostics']['extracted_span_character_fraction'] for c in cases)}
    lengths=[len(s['text'].strip()) for c in cases for s in c['segments']]
    overlaps=[c['diagnostics']['overlap_positive_boundary_agreement'] for c in cases if c['diagnostics']['overlap_positive_boundary_agreement'] is not None]
    return {**common,'segments':len(lengths),'pooled_median_segment_characters':statistics.median(lengths),
        'equal_review_median_of_segment_medians':statistics.median(statistics.median(len(s['text'].strip()) for s in c['segments']) for c in cases),
        'shorter_than_15_characters':sum(n<15 for n in lengths),'mid_word_looking_boundaries':sum(c['diagnostics']['mid_word_boundaries'] for c in cases),
        'multi_window_reviews':sum(len(c['windows'])>1 for c in cases),
        'median_overlap_positive_boundary_agreement':statistics.median(overlaps) if overlaps else None,'measurable_overlap_reviews':len(overlaps)}


def export(panel_path,inputs,output):
    panel_path=panel_path.resolve(strict=True);panel=json.loads(panel_path.read_text());panel_hash=digest(panel_path)
    if panel['kind']!='frozen_real_segmentation_panel':raise ValueError('Wrong cohort kind')
    source=Path(panel['source_snapshot'])
    if digest(source)!=panel['source_snapshot_sha256']:raise ValueError('Original source snapshot differs')
    models={};input_records={}
    for name,path in zip(MODELS,inputs):
        path=path.resolve(strict=True);record=json.loads(path.read_text())
        if record['model']!=name:raise ValueError('Input model ordering differs')
        validate_result(record,panel,panel_hash)
        for filename,checksum in record['implementation_sha256'].items():
            snapshot=path.parent/'implementation'/filename
            if digest(snapshot)!=checksum:raise ValueError('Recorded implementation snapshot differs')
        models[name]=record;input_records[name]={'file':str(path),'sha256':digest(path)}
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    comparisons=[]
    for case,left,right in zip(panel['cases'],models['bert-edu']['cases'],models['bart-edu']['cases']):
        a={b['offset'] for b in left['boundaries']};b={b['offset'] for b in right['boundaries']}
        comparisons.append({'id':case['id'],'bert_boundaries':len(a),'bart_boundaries':len(b),'shared_boundaries':len(a&b),
            'boundary_jaccard':len(a&b)/len(a|b) if a|b else None})
    summary={name:summarize(record) for name,record in models.items()}
    metrics={'scope':'All 30 original reviews retained; input flags, fragmentation and boundary agreement are diagnostics, not semantic accuracy or opinion frequency',
        'panel':panel,'summary':summary,'boundary_comparisons':comparisons,'models':models,
        'selection_for_discussion':'Representative examples were chosen after inspecting results; the complete frozen set is inspectable below'}
    (output/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (output/'cohort.json').write_bytes(panel_path.read_bytes())
    (output/'index.html').write_text(render(metrics),encoding='utf-8')
    manifest={'kind':'bounded_real_review_report','status':'complete','panel':{'file':str(panel_path),'sha256':panel_hash},'inputs':input_records,
        'implementation_sha256':digest(Path(__file__)),'files':{filename:digest(output/filename) for filename in ('metrics.json','cohort.json','index.html')}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output


def render(metrics):
    e=html.escape;panel=metrics['panel'];summary=metrics['summary']
    selected={'1644940-150471579':'Mixed experience and polarity errors','1366540-172016042':'Negation, praise and missed aspects',
        '3240220-189414007':'Long migration complaint','526870-153423546':'Unicode stress case',
        '413150-151079559':'Pixel art, not prose','1472660-191609224':'Single-word criticism','1472660-202089944':'Short generic approval'}
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Thirty real reviews: learned segmentation and aspects</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1500px;margin:32px auto;padding:0 20px;color:#203c3c;background:#f4f7f6}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #d6e0dd}details{padding:12px;background:white;margin:14px 0}summary{cursor:pointer;font-weight:650}.scroll{overflow:auto}.models{display:grid;grid-template-columns:1fr 1fr;gap:16px}.segment{white-space:pre-wrap;overflow-wrap:anywhere;border-left:3px solid #188b80;margin:5px 0;padding:3px 8px;background:#f0f7f5}.bad{border-color:#c06d35}.offset{font-size:11px;color:#677}.source{white-space:pre-wrap;overflow-wrap:anywhere;max-height:30rem;overflow:auto;padding:12px;border:1px solid #ddd}.result{max-height:38rem;overflow:auto}.notice{background:#fff1df;padding:12px}.tag{font-size:12px;color:#526b67}a{color:#087a70}code{font-size:12px}details:target>summary{background:#e1f4ef}@media(max-width:900px){.models{display:block}}</style>',
        '<h1>Thirty real reviews: BERT EDU, BART EDU and Span-ASTE</h1>',
        '<p>12 games, 30 complete original reviews: 12 seeded random draws, 12 seeded long-review draws and six declared targeted sources. Seed 42. SegBot retains its earlier smoke results as a reference and was not rerun here.</p>',
        '<p>'+e(metrics['scope'])+'</p><p><a href="metrics.json">All results, windows and provenance</a> · <a href="cohort.json">Frozen source texts and selection reasons</a> · <a href="manifest.json">Checksums</a></p>',
        '<h2>Measured behavior</h2><div class="scroll"><table><tr><th>Model</th><th>Reviews retained</th><th>Inference windows</th><th>Output units</th><th>Recorded case seconds</th></tr>']
    for name,row in summary.items():
        units=f'{row["triplets"]} extracted triplets' if name=='span-aste' else f'{row["segments"]} segments'
        parts.append(f'<tr><td>{e(name)}</td><td>{row["reviews"]}</td><td>{row["inference_windows"]}</td><td>{units}</td><td>{row["recorded_case_seconds"]:.2f}</td></tr>')
    parts.append('</table></div><p>Times include tokenization/adapter work on CPU and exclude model loading. Runs overlapped; this is not a throughput benchmark. More segments or triplets do not mean better semantic coverage.</p>')
    parts.append('<p>BERT pooled median segment size: '+str(summary['bert-edu']['pooled_median_segment_characters'])+' characters; BART: '+str(summary['bart-edu']['pooled_median_segment_characters'])+'. Giving each review equal weight before taking the median gives '+str(summary['bert-edu']['equal_review_median_of_segment_medians'])+' and '+str(summary['bart-edu']['equal_review_median_of_segment_medians'])+' characters respectively. The difference exposes domination by one fragmented source.</p>')
    parts.append('<div class="notice">Technical windows are model capacity limits, not a semantic size target. Overlapping cores give each token one prediction owner. BART clipped window terminals are excluded as discourse boundaries. The complete original source end remains. Span-ASTE uses sentence context and bounded whole-word windows; missing predictions, unsupported single words and uncovered original text remain visible.</div>')
    parts.append('<h2>Cases for discussion</h2><p>'+e(metrics['selection_for_discussion'])+'</p><ul>')
    for case_id,label in selected.items():parts.append('<li><a href="#case-'+e(case_id)+'">'+e(label)+' — '+e(case_id)+'</a></li>')
    parts.append('</ul><h2>All frozen sources</h2>')
    for index,case in enumerate(panel['cases']):
        rows={name:record['cases'][index] for name,record in metrics['models'].items()}
        parts.append('<details id="case-'+case['id']+'"><summary>'+e(case['title'])+' — review '+str(case['review_id'])+' — '+str(case['source_text_tokens'])+' saved Qwen tokens</summary><p class="tag">'+e(case['selection_role']+': '+case['selection_reason'])+'</p>')
        parts.append('<details><summary>Full original review and input flags</summary><div class="source">'+e(case['text'])+'</div><pre>'+e(json.dumps(case['flags'],indent=2,ensure_ascii=False))+'</pre></details><div class="models">')
        for name in ('bert-edu','bart-edu'):
            row=rows[name];d=row['diagnostics'];fraction=row['unknown_token_count']/max(1,row['token_count'])
            parts.append('<section><h3>'+e(name)+'</h3><p>'+f'{len(row["segments"])} segments · {len(row["windows"])} windows · {row["unknown_token_count"]}/{row["token_count"]} [UNK] tokens · {d["mid_word_boundaries"]} inside-word-looking cuts'+'</p>')
            if fraction>.25:parts.append('<p class="notice">High [UNK] fraction: few segments may reflect lost lexical information, not good semantic boundaries.</p>')
            if row['window_policy'] and d['overlap_positive_boundary_agreement'] is not None:
                parts.append(f'<p>Overlapped positive-boundary agreement: {d["overlap_positive_boundary_agreement"]:.1%}; diagnostic only.</p>')
            parts.append('<div class="result">')
            for segment in row['segments']:
                flags=[b for b in row['boundaries'] if b['offset']==segment['end']]
                bad=any(b['mid_word'] for b in flags)
                parts.append('<div class="segment'+(' bad' if bad else '')+'"><span class="offset">'+f'{segment["start"]}:{segment["end"]}'+(' · inside-word-looking end' if bad else '')+'</span> '+e(segment['text'])+'</div>')
            parts.append('</div><details><summary>Technical windows and ownership</summary><div class="scroll"><table><tr><th>Source chars</th><th>Token window</th><th>Owner core</th></tr>')
            for w in row['windows']:parts.append(f'<tr><td>{w["source_start"]}:{w["source_end"]}</td><td>{w["start"]}:{w["end"]}</td><td>{w["owner_start"]}:{w["owner_end"]}</td></tr>')
            parts.append('</table></div></details></section>')
        parts.append('</div><h3>Span-ASTE</h3>');row=rows['span-aste']
        parts.append(f'<p>{len(row["triplets"])} triplets · {row["diagnostics"]["window_count"]} sentence/word windows. Extracted aspect/opinion spans cover {row["diagnostics"]["extracted_span_character_fraction"]:.1%} of source characters; this is not recall.</p>')
        for skipped in row['unsupported_inputs']:parts.append('<p class="notice">'+e(skipped['reason'])+f' (source {skipped["source_start"]}:{skipped["source_end"]}).</p>')
        zero=[w for s in row['sentences'] for w in s['windows'] if w.get('zero_piece_words')]
        if zero:parts.append('<p class="notice">Tokenizer normalized some original words to zero model pieces. Raw text and offsets were retained; these predictions need particular scrutiny.</p>')
        parts.append('<div class="result"><table><tr><th>Aspect</th><th>Opinion</th><th>Polarity</th><th>Source offsets</th><th>Model score</th></tr>')
        for t in row['triplets']:
            parts.append('<tr><td>'+e(t['aspect'])+'</td><td>'+e(t['opinion'])+'</td><td>'+e(t['polarity'])+'</td><td><code>'+e(str(t['aspect_offsets'])+' / '+str(t['opinion_offsets']))+f'</code></td><td>{t["score"]:.4f}</td></tr>')
        parts.append('</table></div>')
        if not row['triplets']:parts.append('<p>No triplets extracted; the original review is retained.</p>')
        parts.append('<details><summary>Original text outside extracted aspect/opinion spans</summary>')
        for span in row['uncovered_text']:parts.append('<div class="source"><span class="offset">'+f'{span["start"]}:{span["end"]}'+'</span> '+e(span['text'])+'</div>')
        parts.append('</details></details>')
    parts.append('<script>function reveal(){const id=decodeURIComponent(location.hash.slice(1));const node=document.getElementById(id);if(node&&node.tagName==="DETAILS")node.open=true;}addEventListener("hashchange",reveal);reveal();</script></html>')
    return ''.join(parts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--bert',type=Path,required=True);parser.add_argument('--bart',type=Path,required=True);parser.add_argument('--span',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    print(export(args.panel,[args.bert,args.bart,args.span],args.output))
