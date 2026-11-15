#!/usr/bin/env python3
"""Export a static side-by-side smoke report and cross-runtime comparison."""
import argparse
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CURRENT={'segbot':'segbot-sample','bert-edu':'bert-edu-sample','bart-edu':'bart-edu-sample','span-aste':'span-aste-sample'}
CONTROL={'segbot':'segbot-torch2-v2','bert-edu':'bert-edu-torch2','bart-edu':'bart-edu-torch2-v2','span-aste':'span-aste-sentence-control'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(record,cases):
    if record['status']!='complete':raise ValueError('Cannot report failed/incomplete inference')
    if record['samples_sha256']!=digest(ROOT/'samples.json'):raise ValueError('Frozen sample checksum differs')
    if [row['id'] for row in record['cases']]!=[row['id'] for row in cases]:raise ValueError('Sample membership differs')
    for row,source in zip(record['cases'],cases):
        if row['text']!=source['text']:raise ValueError('Source text changed')
        text=row['text']
        if record['model']=='span-aste':
            for triplet in row['triplets']:
                for name in ('aspect','opinion'):
                    start,end=triplet[name+'_offsets']
                    if not 0<=start<end<=len(text) or text[start:end]!=triplet[name]:raise ValueError('Extraction offset differs from source')
        else:
            position=0
            for part in row['segments']:
                if part['start']!=position or part['end']<=position or part['text']!=text[position:part['end']]:raise ValueError('Source coverage failure')
                position=part['end']
            if position!=len(text):raise ValueError('Incomplete source coverage')


def compare(output):
    cases=json.loads((ROOT/'samples.json').read_text())['cases'];models={};comparisons={};inputs={}
    for name,directory in CURRENT.items():
        path=ROOT/'outputs'/directory/'samples.json';record=json.loads(path.read_text());validate(record,cases);models[name]=record
        inputs[str(path.relative_to(ROOT))]=digest(path)
        previous_path=ROOT/'outputs'/CONTROL[name]/'samples.json';previous=json.loads(previous_path.read_text());validate(previous,cases)
        inputs[str(previous_path.relative_to(ROOT))]=digest(previous_path)
        rows=[]
        for now,old in zip(record['cases'],previous['cases']):
            if name!='span-aste':
                same=now['predicted_token_ends']==old['predicted_token_ends']
                row={'id':now['id'],'token_boundaries_identical':same}
            else:
                key=lambda triplet:(tuple(triplet['aspect_offsets']),tuple(triplet['opinion_offsets']),triplet['polarity'])
                left={key(t):t for t in now['triplets']};right={key(t):t for t in old['triplets']};same=left.keys()==right.keys()
                difference=max([abs(left[k]['score']-right[k]['score']) for k in left.keys()&right.keys()]+[0.])
                row={'id':now['id'],'triplet_spans_and_labels_identical':same,'max_rounded_score_difference':difference}
            rows.append(row)
        comparisons[name]={'reference_torch':previous['software']['torch'],'current_torch':record['software']['torch'],'cases':rows}
    output.mkdir(parents=True,exist_ok=False)
    data={'models':models,'cross_runtime':comparisons,'scope':'Seven selected runtime examples; not an accuracy benchmark'}
    (output/'metrics.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    e=html.escape
    boundary_rows=[row for name,value in comparisons.items() if name!='span-aste' for row in value['cases']]
    span_rows=comparisons['span-aste']['cases']
    parity_summary=(f'{sum(row["token_boundaries_identical"] for row in boundary_rows)}/{len(boundary_rows)} paired segmentation examples retain identical token boundaries from Torch 2.0 to 2.8. '
        f'{sum(row["triplet_spans_and_labels_identical"] for row in span_rows)}/{len(span_rows)} Span-ASTE examples retain identical triplet spans and labels from Torch 1.12 to 2.8. ')
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pretrained segmentation samples</title>',
        '<style>body{font:16px/1.55 system-ui;max-width:1250px;margin:32px auto;padding:0 20px;color:#203c3c;background:#f4f7f6}table{border-collapse:collapse;width:100%;background:white}th,td{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #d9e1df}th:first-child{width:150px}.segment{display:block;white-space:pre-wrap;border-left:3px solid #119084;margin:5px 0;padding:3px 10px;background:#f0f8f6}.offset{font-size:11px;color:#667}.source{white-space:pre-wrap;background:white;padding:14px;border:1px solid #ccd9d5}a{color:#087c72}code{font-size:13px}details{margin:15px 0;padding:12px;background:white}.scroll{overflow:auto}</style>',
        '<h1>Pretrained segmentation: working smoke samples</h1><p>Four model families, seven frozen examples, CPU inference, Python 3.10.22 and PyTorch 2.8.0. Includes four synthetic controls and three actual frozen game reviews. These establish runtime feasibility, not semantic accuracy or production readiness.</p>',
        '<p>SegBot and BART use inference-only ports loaded strictly from converted original weights. BERT uses its original classifier state. Span-ASTE uses the author model with an AllenNLP compatibility patch and explicit dependency overrides. Its output is extraction, not complete-text segmentation.</p>',
        '<p><a href="metrics.json">Full results and runtime comparisons</a> · <a href="../../environments.json">Environments and dependency exceptions</a> · <a href="manifest.json">Report provenance</a></p>',
        '<details><summary>Compatibility checks and scope</summary><p>'+parity_summary+'The largest difference in the author-rounded Span-ASTE relation score is '+f'{max(row["max_rounded_score_difference"] for row in comparisons["span-aste"]["cases"]):.4f}'+'. SegBot/BART ports also match boundaries from the published Python classes on these inputs. The original Python 3.6/Torch 0.4 stack was not executed.</p><p>The smoke runners refuse overlong inputs instead of truncating or hanging. Original source characters and offsets are preserved. Technical windows, context-dependent EDUs, long-input handling, domain transfer and missing aspects still need broader inspection. Span-ASTE has declared dependency exceptions recorded above.</p></details>']
    for index,case in enumerate(cases):
        parts.append('<h2>'+e(case['id'])+'</h2><p>'+e(case['kind'])+'</p><div class="source">'+e(case['text'])+'</div><div class="scroll"><table><tr><th>Model</th><th>Output</th></tr>')
        for name,record in models.items():
            row=record['cases'][index];parts.append('<tr><th>'+e(name)+'</th><td>')
            if name=='span-aste':
                if not row['triplets']:parts.append('No triplets extracted. Original text remains available; no content is deleted.')
                for triplet in row['triplets']:
                    parts.append('<div><strong>'+e(triplet['aspect'])+'</strong> ← '+e(triplet['opinion'])+' <code>'+e(triplet['polarity'])+'</code></div>')
            else:
                for part in row['segments']:
                    if part['text'].strip():parts.append('<span class="segment"><span class="offset">'+f'{part["start"]}:{part["end"]}'+ '</span> '+e(part['text'])+'</span>')
            parts.append('</td></tr>')
        parts.append('</table></div>')
    (output/'index.html').write_text(''.join(parts)+'</html>')
    manifest={'kind':'segmentation_smoke_comparison','status':'complete','inputs':inputs,
        'implementation_sha256':digest(Path(__file__)),'files':{name:digest(output/name) for name in ('index.html','metrics.json')}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    print(compare(parser.parse_args().output.resolve()))
