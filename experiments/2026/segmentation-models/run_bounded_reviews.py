#!/usr/bin/env python3
"""Run three pretrained candidates over a frozen bounded real-review panel."""
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import unicodedata

from bounded_runtime import ROOT,load
from bounded_windows import windows,piece_windows,source_segments
from run_samples import digest,publisher_spacing,remap_offsets


def edu(text,runtime,name,budget=1000):
    import torch
    tokenizer=runtime['tokenizer'];model=runtime['model']
    prepared,mapping=publisher_spacing(text)
    encoded=tokenizer(prepared,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False)
    ids=encoded['input_ids'];offsets=remap_offsets(encoded['offset_mapping'],mapping)
    maximum,overlap=(256,64) if name=='bert-edu' else (128,32)
    plan=windows(len(ids),maximum,overlap);proposals={};window_records=[];observations={}
    if len(plan)>budget:raise ValueError('Technical windows exceed remaining experiment budget before inference')
    for index,window in enumerate(plan):
        a,b=window['start'],window['end'];current=ids[a:b];real=len(current)
        inputs=torch.tensor([current+[1]*(maximum-real)]);mask=torch.tensor([[1]*real+[0]*(maximum-real)])
        with torch.inference_mode():
            if name=='bert-edu':
                logits=model(inputs,attention_mask=mask).logits[0,:real]
                if not torch.isfinite(logits).all():raise ValueError('Non-finite boundary logits')
                predicted=torch.nonzero(logits.argmax(dim=-1)==1).flatten().tolist()
                terminal_exclusions=[]
            else:
                predicted,trace=model.boundaries(inputs,mask,real)
                terminal_exclusions=[j for j in predicted if j==real-1]
                # BART's pointer always terminates at/beyond the technical window end.
                # A clipped terminal is not evidence for a semantic source boundary.
                predicted=[j for j in predicted if j!=real-1]
        positives=set(predicted)
        for j in range(real):
            if name=='bart-edu' and j==real-1:continue
            observations.setdefault(a+j,[]).append(j in positives)
        accepted=[]
        for j in predicted:
            token_index=a+j
            if not window['owner_start']<=token_index<window['owner_end']:continue
            offset=offsets[token_index][1]
            if not 0<offset<len(text) or not text[offset:].strip():continue
            entry={'offset':offset,'window_index':index,'token_index':token_index,'origin':'model',
                'left_context_tokens':j,'right_context_tokens':real-j-1,
                'mid_word':bool(text[offset-1].isalnum() and text[offset].isalnum() or unicodedata.combining(text[offset]))}
            proposals.setdefault(offset,[]).append(entry);accepted.append(offset)
        window_records.append({**window,'window_index':index,'predicted_local_token_ends':predicted,
            'discarded_pointer_terminal_ends':terminal_exclusions,'owned_source_boundaries':accepted,
            'source_start':min((s for s,e in offsets[a:b] if e>s),default=0),
            'source_end':max((e for s,e in offsets[a:b]),default=0)})
    boundaries=[{**entries[0],'duplicate_token_votes':len(entries)} for offset,entries in sorted(proposals.items())]
    shared=[values for values in observations.values() if len(values)>1]
    positive_shared=[values for values in shared if any(values)]
    segments=source_segments(text,boundaries)
    return {'status':'complete','token_count':len(ids),'unknown_token_count':sum(i==tokenizer.unk_token_id for i in ids),
        'window_policy':{'maximum_tokens':maximum,'overlap_tokens':overlap,'ownership':'Midpoint of adjacent overlapping windows; exactly one owner per token',
            'technical_edges':'Do not force segment breaks; exclude BART clipped pointer terminals; final original-source end retained'},
        'windows':window_records,'boundaries':boundaries,'segments':segments,
        'diagnostics':{'window_count':len(plan),'segment_count':len(segments),'mid_word_boundaries':sum(b['mid_word'] for b in boundaries),
            'overlap_tokens_with_predictions_in_multiple_windows':len(shared),
            'overlap_positive_boundary_positions':len(positive_shared),
            'overlap_positive_boundary_agreement':sum(all(v) for v in positive_shared)/len(positive_shared) if positive_shared else None},
        'coverage':'All original characters exactly once; retained source end is not a learned topic boundary'}


def extraction(text,runtime,case_id,budget=1000):
    import torch
    tokenizer=runtime['tokenizer'];word_tokenizer=runtime['word_tokenizer']
    sentence_records=[];triplets={};window_count=0;skipped=[]
    for sentence_index,(a,b) in enumerate(runtime['sentence_tokenizer'].span_tokenize(text)):
        sentence=text[a:b];words=word_tokenizer.tokenize(sentence)
        offsets=[(a+s,a+e) for s,e in word_tokenizer.span_tokenize(sentence)]
        if len(words)!=len(offsets):raise ValueError('Word/source alignment failure')
        piece_ids=[tokenizer.encode(word,add_special_tokens=False) for word in words]
        counts=[len(values) for values in piece_ids]
        if len(words)<2:
            skipped.append({'source_start':a,'source_end':b,'reason':'Fewer than two words; unsupported author model input; text retained'})
            sentence_records.append({'source_start':a,'source_end':b,'word_count':len(words),'windows':[],'status':'unsupported_single_word'})
            continue
        plan=piece_windows(counts);records=[]
        for index,window in enumerate(plan):
            if window_count>=budget:raise ValueError('Technical windows exceed remaining experiment budget before inference')
            start,end=window['start'],window['end'];current=words[start:end]
            if sum(counts[start:end])==0:
                skipped.append({'source_start':offsets[start][0],'source_end':offsets[end-1][1],
                    'reason':'Tokenizer normalizes this entire window to no model pieces; raw text retained'})
                records.append({**window,'window_index':index,'status':'unsupported_no_model_pieces','source_start':offsets[start][0],'source_end':offsets[end-1][1]})
                continue
            if len(current)<2:
                raise ValueError('Window policy generated an unsupported singleton inside a supported sentence')
            document={'doc_key':f'{case_id}:{sentence_index}:{index}','sentences':[current]}
            with torch.inference_mode():
                instance=runtime['reader'].text_to_instance(document)
                predicted=runtime['predictor'].predict_instance(instance)
            if predicted.get('_FAILED_PREDICTION'):raise ValueError('Predictor returned failure marker')
            proposals=[];accepted=[]
            for o_start,o_end,t_start,t_end,label,score,probability in predicted.get('predicted_relations',[[]])[0]:
                if not 0<=o_start<=o_end<len(current) or not 0<=t_start<=t_end<len(current):raise ValueError('Predicted span outside window')
                owner=(start+t_start+start+t_end)/2
                target=(offsets[start+t_start][0],offsets[start+t_end][1]);opinion=(offsets[start+o_start][0],offsets[start+o_end][1])
                row={'aspect':text[target[0]:target[1]],'aspect_offsets':list(target),'opinion':text[opinion[0]:opinion[1]],
                    'opinion_offsets':list(opinion),'polarity':label,'score':float(score),'probability':float(probability),
                    'sentence_index':sentence_index,'window_index':index,'aspect_word_center':owner,
                    'near_window_edge':min(t_start,o_start,len(current)-1-t_end,len(current)-1-o_end)<8}
                proposals.append(row)
                if window['owner_start']<=owner<window['owner_end']:
                    key=(*target,*opinion,label)
                    if key not in triplets or probability>triplets[key]['probability']:triplets[key]=row
                    accepted.append(row)
            records.append({**window,'window_index':index,'source_start':offsets[start][0],'source_end':offsets[end-1][1],
                'owned_triplet_count':len(accepted),'proposed_triplets':proposals,
                'zero_piece_words':[{'source_start':offsets[j][0],'source_end':offsets[j][1],'text':text[offsets[j][0]:offsets[j][1]]}
                    for j in range(start,end) if not piece_ids[j]],
                'unknown_piece_count':sum(token==tokenizer.unk_token_id for ids in piece_ids[start:end] for token in ids)})
            window_count+=1
        sentence_records.append({'source_start':a,'source_end':b,'word_count':len(words),'wordpiece_count':sum(counts),
            'windows':records,'status':'complete'})
    values=sorted(triplets.values(),key=lambda t:(t['aspect_offsets'],t['opinion_offsets'],t['polarity']))
    intervals=sorted(tuple(row[key]) for row in values for key in ('aspect_offsets','opinion_offsets'))
    merged=[]
    for a,b in intervals:
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    uncovered=[];position=0
    for a,b in merged:
        if a>position:uncovered.append({'start':position,'end':a,'text':text[position:a]})
        position=b
    if position<len(text):uncovered.append({'start':position,'end':len(text),'text':text[position:]})
    return {'status':'complete','window_policy':{'maximum_words':96,'overlap_words':24,'maximum_wordpieces':510,
        'sentence_context':'NLTK sentences; oversized sentences use overlapping whole-word windows',
        'ownership':'Aspect word-span midpoint selects one owner; retain opinion evidence in same window'},
        'sentences':sentence_records,'triplets':values,'uncovered_text':uncovered,'unsupported_inputs':skipped,
        'diagnostics':{'window_count':window_count,'triplet_count':len(values),'unsupported_sentences':len(skipped),
            'near_window_edge_triplets':sum(t['near_window_edge'] for t in values),
            'extracted_span_character_fraction':sum(b-a for a,b in merged)/max(1,len(text))},
        'coverage':'Original review retained in full; aspect/opinion extraction is not a partition or recall estimate'}


def run(args):
    panel_path=args.panel.resolve(strict=True);panel=json.loads(panel_path.read_text())
    if panel.get('kind')!='frozen_real_segmentation_panel':raise ValueError('Expected frozen real-review panel')
    source_path=Path(panel['source_snapshot'])
    if digest(source_path)!=panel['source_snapshot_sha256']:raise ValueError('Frozen source snapshot drift')
    source=json.loads(source_path.read_text())
    for case in panel['cases']:
        original=next(r for r in source['games'][str(case['appid'])]['reviews'] if r['review_id']==case['review_id'])
        if original['text']!=case['text']:raise ValueError('Frozen text differs from source')
        import hashlib
        if hashlib.sha256(case['text'].encode()).hexdigest()!=case['text_sha256']:raise ValueError('Case text identity mismatch')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    files=('run_bounded_reviews.py','bounded_runtime.py','bounded_windows.py','run_samples.py','pointer_models.py')
    record={'format_version':1,'kind':'bounded_real_review_inference','model':args.model,'status':'running',
        'panel_path':str(panel_path),'panel_sha256':digest(panel_path),'python':platform.python_version(),
        'implementation_sha256':{name:digest(ROOT/name) for name in files},'max_total_windows':args.max_windows,'cases':[]}
    implementation=output/'implementation';implementation.mkdir()
    for name in files:(implementation/name).write_bytes((ROOT/name).read_bytes())
    try:
        runtime=load(args.model);record['runtime']=runtime['provenance'];total=0
        for case in panel['cases']:
            start=time.perf_counter()
            remaining=args.max_windows-total
            result=extraction(case['text'],runtime,case['id'],remaining) if args.model=='span-aste' else edu(case['text'],runtime,args.model,remaining)
            total+=result['diagnostics']['window_count']
            if total>args.max_windows:raise ValueError('Bounded experiment exceeded total window budget')
            record['cases'].append({'id':case['id'],'review_id':case['review_id'],'appid':case['appid'],
                'text_sha256':case['text_sha256'],'seconds':time.perf_counter()-start,**result})
            (output/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
            print(args.model,case['id'],result['diagnostics'],flush=True)
        record.update(status='complete',total_windows=total)
    except BaseException as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        (output/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return output


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('bert-edu','bart-edu','span-aste'),required=True)
    parser.add_argument('--panel',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-windows',type=int,default=1000)
    args=parser.parse_args()
    if args.max_windows<1:parser.error('--max-windows must be positive')
    print(run(args))
