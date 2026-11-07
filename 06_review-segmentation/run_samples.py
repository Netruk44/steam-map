#!/usr/bin/env python3
"""Offline CPU smoke inference on frozen short examples; not a production segmenter."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT/'.hf-cache'))
os.environ.setdefault('TRANSFORMERS_CACHE', str(ROOT/'.hf-cache/transformers'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(4*1024*1024): value.update(chunk)
    return value.hexdigest()


def segments(text, token_offsets, ends):
    boundaries = sorted({token_offsets[index][1] for index in ends if 0 <= index < len(token_offsets)} | {len(text)})
    boundaries = [end for end in boundaries if end==len(text) or text[end:].strip()]
    start = 0; result = []
    for end in boundaries:
        if end <= start: continue
        result.append({'start': start, 'end': end, 'text': text[start:end]})
        start = end
    if ''.join(part['text'] for part in result) != text: raise ValueError('Source characters lost')
    return result


def publisher_spacing(text):
    """Match package punctuation spacing while retaining original-character mapping."""
    positions = set()
    for i, char in enumerate(text):
        if char in ',.;' and ((i+1<len(text) and text[i+1]==' ') or (char=='.' and i==len(text)-1)):
            positions.add(i)
    rendered = []; mapping = []
    for i, char in enumerate(text):
        if i in positions: rendered.append(' '); mapping.append((i,i))
        rendered.append(char); mapping.append((i,i+1))
    return ''.join(rendered), mapping


def remap_offsets(offsets, mapping):
    mapped = []
    for start, end in offsets:
        chars = [(a,b) for a,b in mapping[start:end] if a!=b]
        mapped.append((min(a for a,b in chars), max(b for a,b in chars)) if chars else (0,0))
    return mapped


def run(args):
    import numpy as np
    import torch
    torch.set_num_threads(4); torch.manual_seed(0)
    samples_path = ROOT/'samples.json'; cases = json.loads(samples_path.read_text())['cases']
    output = ROOT/'outputs'/args.output
    output.mkdir(parents=True, exist_ok=False)
    model_name = args.model
    result = {'model': model_name, 'status': 'running', 'device': 'cpu', 'python': platform.python_version(),
        'architecture': platform.machine(), 'samples_sha256': digest(samples_path),
        'implementation_sha256': {name: digest(ROOT/name) for name in ('run_samples.py','pointer_models.py')},
        'software': {name: importlib.metadata.version(name) for name in ('torch','numpy')}, 'cases': [],
        'scope': 'Short runtime smoke examples, not model selection, production processing, or quality validation'}
    try:
        if model_name == 'segbot':
            import nltk
            from pointer_models import SegBot
            configuration = json.loads((ROOT/'checkpoints/segbot-config.json').read_text())
            model = SegBot(configuration)
            checkpoint = ROOT/'checkpoints/segbot-state.pt'
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
            vocabulary = json.loads((ROOT/'checkpoints/segbot-vocabulary.json').read_text())
            nltk.data.path.insert(0, str(ROOT/'.nltk-data'))
            sentence_tokenizer = nltk.data.load('tokenizers/punkt/english.pickle')
            word_tokenizer = nltk.tokenize.TreebankWordTokenizer()
            result['input_policy'] = 'Published NLTK word tokenization and numeric placeholder; offsets retain original text'
        else:
            from transformers import AutoTokenizer
            result['software']['transformers'] = importlib.metadata.version('transformers')
            directory = ROOT/'checkpoints'/('bert-base-cased' if model_name=='bert-edu' else 'bart-base')
            tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True, local_files_only=True)
            if model_name == 'bert-edu':
                from transformers import BertConfig, BertForTokenClassification
                model = BertForTokenClassification(BertConfig.from_pretrained(directory, num_labels=2, local_files_only=True))
                checkpoint = ROOT/'checkpoints/BERT_token_classification_final_cased.pth'
                state = torch.load(checkpoint, map_location='cpu', weights_only=True)
                model.load_state_dict({key.removeprefix('module.'): value for key,value in state.items()}, strict=True)
            else:
                from pointer_models import BartEDU
                model = BartEDU(json.loads((ROOT/'checkpoints/bart-edu-config.json').read_text()))
                checkpoint = ROOT/'checkpoints/bart-edu-state.pt'
                model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
            result['input_policy'] = 'Published punctuation spacing; no special tokens; masked constant window; predictions remapped to exact original offsets'
            result['tokenizers_manifest_sha256'] = digest(ROOT/'tokenizers.json')
        model.eval()
        result['checkpoint'] = {'file': str(checkpoint.relative_to(ROOT)), 'sha256': digest(checkpoint), 'load': 'Strict state dictionary; no missing or unexpected keys'}
        for case in cases:
            text = case['text']; start = time.perf_counter()
            with torch.inference_mode():
                if model_name == 'segbot':
                    words = []; offsets = []
                    for a,b in sentence_tokenizer.span_tokenize(text):
                        sentence = text[a:b]
                        tokens = word_tokenizer.tokenize(sentence)
                        spans = list(word_tokenizer.span_tokenize(sentence))
                        if len(tokens)!=len(spans): raise ValueError('Word/source offset mismatch')
                        words.extend(tokens); offsets.extend((a+s,a+e) for s,e in spans)
                    normalized = [re.sub(r'\d*[\d,]*\d+', 'RE_DIGITS', word) for word in words]
                    reference = nltk.word_tokenize(re.sub(r'\d*[\d,]*\d+', 'RE_DIGITS', text))
                    if normalized!=reference: raise ValueError('Numeric token/source alignment requires an additional adapter')
                    ids = [vocabulary.get(word, vocabulary['UNKNOWN']) for word in normalized]
                    if not 0<len(ids)<=256: raise ValueError('Smoke runner accepts short SegBot inputs only; never truncates')
                    ends, trace = model.boundaries(torch.tensor([ids]))
                    extra = {'token_count': len(ids), 'unknown_token_count': sum(word not in vocabulary for word in normalized)}
                else:
                    prepared, mapping = publisher_spacing(text)
                    encoded = tokenizer(prepared, add_special_tokens=False, return_offsets_mapping=True)
                    ids = encoded['input_ids']; offsets = remap_offsets(encoded['offset_mapping'], mapping)
                    window = 256 if model_name=='bert-edu' else 128
                    if not 0<len(ids)<=window: raise ValueError('Smoke runner accepts short inputs only; never truncates')
                    tensor = torch.tensor([ids+[1]*(window-len(ids))]); mask = torch.tensor([[1]*len(ids)+[0]*(window-len(ids))])
                    if model_name=='bert-edu':
                        logits = model(tensor, attention_mask=mask).logits[0,:len(ids)]
                        if not torch.isfinite(logits).all(): raise ValueError('Non-finite classifier logits')
                        ends = torch.nonzero(logits.argmax(dim=-1)==1).flatten().tolist()
                    else:
                        ends, trace = model.boundaries(tensor, mask, len(ids))
                    extra = {'token_count': len(ids), 'inference_window': window}
                parts = segments(text, offsets, ends)
            row = {**case, **extra, 'seconds': time.perf_counter()-start, 'predicted_token_ends': ends,
                'segments': parts, 'coverage': 'Exact original text; final source boundary retained even if not predicted'}
            result['cases'].append(row)
            print(case['id'], ' | '.join(part['text'].strip() for part in parts), flush=True)
        result['status'] = 'complete'
    except BaseException as exc:
        result['status'] = 'failed'; result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (output/'samples.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=('segbot','bert-edu','bart-edu'))
    parser.add_argument('--output', required=True, help='New folder name below outputs/')
    args = parser.parse_args()
    if Path(args.output).name != args.output: parser.error('--output must be a single folder name')
    print(run(args))
