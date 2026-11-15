#!/usr/bin/env python3
"""Run the published Span-ASTE laptop checkpoint through a native AllenNLP compatibility stack."""
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'.hf-cache'))
os.environ.setdefault('TRANSFORMERS_CACHE',str(ROOT/'.hf-cache/transformers'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('ALLENNLP_CACHE_ROOT',str(ROOT/'.allennlp-cache'))
sys.path.insert(0,str(ROOT/'vendor/span-aste-compat'))


def run(output_name):
    import torch
    import nltk
    from span_model.models.span_model import SpanModel
    from span_model.data.dataset_readers.span_model import SpanModelReader
    from span_model.predictors.span_model import SpanModelPredictor
    from allennlp.models.archival import load_archive
    from run_samples import digest
    torch.set_num_threads(4);torch.manual_seed(0)
    output=ROOT/'outputs'/output_name;output.mkdir(exist_ok=False)
    archive_path=ROOT/'checkpoints/span-aste-model.tar.gz'
    record={'model':'span-aste','checkpoint_domain':'SemEval 2014 laptop','status':'running','python':platform.python_version(),
        'software':{name:importlib.metadata.version(name) for name in ('torch','transformers','allennlp','numpy','scipy')},
        'scope':'Compatibility/runtime smoke test; output is aspect/opinion/polarity triplets, not complete-text segmentation',
        'samples_sha256':digest(ROOT/'samples.json'),'archive_sha256':digest(archive_path),'implementation_sha256':digest(Path(__file__)),
        'patch_sha256':digest(ROOT/'span-aste-compat.patch'),'input_policy':'NLTK sentence tokenizer, then Treebank words with exact global source offsets; each sentence inferred separately','cases':[]}
    try:
        with tarfile.open(archive_path) as archive:
            config=json.load(archive.extractfile('config.json'))
            weights=ROOT/'checkpoints/span-aste-weights.th'
            if not weights.exists():
                with archive.extractfile('weights.th') as source,weights.open('wb') as destination:
                    import shutil;shutil.copyfileobj(source,destination)
        local=str(ROOT/'checkpoints/bert-base-uncased')
        config['dataset_reader']['token_indexers']['bert']['model_name']=local
        config['model']['embedder']['token_embedders']['bert'].update(model_name=local,load_weights=False)
        # The author checkpoint retains inactive experimental NER options absent from the released class signature.
        inert={'focal_loss_gamma':2,'neg_class_weight':-1,'use_bi_affine':False,'use_double_scorer':False,
               'use_focal_loss':False,'use_gold_for_train_prune_scores':False,'use_single_pool':False}
        if config['model']['modules']['ner']!=inert: raise ValueError('Unexpected NER configuration; do not silently remove active options')
        record['inactive_ner_options_removed']=config['model']['modules']['ner']
        config['model']['modules']['ner']={}
        overrides={key:config[key] for key in ('dataset_reader','model')}
        archive=load_archive(str(archive_path),cuda_device=-1,overrides=json.dumps(overrides))
        model=archive.model;model.eval()
        saved=torch.load(weights,map_location='cpu')
        # Independently require exact checkpoint parameter/buffer coverage and values.
        model.load_state_dict(saved,strict=True)
        actual=model.state_dict()
        if any(not torch.equal(saved[key],actual[key]) for key in saved):raise ValueError('Loaded checkpoint tensor differs')
        record['state_dictionary']={'strict':True,'tensor_count':len(saved),'all_tensors_exact':True}
        predictor=SpanModelPredictor(model,archive.dataset_reader)
        tokenizer=nltk.tokenize.TreebankWordTokenizer()
        nltk.data.path.insert(0,str(ROOT/'.nltk-data'))
        sentence_tokenizer=nltk.data.load('tokenizers/punkt/english.pickle')
        for index,case in enumerate(json.loads((ROOT/'samples.json').read_text())['cases']):
            text=case['text'];sentences=[];triplets=[]
            start=time.perf_counter()
            for sentence_number,(source_start,source_end) in enumerate(sentence_tokenizer.span_tokenize(text)):
                sentence=text[source_start:source_end];tokens=tokenizer.tokenize(sentence)
                offsets=[(source_start+a,source_start+b) for a,b in tokenizer.span_tokenize(sentence)]
                if len(tokens)!=len(offsets):raise ValueError('Word offsets do not match tokenization')
                if not 2<=len(tokens)<=128:raise ValueError('Smoke runner accepts short sentences with at least two words; never truncates')
                document={'doc_key':f'{index}-{sentence_number}','sentences':[tokens]}
                with torch.inference_mode():
                    instance=archive.dataset_reader.text_to_instance(document)
                    predicted=predictor.predict_instance(instance)
                if predicted.get('_FAILED_PREDICTION'):raise ValueError('Predictor marked sample as failed')
                for o_start,o_end,a_start,a_end,label,score,probability in predicted.get('predicted_relations',[[]])[0]:
                    a=(offsets[a_start][0],offsets[a_end][1]);o=(offsets[o_start][0],offsets[o_end][1])
                    triplets.append({'aspect':text[a[0]:a[1]],'aspect_offsets':a,'opinion':text[o[0]:o[1]],'opinion_offsets':o,
                        'polarity':label,'score':score,'probability':probability})
                sentences.append({'source_start':source_start,'source_end':source_end,'tokens':tokens,'token_offsets':offsets,'raw_prediction':predicted})
            row={**case,'sentences':sentences,'triplets':triplets,'seconds':time.perf_counter()-start}
            record['cases'].append(row);print(case['id'],triplets,flush=True)
        record['status']='complete'
    except BaseException as exc:
        record['status']='failed';record['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (output/'samples.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return output


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if Path(args.output).name!=args.output:parser.error('--output must be a folder name')
    print(run(args.output))
