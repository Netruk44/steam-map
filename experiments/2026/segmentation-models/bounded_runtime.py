"""Load the already-audited local checkpoints for bounded CPU review inspection."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'.hf-cache'))
os.environ.setdefault('TRANSFORMERS_CACHE',str(ROOT/'.hf-cache/transformers'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('ALLENNLP_CACHE_ROOT',str(ROOT/'.allennlp-cache'))


def load(name):
    import torch
    import nltk
    from transformers import AutoTokenizer
    from run_samples import digest
    torch.set_num_threads(4);torch.manual_seed(0)
    nltk.data.path.insert(0,str(ROOT/'.nltk-data'))
    sentence_tokenizer=nltk.data.load('tokenizers/punkt/english.pickle')
    record={'device':'cpu','software':{key:importlib.metadata.version(key) for key in ('torch','transformers','numpy','nltk')},
        'tokenizers_manifest_sha256':digest(ROOT/'tokenizers.json'),
        'sentence_tokenizer_sha256':digest(ROOT/'.nltk-data/tokenizers/punkt/english.pickle')}
    audited=json.loads((ROOT/'outputs/verification.json').read_text())['project_files']
    if name=='span-aste':
        sys.path.insert(0,str(ROOT/'vendor/span-aste-compat'))
        from span_model.models.span_model import SpanModel
        from span_model.data.dataset_readers.span_model import SpanModelReader
        from span_model.predictors.span_model import SpanModelPredictor
        from allennlp.models.archival import load_archive
        path=ROOT/'checkpoints/span-aste-model.tar.gz'
        if digest(path)!=audited['checkpoints/span-aste-model.tar.gz']:raise ValueError('Archive differs from audited checkpoint')
        with tarfile.open(path) as archive:config=json.load(archive.extractfile('config.json'))
        local=str(ROOT/'checkpoints/bert-base-uncased')
        config['dataset_reader']['token_indexers']['bert']['model_name']=local
        config['model']['embedder']['token_embedders']['bert'].update(model_name=local,load_weights=False)
        inert={'focal_loss_gamma':2,'neg_class_weight':-1,'use_bi_affine':False,'use_double_scorer':False,
            'use_focal_loss':False,'use_gold_for_train_prune_scores':False,'use_single_pool':False}
        if config['model']['modules']['ner']!=inert:raise ValueError('Unexpected archived NER options')
        config['model']['modules']['ner']={}
        archive=load_archive(str(path),cuda_device=-1,overrides=json.dumps({key:config[key] for key in ('dataset_reader','model')}))
        model=archive.model;state=torch.load(ROOT/'checkpoints/span-aste-weights.th',map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
        if any(not torch.equal(value,model.state_dict()[key]) for key,value in state.items()):raise ValueError('Checkpoint tensor differs')
        record.update(checkpoint_sha256=digest(path),state_tensor_count=len(state),all_checkpoint_tensors_exact=True,
            compatibility_patch_sha256=digest(ROOT/'span-aste-compat.patch'),dependency_scope='Explicit AllenNLP version-bound overrides retained from smoke experiment')
        record['software']['allennlp']=importlib.metadata.version('allennlp')
        runtime={'predictor':SpanModelPredictor(model,archive.dataset_reader),'reader':archive.dataset_reader,
            'word_tokenizer':nltk.tokenize.TreebankWordTokenizer()}
        tokenizer=AutoTokenizer.from_pretrained(local,use_fast=True,local_files_only=True)
    elif name=='bert-edu':
        from transformers import BertConfig,BertForTokenClassification
        local=ROOT/'checkpoints/bert-base-cased';tokenizer=AutoTokenizer.from_pretrained(local,use_fast=True,local_files_only=True)
        path=ROOT/'checkpoints/BERT_token_classification_final_cased.pth'
        expected=json.loads((ROOT/'checkpoints.json').read_text())['bert-edu']['sha256']
        if digest(path)!=expected:raise ValueError('BERT checkpoint differs from audited original')
        model=BertForTokenClassification(BertConfig.from_pretrained(local,num_labels=2,local_files_only=True))
        state=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict({key.removeprefix('module.'):value for key,value in state.items()},strict=True)
        record.update(checkpoint_sha256=digest(path),state_tensor_count=len(state),strict_state_load=True)
        runtime={}
    elif name=='bart-edu':
        from pointer_models import BartEDU
        local=ROOT/'checkpoints/bart-base';tokenizer=AutoTokenizer.from_pretrained(local,use_fast=True,local_files_only=True)
        path=ROOT/'checkpoints/bart-edu-state.pt'
        if digest(path)!=audited['checkpoints/bart-edu-state.pt']:raise ValueError('BART state differs from audited conversion')
        model=BartEDU(json.loads((ROOT/'checkpoints/bart-edu-config.json').read_text()))
        state=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True)
        record.update(checkpoint_sha256=digest(path),state_tensor_count=len(state),strict_state_load=True)
        runtime={}
    else:raise ValueError('Unsupported bounded model')
    model.eval()
    return {**runtime,'model':model,'tokenizer':tokenizer,'sentence_tokenizer':sentence_tokenizer,'provenance':record}
