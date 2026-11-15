#!/usr/bin/env python3
"""One-time conversion of explicitly downloaded legacy full-object checkpoints to state dicts."""
import argparse
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import types

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


class Lang:
    pass


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def install_legacy_migration():
    # Old module serialization included an unused THNN backend and pre-1.0 GRU caches.
    shim = types.ModuleType('torch.nn.backends.thnn')
    shim._get_thnn_function_backend = lambda: None
    sys.modules[shim.__name__] = shim
    original = torch.nn.GRU.__setstate__
    def migrate(self, state):
        if '_flat_weights' not in state:
            groups = state.get('_all_weights', state.get('all_weights'))
            names = [name for group in groups for name in group]
            state['_flat_weights_names'] = names
            state['_flat_weights'] = [state['_parameters'][name] for name in names]
        return original(self, state)
    torch.nn.GRU.__setstate__ = migrate


def convert(name, write=True):
    install_legacy_migration()
    if name == 'segbot':
        load_module('model', ROOT/'vendor/edu/edu_segmentation/BARTTokenClassification/model.py')
        model = torch.load(ROOT/'checkpoints/model_segbot.torchsave', map_location='cpu', weights_only=False)
        configuration = {key: getattr(model, key) for key in ('word_dim', 'hidden_dim', 'num_rnn_layers', 'rnn_type', 'is_bi_encoder_rnn', 'isbanor')}
        configuration['vocabulary_size'] = model.nnEm.num_embeddings
        # The vocabulary pickle refers to __main__.Lang.
        sys.modules['__main__'].Lang = Lang
        with (ROOT/'vendor/edu/edu_segmentation/BARTTokenClassification/model_dependencies/all_vocabulary.pickle').open('rb') as stream:
            vocabulary = pickle.load(stream)
        if write:
            (ROOT/'checkpoints/segbot-vocabulary.json').write_text(json.dumps(vocabulary.word2index, ensure_ascii=False)+'\n')
    else:
        load_module('model_bart_v2', ROOT/'vendor/edu/edu_segmentation/BARTTokenClassification/model_dependencies/model_bart_v2.py')
        model = torch.load(ROOT/'checkpoints/model_segbot_bart.torchsave', map_location='cpu', weights_only=False)
        configuration = {'bart_config': model.encoder_bart.config.to_dict(),
            'num_rnn_layers': model.num_rnn_layers, 'decoder_type': model.decoder_type,
            'window': 128, 'hidden_dim': model.hidden_dim,
            'unused_embedding_shape': list(model.nnEm.weight.shape) if hasattr(model, 'nnEm') else None}
    model.eval()
    state = model.state_dict()
    path = ROOT/'checkpoints'/f'{name}-state.pt'
    if write:
        torch.save(state, path)
        (ROOT/'checkpoints'/f'{name}-config.json').write_text(json.dumps(configuration, indent=2)+'\n')
    print(name, 'converted', len(state), 'state entries', flush=True)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('segbot', 'bart-edu'))
    convert(parser.parse_args().model)
