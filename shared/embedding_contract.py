"""Pinned tokenizer/input contract shared without loading encoder weights."""
import json
import sys

def tokenizer_model(run):
    sys.path.insert(0, str(run / 'assets/vendor'))
    from qwen3_model import Qwen3Model
    recipe = json.loads((run / 'assets/config/embedding.json').read_text())
    expected = recipe['model']
    m = Qwen3Model(model_name=expected['model_name'], revision=expected['resolved_revision'],
                  max_length=expected['max_length'], local_files_only=True, load_weights=False)
    actual = m.get_provenance()
    for key in ['model_name', 'resolved_revision', 'model_config_sha256', 'tokenizer_sha256', 'max_length', 'pooling',
                'document_instruction', 'document_special_tokens', 'implementation_sha256']:
        if actual[key] != expected[key]:
            raise ValueError('Embedding recipe differs from tested control: ' + key)
    return m, recipe

